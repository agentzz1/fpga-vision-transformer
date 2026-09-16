--------------------------------------------------------------------------------
-- vit_core.vhd -- runs one whole image through the accelerator
--
-- Instantiates every functional unit and sequences them through the network.
-- Only one unit is active at a time, so the activation memory ports are simply
-- muxed to whichever one currently owns them; there is no arbitration.
--
-- Input
-- -----
-- PATCH_DIM words of PE_ROWS int8 values, feature-major: word k holds feature k
-- of every token. That is exactly what golden_model.patchify produces after
-- quantize_pixels. Normalisation and patch extraction stay on the host, where
-- the float mean and standard deviation already live, so the board receives
-- int8 that is ready to multiply.
--
-- Memory map
-- ----------
-- Laid out flat rather than tightly packed. Aggressive reuse would save about
-- 400 words of a 1,024-word memory -- four BRAM18 out of a hundred -- which is
-- not worth the risk of a tensor being overwritten while still live. The one
-- reuse is deliberate and safe: the patch input is dead the moment the stem has
-- run, so the three smallest late tensors sit on top of it.
--
-- Two tensors need the token-major layout gemm_seq can produce:
--   * V, because the P.V product selects its weight word by tile rather than by
--     reduction index
--   * the score matrix, because softmax normalises along the axis the matrix is
--     not stored along -- and with N = PE_ROWS the token-major stride is 1, so
--     each word IS one softmax row and no separate transpose is needed
--
-- Stage sequence, mirroring sw/golden_model.py exactly:
--   patch projection, positional add, Q/K then V, scores, softmax, context,
--   output projection, residual, LayerNorm, FC1, GELU, FC2, residual,
--   LayerNorm, average pool, classifier, argmax.
--
-- o_cycles counts from the first stage to the final argmax, so it includes
-- every stall rather than just the modelled work.
--------------------------------------------------------------------------------

library ieee;
    use ieee.std_logic_1164.all;
    use ieee.numeric_std.all;

    use work.vit_pkg.all;
    use work.stage_map.all;

entity vit_core is
    generic (
        ACT_DEPTH : positive := 1024;
        WROM_FILE : string   := "weights_rom.hex";
        BROM_FILE : string   := "bias_rom.hex";
        POS_FILE  : string   := "pos_embed.hex"
    );
    port (
        clk  : in std_logic;
        rstn : in std_logic;

        -- Image input: PATCH_DIM feature-major words, one per i_valid cycle.
        i_word  : in  q8_row_t;
        i_valid : in  std_logic;
        o_ready : out std_logic;                -- high while accepting words

        -- Debug read port into the activation memory, usable while idle. The
        -- whole-image test only sees a predicted class; this is what lets a
        -- mismatch be traced to the stage that produced it.
        i_dbg_addr : in  unsigned(clog2(ACT_DEPTH) - 1 downto 0) := (others => '0');
        i_dbg_re   : in  std_logic := '0';
        o_dbg_data : out q8_row_t;

        o_class  : out unsigned(3 downto 0);
        o_valid  : out std_logic;               -- 1-cycle strobe
        o_busy   : out std_logic;
        o_cycles : out unsigned(31 downto 0)    -- compute cycles, last image
    );
end entity vit_core;

architecture rtl of vit_core is

    subtype addr_t is unsigned(clog2(ACT_DEPTH) - 1 downto 0);

    function A (n : natural) return addr_t is
    begin
        return to_unsigned(n, clog2(ACT_DEPTH));
    end function;

    -- ── Activation memory map (word addresses) ──────────────────────────────
    constant PATCH_BASE : natural := 0;     -- 192, dead after the stem
    constant X_BASE     : natural := 192;   -- 64
    constant Q_BASE     : natural := 256;   -- 64  \ one matmul writes both,
    constant K_BASE     : natural := 320;   -- 64  / K follows Q contiguously
    constant V_BASE     : natural := 384;   -- 64, token-major, stride V_STRIDE
    constant S_BASE     : natural := 448;   -- 16, token-major, stride 1 = rows
    constant P_BASE     : natural := 464;   -- 16, feature-major
    constant CTX_BASE   : natural := 480;   -- 64
    constant ATTN_BASE  : natural := 544;   -- 64
    constant R1_BASE    : natural := 608;   -- 64
    constant Y1_BASE    : natural := 672;   -- 64, live until the 2nd residual
    constant H_BASE     : natural := 736;   -- 128
    constant F2_BASE    : natural := 864;   -- 64
    constant R2_BASE    : natural := 928;   -- 64
    constant Y2_BASE    : natural := 0;     -- 64, on the dead patch input
    constant GAP_BASE   : natural := 64;    -- 64, likewise
    constant LOGIT_BASE : natural := 128;   -- 12, likewise

    constant V_STRIDE : natural := D_MODEL / PE_ROWS;   -- words per token
    -- Sized past the 131 real tiles: the bias address is briefly (new stage
    -- base + previous stage final tile) while a stage is being set up, and that
    -- transient must stay in range even though the array never samples it.
    constant TILES    : natural := 256;

    -- Bias tile bases, converted from the entry offsets stage_map reports.
    constant PE_BIAS_T  : natural := PATCH_EMBED_BIAS_BASE / PE_COLS;
    constant QKV_BIAS_T : natural := QKV_BIAS_BASE / PE_COLS;
    constant OP_BIAS_T  : natural := OUT_PROJ_BIAS_BASE / PE_COLS;
    constant FC1_BIAS_T : natural := FC1_BIAS_BASE / PE_COLS;
    constant FC2_BIAS_T : natural := FC2_BIAS_BASE / PE_COLS;
    constant CLS_BIAS_T : natural := CLASSIFIER_BIAS_BASE / PE_COLS;

    -- The fused QKV projection runs as two matmuls: Q and K land feature-major,
    -- V lands token-major. They are contiguous in the ROM, so the second simply
    -- starts where the first stopped.
    constant QK_TILES   : natural := 2 * (D_MODEL / PE_COLS);
    constant V_TILES    : natural := D_MODEL / PE_COLS;
    constant V_ROM_BASE : natural := QKV_ROM_BASE + QK_TILES * QKV_K;
    constant V_BIAS_T   : natural := QKV_BIAS_T + QK_TILES;

    constant SCORE_TILES : natural := SEQ_LEN / PE_COLS;
    constant CLS_TILES   : natural := 3;    -- 10 classes padded up to 12

    -- ── Memory-port ownership ───────────────────────────────────────────────
    type owner_t is (OWN_CORE, OWN_GEMM, OWN_ELEM);
    signal owner : owner_t := OWN_CORE;

    signal ra_addr, rb_addr, wr_addr : addr_t;
    signal ra_re, rb_re, wr_we       : std_logic;
    signal ra_data, rb_data, wr_data : q8_row_t;

    signal co_ra_addr, co_wr_addr : addr_t := (others => '0');
    signal co_ra_re, co_wr_we     : std_logic := '0';
    signal co_wr_data : q8_row_t := (others => (others => '0'));

    -- ── gemm_seq ────────────────────────────────────────────────────────────
    signal gs_start  : std_logic := '0';
    signal gs_k      : addr_t := (others => '0');
    signal gs_tiles  : addr_t := (others => '0');
    signal gs_abase  : addr_t := (others => '0');
    signal gs_wbase  : unsigned(clog2(ROM_WORDS) - 1 downto 0) := (others => '0');
    signal gs_wabase : addr_t := (others => '0');
    signal gs_obase  : addr_t := (others => '0');
    signal gs_shift  : unsigned(4 downto 0) := (others => '0');
    signal gs_actw   : std_logic := '0';
    signal gs_watok  : std_logic := '0';
    signal gs_wastr  : addr_t := (others => '0');
    signal gs_otok   : std_logic := '0';
    signal gs_ostr   : addr_t := (others => '0');
    signal gs_busy, gs_done : std_logic;
    signal gs_tile   : addr_t;

    signal gs_ra_addr, gs_rb_addr, gs_wr_addr : addr_t;
    signal gs_ra_re, gs_rb_re, gs_wr_we       : std_logic;
    signal gs_wr_data : q8_row_t;

    signal rom_addr : unsigned(clog2(ROM_WORDS) - 1 downto 0);
    signal rom_re   : std_logic;
    signal rom_data : q8_col_t;

    -- Bias selection. Stages whose weights carry no bias (the attention
    -- products) are not in the bias ROM at all, so they are forced to zero
    -- rather than given a dummy entry.
    signal bias_base : unsigned(clog2(TILES) - 1 downto 0) := (others => '0');
    signal bias_zero : std_logic := '0';
    signal bias_addr : unsigned(clog2(TILES) - 1 downto 0);
    signal bias_rd   : acc_col_t;
    signal bias_sel  : acc_col_t;

    -- ── pe_array ────────────────────────────────────────────────────────────
    signal pe_a    : q8_row_t;
    signal pe_w    : q8_col_t;
    signal pe_bias : acc_col_t;
    signal pe_valid, pe_first, pe_last, pe_tv : std_logic;
    signal pe_rd   : unsigned(clog2(PE_ROWS) - 1 downto 0);
    signal pe_acc  : acc_col_t;

    -- ── elem_op ─────────────────────────────────────────────────────────────
    signal eo_start : std_logic := '0';
    signal eo_mode  : std_logic_vector(1 downto 0) := (others => '0');
    signal eo_len   : addr_t := (others => '0');
    signal eo_abase, eo_bbase, eo_obase : addr_t := (others => '0');
    signal eo_busy, eo_done : std_logic;
    signal eo_ra_addr, eo_rb_addr, eo_wr_addr : addr_t;
    signal eo_ra_re, eo_rb_re, eo_wr_we : std_logic;
    signal eo_wr_data  : q8_row_t;
    signal eo_pos_addr : unsigned(clog2(D_MODEL) - 1 downto 0);
    signal eo_pos_re   : std_logic;
    signal pos_data    : q8_row_t;

    -- ── softmax ─────────────────────────────────────────────────────────────
    signal sm_row_in : q8_row_t := (others => (others => '0'));
    signal sm_valid  : std_logic := '0';
    signal sm_row_out : q8_row_t;
    signal sm_ovalid, sm_busy : std_logic;

    -- Holds the whole probability matrix while it is transposed back into the
    -- feature-major layout the context product consumes.
    type sm_buf_t is array (0 to PE_ROWS - 1) of q8_row_t;
    signal sm_buf : sm_buf_t := (others => (others => (others => '0')));

    -- ── layernorm ───────────────────────────────────────────────────────────
    signal ln_start : std_logic := '0';
    signal ln_word  : q8_row_t := (others => (others => '0'));
    signal ln_valid : std_logic := '0';
    signal ln_pass, ln_ovalid, ln_busy, ln_done : std_logic;
    signal ln_out   : q8_row_t;

    -- ── Controller ──────────────────────────────────────────────────────────
    type stage_t is (
        ST_PATCH_EMBED, ST_POS, ST_QK, ST_V, ST_SCORES, ST_SOFTMAX, ST_ATTN_V,
        ST_OUT_PROJ, ST_RES1, ST_LN1, ST_FC1, ST_GELU, ST_FC2, ST_RES2, ST_LN2,
        ST_GAP, ST_CLS, ST_ARGMAX);
    signal stage : stage_t := ST_PATCH_EMBED;

    type state_t is (
        C_IDLE, C_LOAD, C_DISPATCH,
        C_GEMM_GO, C_GEMM_WAIT,
        C_ELEM_GO, C_ELEM_WAIT,
        C_LN_GO, C_LN_ADDR, C_LN_TURN, C_LN_P2, C_LN_FIN,
        C_SM_ADDR, C_SM_SETTLE, C_SM_FEED, C_SM_STORE, C_SM_WRITE,
        C_AM_ADDR, C_AM_SETTLE, C_AM_CMP,
        C_DONE);
    signal state : state_t := C_IDLE;

    signal load_cnt : addr_t := (others => '0');
    signal idx      : addr_t := (others => '0');   -- streaming word index
    -- Three-step read: issue the address, let the memory latch, then use the
    -- data. Two steps would sample the previous word.
    signal phase    : unsigned(1 downto 0) := (others => '0');
    signal ln_o_idx : addr_t := (others => '0');   -- LayerNorm output counter
    signal row      : integer range 0 to PE_ROWS - 1 := 0;
    signal ln_src, ln_dst : addr_t := (others => '0');

    signal best_i : unsigned(3 downto 0) := (others => '0');
    signal best_v : signed(7 downto 0) := to_signed(-128, 8);
    signal cls_i  : integer range 0 to N_CLASSES := 0;

    signal cyc      : unsigned(31 downto 0) := (others => '0');
    signal counting : std_logic := '0';

begin

    -- ── Port muxing: exactly one unit owns the memories at a time ───────────
    ra_addr <= gs_ra_addr when owner = OWN_GEMM else
               eo_ra_addr when owner = OWN_ELEM else co_ra_addr;
    ra_re   <= gs_ra_re   when owner = OWN_GEMM else
               eo_ra_re   when owner = OWN_ELEM else co_ra_re;
    rb_addr <= gs_rb_addr when owner = OWN_GEMM else
               eo_rb_addr when owner = OWN_ELEM else co_ra_addr;
    rb_re   <= gs_rb_re   when owner = OWN_GEMM else
               eo_rb_re   when owner = OWN_ELEM else co_ra_re;
    wr_addr <= gs_wr_addr when owner = OWN_GEMM else
               eo_wr_addr when owner = OWN_ELEM else co_wr_addr;
    wr_data <= gs_wr_data when owner = OWN_GEMM else
               eo_wr_data when owner = OWN_ELEM else co_wr_data;
    wr_we   <= gs_wr_we   when owner = OWN_GEMM else
               eo_wr_we   when owner = OWN_ELEM else co_wr_we;

    o_busy   <= '0' when state = C_IDLE else '1';
    o_ready  <= '1' when (state = C_IDLE or state = C_LOAD) else '0';
    o_cycles   <= cyc;
    o_class    <= best_i;
    o_dbg_data <= ra_data;

    -- Two identical copies, so the activation operand and the attention weight
    -- operand can be fetched in the same cycle. Both see the same writes.
    u_act_a : entity work.act_ram
        generic map (DEPTH => ACT_DEPTH)
        port map (clk => clk, i_raddr => ra_addr, i_re => ra_re,
                  o_rdata => ra_data, i_waddr => wr_addr, i_wdata => wr_data,
                  i_we => wr_we);

    u_act_b : entity work.act_ram
        generic map (DEPTH => ACT_DEPTH)
        port map (clk => clk, i_raddr => rb_addr, i_re => rb_re,
                  o_rdata => rb_data, i_waddr => wr_addr, i_wdata => wr_data,
                  i_we => wr_we);

    u_wrom : entity work.weight_rom
        generic map (DEPTH => ROM_WORDS, INIT_FILE => WROM_FILE)
        port map (clk => clk, i_addr => rom_addr, i_re => rom_re,
                  o_wdata => rom_data);

    -- bias_rom reads synchronously, so addressing it with the tile the
    -- sequencer is currently starting lands the preload on the cycle the array
    -- asserts first.
    bias_addr <= bias_base + resize(gs_tile, bias_addr'length);

    u_brom : entity work.bias_rom
        generic map (TILES => TILES, INIT_FILE => BROM_FILE)
        port map (clk => clk, i_addr => bias_addr, o_bias => bias_rd);

    gen_bias : for c in 0 to PE_COLS - 1 generate
        bias_sel(c) <= (others => '0') when bias_zero = '1' else bias_rd(c);
    end generate;

    u_pos : entity work.pos_rom
        generic map (DEPTH => D_MODEL, INIT_FILE => POS_FILE)
        port map (clk => clk, i_addr => eo_pos_addr, i_re => eo_pos_re,
                  o_data => pos_data);

    u_pe : entity work.pe_array
        port map (clk => clk, rstn => rstn, i_a => pe_a, i_w => pe_w,
                  i_bias => pe_bias, i_valid => pe_valid, i_first => pe_first,
                  i_last => pe_last, o_tile_valid => pe_tv, i_rd_row => pe_rd,
                  o_acc => pe_acc);

    u_gemm : entity work.gemm_seq
        generic map (ACT_DEPTH => ACT_DEPTH, ROM_DEPTH => ROM_WORDS)
        port map (
            clk => clk, rstn => rstn,
            i_start => gs_start, i_k_len => gs_k, i_n_tiles => gs_tiles,
            i_a_base => gs_abase, i_w_base => gs_wbase, i_wa_base => gs_wabase,
            i_o_base => gs_obase, i_shift => gs_shift, i_act_w => gs_actw,
            i_wa_tok => gs_watok, i_wa_stride => gs_wastr,
            i_o_tok => gs_otok, i_o_stride => gs_ostr,
            o_busy => gs_busy, o_done => gs_done,
            o_tile => gs_tile, i_bias => bias_sel,
            o_ra_addr => gs_ra_addr, o_ra_re => gs_ra_re, i_ra_data => ra_data,
            o_rb_addr => gs_rb_addr, o_rb_re => gs_rb_re, i_rb_data => rb_data,
            o_wr_addr => gs_wr_addr, o_wr_data => gs_wr_data,
            o_wr_we => gs_wr_we,
            o_rom_addr => rom_addr, o_rom_re => rom_re, i_rom_data => rom_data,
            o_pe_a => pe_a, o_pe_w => pe_w, o_pe_bias => pe_bias,
            o_pe_valid => pe_valid, o_pe_first => pe_first,
            o_pe_last => pe_last, o_pe_rd => pe_rd, i_pe_acc => pe_acc);

    u_elem : entity work.elem_op
        generic map (ACT_DEPTH => ACT_DEPTH)
        port map (
            clk => clk, rstn => rstn, i_start => eo_start, i_mode => eo_mode,
            i_len => eo_len, i_a_base => eo_abase, i_b_base => eo_bbase,
            i_o_base => eo_obase, o_busy => eo_busy, o_done => eo_done,
            o_ra_addr => eo_ra_addr, o_ra_re => eo_ra_re, i_ra_data => ra_data,
            o_rb_addr => eo_rb_addr, o_rb_re => eo_rb_re, i_rb_data => rb_data,
            o_pos_addr => eo_pos_addr, o_pos_re => eo_pos_re,
            i_pos_data => pos_data,
            o_wr_addr => eo_wr_addr, o_wr_data => eo_wr_data,
            o_wr_we => eo_wr_we);

    u_softmax : entity work.softmax
        port map (clk => clk, rstn => rstn, i_row => sm_row_in,
                  i_valid => sm_valid, o_row => sm_row_out,
                  o_valid => sm_ovalid, o_busy => sm_busy);

    u_ln : entity work.layernorm
        port map (clk => clk, rstn => rstn, i_start => ln_start,
                  i_word => ln_word, i_valid => ln_valid, o_pass => ln_pass,
                  o_word => ln_out, o_valid => ln_ovalid, o_busy => ln_busy,
                  o_done => ln_done);

    -- ── The controller ──────────────────────────────────────────────────────
    p_ctrl : process(clk) is
        -- Configure a matrix multiply. Defaults cover the common case (weights
        -- from ROM, both operand and result feature-major); attention stages
        -- override what they need afterwards.
        procedure set_gemm (k, ntiles, abase, wbase, obase, shift,
                            biast : natural) is
        begin
            gs_k      <= A(k);
            gs_tiles  <= A(ntiles);
            gs_abase  <= A(abase);
            gs_wbase  <= to_unsigned(wbase, gs_wbase'length);
            gs_obase  <= A(obase);
            gs_shift  <= to_unsigned(shift, 5);
            bias_base <= to_unsigned(biast, bias_base'length);
            bias_zero <= '0';
            gs_actw   <= '0';
            gs_watok  <= '0';
            gs_otok   <= '0';
            gs_wastr  <= A(1);
            gs_ostr   <= A(1);
        end procedure;

        procedure set_elem (mode : std_logic_vector(1 downto 0);
                            len, abase, bbase, obase : natural) is
        begin
            eo_mode  <= mode;
            eo_len   <= A(len);
            eo_abase <= A(abase);
            eo_bbase <= A(bbase);
            eo_obase <= A(obase);
        end procedure;
    begin
        if rising_edge(clk) then
            gs_start <= '0';
            eo_start <= '0';
            ln_start <= '0';
            ln_valid <= '0';
            sm_valid <= '0';
            co_wr_we <= '0';
            co_ra_re <= '0';
            o_valid  <= '0';

            if counting = '1' then
                cyc <= cyc + 1;
            end if;

            if rstn = '0' then
                state    <= C_IDLE;
                stage    <= ST_PATCH_EMBED;
                owner    <= OWN_CORE;
                load_cnt <= (others => '0');
                counting <= '0';
                cyc      <= (others => '0');

            else
                case state is

                    -- ── Accept the patchified image ─────────────────────────
                    when C_IDLE =>
                        owner      <= OWN_CORE;
                        co_ra_addr <= i_dbg_addr;
                        co_ra_re   <= i_dbg_re;
                        if i_valid = '1' then
                            co_wr_addr <= A(PATCH_BASE);
                            co_wr_data <= i_word;
                            co_wr_we   <= '1';
                            load_cnt   <= A(1);
                            state      <= C_LOAD;
                        end if;

                    when C_LOAD =>
                        if i_valid = '1' then
                            co_wr_addr <= A(PATCH_BASE) + load_cnt;
                            co_wr_data <= i_word;
                            co_wr_we   <= '1';
                            if load_cnt = PATCH_DIM - 1 then
                                cyc      <= (others => '0');
                                counting <= '1';
                                stage    <= ST_PATCH_EMBED;
                                state    <= C_DISPATCH;
                            else
                                load_cnt <= load_cnt + 1;
                            end if;
                        end if;

                    -- ── Configure and launch the current stage ──────────────
                    when C_DISPATCH =>
                        case stage is

                            when ST_PATCH_EMBED =>
                                set_gemm(PATCH_EMBED_K, PATCH_EMBED_TILES,
                                         PATCH_BASE, PATCH_EMBED_ROM_BASE,
                                         X_BASE, PATCH_EMBED_SHIFT, PE_BIAS_T);
                                state <= C_GEMM_GO;

                            when ST_POS =>
                                set_elem(ELEM_POS, D_MODEL, X_BASE, 0, X_BASE);
                                state <= C_ELEM_GO;

                            -- Q and K together, feature-major: the score
                            -- product wants Q as its activation operand and K
                            -- sliced as its weight operand, and both of those
                            -- want feature-major.
                            when ST_QK =>
                                set_gemm(QKV_K, QK_TILES, X_BASE,
                                         QKV_ROM_BASE, Q_BASE,
                                         QKV_SHIFT, QKV_BIAS_T);
                                state <= C_GEMM_GO;

                            -- V on its own, token-major, because the context
                            -- product selects its weight word by tile.
                            when ST_V =>
                                set_gemm(QKV_K, V_TILES, X_BASE,
                                         V_ROM_BASE, V_BASE,
                                         QKV_SHIFT, V_BIAS_T);
                                gs_otok  <= '1';
                                gs_ostr  <= A(V_STRIDE);
                                state    <= C_GEMM_GO;

                            -- Scores: both operands are activations. The result
                            -- goes out token-major with stride 1, which makes
                            -- each word exactly one softmax row.
                            when ST_SCORES =>
                                set_gemm(D_MODEL, SCORE_TILES, Q_BASE, 0,
                                         S_BASE, ATTN_SHIFT, 0);
                                bias_zero <= '1';
                                gs_actw   <= '1';
                                gs_wabase <= A(K_BASE);
                                gs_otok   <= '1';
                                gs_ostr   <= A(1);
                                state     <= C_GEMM_GO;

                            when ST_SOFTMAX =>
                                owner <= OWN_CORE;
                                idx   <= (others => '0');
                                row   <= 0;
                                phase <= (others => '0');
                                state <= C_SM_ADDR;

                            when ST_ATTN_V =>
                                set_gemm(SEQ_LEN, D_MODEL / PE_COLS, P_BASE,
                                         0, CTX_BASE, Q_BITS, 0);
                                bias_zero <= '1';
                                gs_actw   <= '1';
                                gs_wabase <= A(V_BASE);
                                gs_watok  <= '1';
                                gs_wastr  <= A(V_STRIDE);
                                state     <= C_GEMM_GO;

                            when ST_OUT_PROJ =>
                                set_gemm(OUT_PROJ_K, OUT_PROJ_TILES, CTX_BASE,
                                         OUT_PROJ_ROM_BASE, ATTN_BASE,
                                         OUT_PROJ_SHIFT, OP_BIAS_T);
                                state <= C_GEMM_GO;

                            when ST_RES1 =>
                                set_elem(ELEM_ADD, D_MODEL, X_BASE, ATTN_BASE,
                                         R1_BASE);
                                state <= C_ELEM_GO;

                            when ST_LN1 =>
                                ln_src <= A(R1_BASE);
                                ln_dst <= A(Y1_BASE);
                                state  <= C_LN_GO;

                            when ST_FC1 =>
                                set_gemm(FC1_K, FC1_TILES, Y1_BASE,
                                         FC1_ROM_BASE, H_BASE,
                                         FC1_SHIFT, FC1_BIAS_T);
                                state <= C_GEMM_GO;

                            when ST_GELU =>
                                set_elem(ELEM_GELU, D_FF, H_BASE, 0, H_BASE);
                                state <= C_ELEM_GO;

                            when ST_FC2 =>
                                set_gemm(FC2_K, FC2_TILES, H_BASE,
                                         FC2_ROM_BASE, F2_BASE,
                                         FC2_SHIFT, FC2_BIAS_T);
                                state <= C_GEMM_GO;

                            when ST_RES2 =>
                                set_elem(ELEM_ADD, D_MODEL, Y1_BASE, F2_BASE,
                                         R2_BASE);
                                state <= C_ELEM_GO;

                            when ST_LN2 =>
                                ln_src <= A(R2_BASE);
                                ln_dst <= A(Y2_BASE);
                                state  <= C_LN_GO;

                            when ST_GAP =>
                                set_elem(ELEM_GAP, D_MODEL, Y2_BASE, 0,
                                         GAP_BASE);
                                state <= C_ELEM_GO;

                            when ST_CLS =>
                                set_gemm(CLASSIFIER_K, CLS_TILES, GAP_BASE,
                                         CLASSIFIER_ROM_BASE, LOGIT_BASE,
                                         CLASSIFIER_SHIFT, CLS_BIAS_T);
                                state <= C_GEMM_GO;

                            when ST_ARGMAX =>
                                owner  <= OWN_CORE;
                                cls_i  <= 0;
                                best_i <= (others => '0');
                                best_v <= to_signed(-128, 8);
                                phase  <= (others => '0');
                                state  <= C_AM_ADDR;

                        end case;

                    -- ── Shared unit handshakes ──────────────────────────────
                    when C_GEMM_GO =>
                        owner    <= OWN_GEMM;
                        gs_start <= '1';
                        state    <= C_GEMM_WAIT;

                    when C_GEMM_WAIT =>
                        if gs_done = '1' then
                            stage <= stage_t'succ(stage);
                            state <= C_DISPATCH;
                        end if;

                    when C_ELEM_GO =>
                        owner    <= OWN_ELEM;
                        eo_start <= '1';
                        state    <= C_ELEM_WAIT;

                    when C_ELEM_WAIT =>
                        if eo_done = '1' then
                            stage <= stage_t'succ(stage);
                            state <= C_DISPATCH;
                        end if;

                    -- ── LayerNorm: two streamed passes over the same words ──
                    when C_LN_GO =>
                        owner    <= OWN_CORE;
                        ln_start <= '1';
                        idx      <= (others => '0');
                        phase    <= (others => '0');
                        state    <= C_LN_ADDR;

                    -- Pass one: read the region and feed the accumulators. The
                    -- memory reads a cycle after the address, so addressing and
                    -- feeding alternate through `phase`.
                    when C_LN_ADDR =>
                        if phase = 0 then
                            co_ra_addr <= ln_src + idx;
                            co_ra_re   <= '1';
                            phase      <= phase + 1;
                        elsif phase = 1 then
                            phase <= phase + 1;     -- memory latching
                        else
                            ln_word  <= ra_data;
                            ln_valid <= '1';
                            phase    <= (others => '0');
                            if idx = D_MODEL - 1 then
                                idx   <= (others => '0');
                                state <= C_LN_TURN;
                            else
                                idx <= idx + 1;
                            end if;
                        end if;

                    when C_LN_TURN =>
                        -- Wait for the module to finish its statistics pass and
                        -- ask for the data again.
                        if ln_pass = '1' then
                            idx      <= (others => '0');
                            ln_o_idx <= (others => '0');
                            phase    <= (others => '0');
                            state    <= C_LN_P2;
                        end if;

                    -- Pass two: re-stream the same words and store what comes
                    -- back out.
                    when C_LN_P2 =>
                        if phase = 0 then
                            co_ra_addr <= ln_src + idx;
                            co_ra_re   <= '1';
                            phase      <= phase + 1;
                        elsif phase = 1 then
                            phase <= phase + 1;     -- memory latching
                        else
                            ln_word  <= ra_data;
                            ln_valid <= '1';
                            phase    <= (others => '0');
                            if idx = D_MODEL - 1 then
                                idx   <= (others => '0');
                                state <= C_LN_FIN;
                            else
                                idx <= idx + 1;
                            end if;
                        end if;

                        -- Results come back in order, so they are counted
                        -- independently of the input stream rather than
                        -- inferred from it.
                        if ln_ovalid = '1' then
                            co_wr_addr <= ln_dst + ln_o_idx;
                            co_wr_data <= ln_out;
                            co_wr_we   <= '1';
                            ln_o_idx   <= ln_o_idx + 1;
                        end if;

                    when C_LN_FIN =>
                        -- Collect the final word, which appears one cycle after
                        -- the last one was fed in.
                        if ln_ovalid = '1' then
                            co_wr_addr <= ln_dst + ln_o_idx;
                            co_wr_data <= ln_out;
                            co_wr_we   <= '1';
                            ln_o_idx   <= ln_o_idx + 1;
                        end if;
                        if ln_busy = '0' then
                            stage <= stage_t'succ(stage);
                            state <= C_DISPATCH;
                        end if;

                    -- ── Softmax: one row at a time, then transpose back ─────
                    when C_SM_ADDR =>
                        co_ra_addr <= A(S_BASE) + idx;
                        co_ra_re   <= '1';
                        state      <= C_SM_SETTLE;

                    when C_SM_SETTLE =>
                        state <= C_SM_FEED;

                    when C_SM_FEED =>
                        -- The score matrix went out token-major with stride 1,
                        -- so this word is already one complete softmax row.
                        sm_row_in <= ra_data;
                        sm_valid  <= '1';
                        state     <= C_SM_STORE;

                    when C_SM_STORE =>
                        if sm_ovalid = '1' then
                            sm_buf(to_integer(idx(clog2(PE_ROWS) - 1 downto 0)))
                                <= sm_row_out;
                            if idx = SEQ_LEN - 1 then
                                idx   <= (others => '0');
                                state <= C_SM_WRITE;
                            else
                                idx   <= idx + 1;
                                state <= C_SM_ADDR;
                            end if;
                        end if;

                    -- Write the probabilities back feature-major: word j takes
                    -- element j of every stored row.
                    when C_SM_WRITE =>
                        for m in 0 to PE_ROWS - 1 loop
                            co_wr_data(m) <=
                                sm_buf(m)(to_integer(
                                    idx(clog2(PE_ROWS) - 1 downto 0)));
                        end loop;
                        co_wr_addr <= A(P_BASE) + idx;
                        co_wr_we   <= '1';

                        if idx = SEQ_LEN - 1 then
                            stage <= stage_t'succ(stage);
                            state <= C_DISPATCH;
                        else
                            idx <= idx + 1;
                        end if;

                    -- ── argmax over the class logits, first maximum wins ────
                    when C_AM_ADDR =>
                        co_ra_addr <= A(LOGIT_BASE) +
                                      to_unsigned(cls_i, co_ra_addr'length);
                        co_ra_re   <= '1';
                        state      <= C_AM_SETTLE;

                    when C_AM_SETTLE =>
                        state <= C_AM_CMP;

                    when C_AM_CMP =>
                        -- Lane 0 carries the logit: the pooled vector occupies
                        -- row 0 of the array, and the other rows are padding.
                        -- Strictly greater, so the earlier class keeps a tie.
                        if ra_data(0) > best_v then
                            best_v <= ra_data(0);
                            best_i <= to_unsigned(cls_i, 4);
                        end if;

                        if cls_i = N_CLASSES - 1 then
                            state <= C_DONE;
                        else
                            cls_i <= cls_i + 1;
                            state <= C_AM_ADDR;
                        end if;

                    when C_DONE =>
                        counting <= '0';
                        o_valid  <= '1';
                        stage    <= ST_PATCH_EMBED;
                        state    <= C_IDLE;

                end case;
            end if;
        end if;
    end process p_ctrl;

end architecture rtl;
