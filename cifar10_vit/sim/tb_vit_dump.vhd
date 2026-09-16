--------------------------------------------------------------------------------
-- tb_vit_dump.vhd -- runs one image and dumps every activation region
--
-- A diagnostic, not a pass/fail test. The whole-image testbench can only say
-- that the predicted class is wrong; this dumps the intermediate tensors so
-- sw/check_core_dump.py can compare them against the golden model's trace and
-- name the first stage that diverges.
--
-- Writes vectors/core_dump.txt: one section per region, each line one word.
--------------------------------------------------------------------------------

library ieee;
    use ieee.std_logic_1164.all;
    use ieee.numeric_std.all;

library std;
    use std.textio.all;

    use work.vit_pkg.all;

entity tb_vit_dump is
end entity tb_vit_dump;

architecture sim of tb_vit_dump is

    constant CLK_PERIOD : time     := 10 ns;
    constant ACT_DEPTH  : positive := 1024;

    signal clk  : std_logic := '0';
    signal rstn : std_logic := '0';
    signal done : boolean := false;

    signal word_in : q8_row_t := (others => (others => '0'));
    signal valid   : std_logic := '0';
    signal class_o : unsigned(3 downto 0);
    signal ovalid, busy, ready : std_logic;
    signal cycles  : unsigned(31 downto 0);

    signal dbg_addr : unsigned(clog2(ACT_DEPTH) - 1 downto 0) := (others => '0');
    signal dbg_re   : std_logic := '0';
    signal dbg_data : q8_row_t;

    type image_t is array (0 to PATCH_DIM - 1) of q8_row_t;

    -- Must match the memory map in vit_core.
    type region_t is record
        base : natural;
        len  : natural;
    end record;
    type region_arr is array (natural range <>) of region_t;
    constant REGIONS : region_arr := (
        (192, 64),    -- tokens
        (256, 64),    -- q
        (320, 64),    -- k
        (384, 64),    -- v      (token-major)
        (448, 16),    -- scores (token-major, stride 1)
        (464, 16),    -- probs
        (480, 64),    -- ctx
        (544, 64),    -- attn_out
        (672, 64),    -- y1
        (736, 128),   -- gelu (fc1 overwritten in place)
        (864, 64),    -- fc2
        (0,   64),    -- y2
        (64,  64),    -- gap
        (128, 12));   -- logits

begin

    clk <= not clk after CLK_PERIOD / 2 when not done else '0';

    dut : entity work.vit_core
        generic map (
            ACT_DEPTH => ACT_DEPTH,
            WROM_FILE => "../rtl/weights_rom.hex",
            BROM_FILE => "../rtl/bias_rom.hex",
            POS_FILE  => "../rtl/pos_embed.hex")
        port map (
            clk => clk, rstn => rstn,
            i_word => word_in, i_valid => valid, o_ready => ready,
            i_dbg_addr => dbg_addr, i_dbg_re => dbg_re, o_dbg_data => dbg_data,
            o_class => class_o, o_valid => ovalid, o_busy => busy,
            o_cycles => cycles);

    p_main : process is
        file     fin, fout : text;
        variable status : file_open_status;
        variable l, ol   : line;
        variable v       : integer;
        variable tag     : string(1 to 5);
        variable n_img   : integer;
        variable img     : image_t;
    begin
        rstn <= '0';
        wait for 10 * CLK_PERIOD;
        wait until rising_edge(clk);
        rstn <= '1';
        wait until rising_edge(clk);

        file_open(status, fin, "vectors/core_input.txt", read_mode);
        assert status = open_ok report "cannot open core_input.txt"
            severity failure;

        readline(fin, l);
        read(l, tag);
        read(l, n_img);
        for k in 0 to PATCH_DIM - 1 loop
            readline(fin, l);
            for m in 0 to PE_ROWS - 1 loop
                read(l, v);
                img(k)(m) := to_signed(v, 8);
            end loop;
        end loop;
        file_close(fin);

        wait until rising_edge(clk) and busy = '0';
        for k in 0 to PATCH_DIM - 1 loop
            word_in <= img(k);
            valid   <= '1';
            wait until rising_edge(clk);
        end loop;
        valid <= '0';

        wait until rising_edge(clk) and ovalid = '1';
        wait for 1 ns;
        report "image 0 -> class " & integer'image(to_integer(class_o)) &
               " in " & integer'image(to_integer(cycles)) & " cycles";

        -- Drain the memory through the debug port now that the core is idle.
        file_open(status, fout, "vectors/core_dump.txt", write_mode);
        for r in REGIONS'range loop
            write(ol, string'("REGION " & integer'image(r) & " base " &
                              integer'image(REGIONS(r).base) & " len " &
                              integer'image(REGIONS(r).len)));
            writeline(fout, ol);

            for w in 0 to REGIONS(r).len - 1 loop
                dbg_addr <= to_unsigned(REGIONS(r).base + w, dbg_addr'length);
                dbg_re   <= '1';
                wait until rising_edge(clk);
                wait until rising_edge(clk);
                wait for 1 ns;
                for m in 0 to PE_ROWS - 1 loop
                    write(ol, integer'image(to_integer(dbg_data(m))) &
                          string'(" "));
                end loop;
                writeline(fout, ol);
            end loop;
        end loop;
        dbg_re <= '0';
        file_close(fout);

        report "wrote vectors/core_dump.txt";
        done <= true;
        wait;
    end process p_main;

    p_watchdog : process is
    begin
        wait for 100 ms;
        if not done then
            report "TB FAIL: watchdog timeout" severity failure;
        end if;
        wait;
    end process p_watchdog;

end architecture sim;
