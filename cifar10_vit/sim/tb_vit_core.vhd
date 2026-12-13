--------------------------------------------------------------------------------
-- tb_vit_core.vhd -- whole-image check of the accelerator against the reference
--
-- Feeds real CIFAR-10 test images through vit_core and compares the predicted
-- class against sw/golden_model.py, which is the specification the whole design
-- is built to reproduce. Every module below has already been proven bit-exact
-- in isolation; this is the test that says the sequencing, the memory map, the
-- two token-major layouts and the argmax all agree as a system.
--
-- Vectors come from sw/gen_core_vectors.py:
--     sim/vectors/core_input.txt   IMAGE n, then PATCH_DIM feature-major words
--     sim/vectors/core_expect.txt  one line per image: index, label, prediction
--
-- The design reads its coefficients straight out of the same ROM images the
-- Vivado build would use, so a weight-ordering mistake shows up here rather
-- than on the board.
--------------------------------------------------------------------------------

library ieee;
    use ieee.std_logic_1164.all;
    use ieee.numeric_std.all;

library std;
    use std.textio.all;

    use work.vit_pkg.all;

entity tb_vit_core is
end entity tb_vit_core;

architecture sim of tb_vit_core is

    constant CLK_PERIOD : time := 10 ns;        -- 100 MHz, the design target

    signal clk  : std_logic := '0';
    signal rstn : std_logic := '0';
    signal done : boolean := false;

    signal word_in : q8_row_t := (others => (others => '0'));
    signal valid   : std_logic := '0';
    signal ready   : std_logic;
    signal class_o : unsigned(3 downto 0);
    signal ovalid  : std_logic;
    signal busy    : std_logic;
    signal cycles  : unsigned(31 downto 0);

    type image_t is array (0 to PATCH_DIM - 1) of q8_row_t;

begin

    clk <= not clk after CLK_PERIOD / 2 when not done else '0';

    dut : entity work.vit_core
        generic map (
            ACT_DEPTH => 1024,
            WROM_FILE => "../rtl/weights_rom.hex",
            BROM_FILE => "../rtl/bias_rom.hex",
            POS_FILE  => "../rtl/pos_embed.hex"
        )
        port map (
            clk => clk, rstn => rstn,
            i_word => word_in, i_valid => valid, o_ready => ready,
            o_class => class_o, o_valid => ovalid, o_busy => busy,
            o_cycles => cycles
        );

    p_main : process is
        file     fin, fex : text;
        variable status   : file_open_status;
        variable l        : line;
        variable v        : integer;
        variable tag      : string(1 to 5);
        variable img      : image_t;
        variable n_img, label_v, expect_v : integer;
        variable images   : natural := 0;
        variable errors   : natural := 0;
        variable agree    : natural := 0;
        variable cyc_min  : natural := natural'high;
        variable cyc_max  : natural := 0;
        variable cyc_sum  : natural := 0;
        variable got      : integer;
    begin
        rstn <= '0';
        wait for 10 * CLK_PERIOD;
        wait until rising_edge(clk);
        rstn <= '1';
        wait until rising_edge(clk);

        file_open(status, fin, "vectors/core_input.txt", read_mode);
        assert status = open_ok
            report "cannot open vectors/core_input.txt " &
                   "(run: cd ../sw && python3 gen_core_vectors.py)"
            severity failure;
        file_open(status, fex, "vectors/core_expect.txt", read_mode);
        assert status = open_ok
            report "cannot open vectors/core_expect.txt" severity failure;

        while not endfile(fin) loop
            readline(fin, l);
            next when l'length < 5;
            read(l, tag);                       -- "IMAGE"
            read(l, n_img);

            for k in 0 to PATCH_DIM - 1 loop
                readline(fin, l);
                for m in 0 to PE_ROWS - 1 loop
                    read(l, v);
                    img(k)(m) := to_signed(v, 8);
                end loop;
            end loop;

            readline(fex, l);
            read(l, v);                         -- image index
            read(l, label_v);
            read(l, expect_v);

            -- ── Stream the image in ─────────────────────────────────────────
            wait until rising_edge(clk) and busy = '0';
            for k in 0 to PATCH_DIM - 1 loop
                word_in <= img(k);
                valid   <= '1';
                wait until rising_edge(clk);
            end loop;
            valid <= '0';

            -- ── Wait for the prediction ─────────────────────────────────────
            wait until rising_edge(clk) and ovalid = '1';
            wait for 1 ns;

            images := images + 1;
            got := to_integer(class_o);
            cyc_sum := cyc_sum + to_integer(cycles);
            if to_integer(cycles) < cyc_min then
                cyc_min := to_integer(cycles);
            end if;
            if to_integer(cycles) > cyc_max then
                cyc_max := to_integer(cycles);
            end if;

            if got = expect_v then
                agree := agree + 1;
            else
                if errors < 10 then
                    report "MISMATCH image " & integer'image(n_img) &
                           ": golden model says " & integer'image(expect_v) &
                           ", hardware says " & integer'image(got) &
                           " (true label " & integer'image(label_v) & ")"
                        severity error;
                end if;
                errors := errors + 1;
            end if;
        end loop;
        file_close(fin);
        file_close(fex);

        report "images=" & integer'image(images) &
               " agree=" & integer'image(agree) &
               " mismatches=" & integer'image(errors);
        report "cycles per image: min " & integer'image(cyc_min) &
               " max " & integer'image(cyc_max) &
               " mean " & integer'image(cyc_sum / images);

        assert images >= 20
            report "TB FAIL: only " & integer'image(images) &
                   " images read; the vector file looks truncated"
            severity failure;
        assert errors = 0
            report "TB FAIL: " & integer'image(errors) &
                   " of " & integer'image(images) &
                   " images disagree with the golden model"
            severity failure;

        report "VIT_CORE PASS: " & integer'image(agree) & "/" &
               integer'image(images) &
               " whole images match the golden model, mean " &
               integer'image(cyc_sum / images) & " cycles/image";
        done <= true;
        wait;
    end process p_main;

    p_watchdog : process is
    begin
        wait for 200 ms;
        if not done then
            report "TB FAIL: watchdog timeout" severity failure;
        end if;
        wait;
    end process p_watchdog;

end architecture sim;
