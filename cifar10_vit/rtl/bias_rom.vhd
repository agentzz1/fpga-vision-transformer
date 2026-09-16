--------------------------------------------------------------------------------
-- bias_rom.vhd -- per-tile accumulator preloads
--
-- The array starts a tile by preloading its accumulators with the bias rather
-- than clearing them, so a bias costs no extra cycle. Each tile needs PE_COLS
-- preloads, one per output channel, and they are already scaled by Q_SCALE by
-- sw/export_weights.py -- matching the golden model, which adds
-- bias * Q_SCALE into the accumulator before requantising.
--
-- One ROM entry therefore holds a whole tile's worth of preloads, so the
-- controller indexes it by tile index and gets all PE_COLS at once.
--
-- Stages without a bias (the QKV and output projections, and both attention
-- products) still occupy entries; theirs are zero. The classifier's padding
-- channels carry a large negative bias instead, so the two phantom classes
-- that round the output up to a whole tile can never win the argmax.
--
-- Contents come from rtl/bias_rom.hex, one 8-digit hex word per line, PE_COLS
-- lines per tile, generated alongside the weight ROM.
--------------------------------------------------------------------------------

library ieee;
    use ieee.std_logic_1164.all;
    use ieee.numeric_std.all;

library std;
    use std.textio.all;

    use work.vit_pkg.all;

entity bias_rom is
    generic (
        TILES     : positive := 256;            -- >= real tiles, power of two
        REAL_TILES : positive := 131;           -- tiles the hex file fills
        INIT_FILE : string   := "bias_rom.hex"
    );
    port (
        clk    : in  std_logic;
        i_addr : in  unsigned(clog2(TILES) - 1 downto 0);
        o_bias : out acc_col_t
    );
end entity bias_rom;

architecture rtl of bias_rom is

    type rom_t is array (0 to TILES - 1) of acc_col_t;

    impure function load_rom (path : string) return rom_t is
        file     f      : text;
        variable status : file_open_status;
        variable l      : line;
        variable word_s : string(1 to 8);
        variable rom    : rom_t := (others => (others => (others => '0')));
        variable idx    : natural := 0;         -- entry index across the ROM
        variable v      : signed(31 downto 0);

        function hex_digit (c : character) return integer is
        begin
            case c is
                when '0' to '9' => return character'pos(c) - character'pos('0');
                when 'a' to 'f' => return character'pos(c) - character'pos('a') + 10;
                when 'A' to 'F' => return character'pos(c) - character'pos('A') + 10;
                when others =>
                    report "bias_rom: bad hex character '" & c & "'"
                        severity failure;
                    return 0;
            end case;
        end function;
    begin
        file_open(status, f, path, read_mode);
        if status /= open_ok then
            report "bias_rom: cannot open '" & path &
                   "'; ROM left zeroed (expected only in unit tests)"
                severity warning;
            return rom;
        end if;

        while not endfile(f) and idx < REAL_TILES * PE_COLS loop
            readline(f, l);
            if l'length >= 8 then
                read(l, word_s);
                v := (others => '0');
                for i in 1 to 8 loop
                    v := v(27 downto 0) & signed(to_unsigned(hex_digit(word_s(i)), 4));
                end loop;
                rom(idx / PE_COLS)(idx mod PE_COLS) := resize(v, ACC_BITS);
                idx := idx + 1;
            end if;
        end loop;
        file_close(f);

        if idx /= REAL_TILES * PE_COLS then
            report "bias_rom: '" & path & "' held " & integer'image(idx) &
                   " entries, expected " & integer'image(REAL_TILES * PE_COLS)
                severity warning;
        end if;
        return rom;
    end function load_rom;

    constant ROM : rom_t := load_rom(INIT_FILE);

begin

    -- Synchronous read with no reset, so it infers block RAM.
    p_rom : process(clk) is
    begin
        if rising_edge(clk) then
            o_bias <= ROM(to_integer(i_addr));
        end if;
    end process p_rom;

end architecture rtl;
