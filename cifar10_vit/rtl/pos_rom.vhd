--------------------------------------------------------------------------------
-- pos_rom.vhd -- learned positional embeddings
--
-- One word per feature, holding that feature across every token, matching
-- act_ram's layout so elem_op can add it straight into the projected tokens
-- without any rearrangement.
--
-- Contents come from rtl/pos_embed.hex (one 2-digit hex byte per line,
-- PE_ROWS bytes per word), written by sw/export_weights.py in this same order.
--------------------------------------------------------------------------------

library ieee;
    use ieee.std_logic_1164.all;
    use ieee.numeric_std.all;

library std;
    use std.textio.all;

    use work.vit_pkg.all;

entity pos_rom is
    generic (
        DEPTH     : positive := 64;
        INIT_FILE : string   := "pos_embed.hex"
    );
    port (
        clk    : in  std_logic;
        i_addr : in  unsigned(clog2(DEPTH) - 1 downto 0);
        i_re   : in  std_logic;
        o_data : out q8_row_t
    );
end entity pos_rom;

architecture rtl of pos_rom is

    type rom_t is array (0 to DEPTH - 1) of q8_row_t;

    impure function load_rom (path : string) return rom_t is
        file     f      : text;
        variable status : file_open_status;
        variable l      : line;
        variable byte_s : string(1 to 2);
        variable rom    : rom_t := (others => (others => (others => '0')));
        variable idx    : natural := 0;
        variable v      : integer;

        function hex_digit (c : character) return integer is
        begin
            case c is
                when '0' to '9' => return character'pos(c) - character'pos('0');
                when 'a' to 'f' => return character'pos(c) - character'pos('a') + 10;
                when 'A' to 'F' => return character'pos(c) - character'pos('A') + 10;
                when others =>
                    report "pos_rom: bad hex character '" & c & "'"
                        severity failure;
                    return 0;
            end case;
        end function;
    begin
        file_open(status, f, path, read_mode);
        if status /= open_ok then
            report "pos_rom: cannot open '" & path &
                   "'; ROM left zeroed (expected only in unit tests)"
                severity warning;
            return rom;
        end if;

        while not endfile(f) and idx < DEPTH * PE_ROWS loop
            readline(f, l);
            if l'length >= 2 then
                read(l, byte_s);
                v := hex_digit(byte_s(1)) * 16 + hex_digit(byte_s(2));
                if v > 127 then
                    v := v - 256;               -- two's complement byte
                end if;
                rom(idx / PE_ROWS)(idx mod PE_ROWS) := to_signed(v, 8);
                idx := idx + 1;
            end if;
        end loop;
        file_close(f);

        if idx /= DEPTH * PE_ROWS then
            report "pos_rom: '" & path & "' held " & integer'image(idx) &
                   " bytes, expected " & integer'image(DEPTH * PE_ROWS)
                severity warning;
        end if;
        return rom;
    end function load_rom;

    constant ROM : rom_t := load_rom(INIT_FILE);

begin

    p_rom : process(clk) is
    begin
        if rising_edge(clk) then
            if i_re = '1' then
                o_data <= ROM(to_integer(i_addr));
            end if;
        end if;
    end process p_rom;

end architecture rtl;
