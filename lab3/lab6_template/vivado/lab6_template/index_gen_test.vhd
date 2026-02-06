----------------------------------------------------------------------------------
-- Input & Filter Index Generator
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity index_gen is
    generic(
        DIM_WIDTH : integer := 32;
        INPUT_ADDR_WIDTH : integer := 32;
        FILTER_ADDR_WIDTH : integer := 32;
        OUTPUT_ADDR_WIDTH : integer := 32
    );
    port(
        filter_w : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Filter dimension width (Filter width)
        filter_h : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Filter dimension height (Filter height)
        filter_c : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Filter dimension channels (Filter channels == Input channels)
        output_w : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Output dimension width (Output width)
        output_h : in std_logic_vector(DIM_WIDTH-1 downto 0); -- Output dimension height (Output height)
        input_end_diff_fw : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing a filter row
        input_end_diff_fh : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing a filter column
        input_end_diff_fc : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing a filter channel
        input_end_diff_ow : in std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0); -- Amount to add to addr when completing an output row
        
        M_AXIS_TREADY : in std_logic;
        M_AXIS_TDATA_input_addr : out std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0);
        M_AXIS_TDATA_filter_addr : out std_logic_vector(FILTER_ADDR_WIDTH-1 downto 0);
        M_AXIS_TLAST : out std_logic;
        M_AXIS_TVALID : out std_logic;

        conv_idle : in std_logic; -- When the convolution is idle, reset the index generator. Starts counting on falling edge
        rst : in std_logic;
        clk : in std_logic
    );
end index_gen;

architecture Behavioral of index_gen is

signal inputaddr : std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0) := (others => '0');
signal filteraddr : std_logic_vector(FILTER_ADDR_WIDTH-1 downto 0) := (others => '0');
signal ready_d : std_logic := '0';

begin
process(M_AXIS_TREADY)
begin
    if rising_edge(M_AXIS_TREADY) then
        ready_d <= M_AXIS_TREADY;
    end if;
end process;

process(clk, rst)
variable fw : integer;
variable fh : integer;
variable fc : integer;
variable ow : integer;
variable oh : integer;

begin

    if(rising_edge(clk)) then
        if rst = '1' or conv_idle = '1' then
            inputaddr <= (others => '0');
            filteraddr <= (others => '0');
        else
            fw := to_integer(unsigned(filter_w));
            fh := to_integer(unsigned(filter_h));
            fc := to_integer(unsigned(filter_c));
            ow := to_integer(unsigned(output_w));
            oh := to_integer(unsigned(output_h));

            for p in 0 to fw loop
                for q in 0 to fh loop
                    for c in 0 to fc loop
                        for r in 0 to ow loop
                            for s in 0 to oh loop
                                M_AXIS_TDATA_input_addr <= inputaddr;
                                M_AXIS_TDATA_filter_addr <= filteraddr;
                                M_AXIS_TVALID <= '1';
                                M_AXIS_TLAST <= '0';
                                if ready_d = '1' then
                                    inputaddr <= std_logic_vector(unsigned(inputaddr) + 1);
                                    filteraddr <= std_logic_vector(unsigned(filteraddr) + 1);
                                end if;
                               -- wait until M_AXIS_TREADY = '1'; --- IGNORE ---
                            end loop;
                            filteraddr <= std_logic_vector(unsigned(filteraddr) + 1);
                            inputaddr <= std_logic_vector(unsigned(inputaddr) + unsigned(input_end_diff_ow));
                        end loop;
                        inputaddr <= std_logic_vector(unsigned(inputaddr) + unsigned(input_end_diff_fc));
                    end loop;
                    inputaddr <= std_logic_vector(unsigned(inputaddr) + unsigned(input_end_diff_fh));
                end loop;
                inputaddr <= std_logic_vector(unsigned(inputaddr) + unsigned(input_end_diff_fw));
            end loop;
            M_AXIS_TVALID <= '0';
            M_AXIS_TLAST <= '1';
        end if;
    end if;
end process;


end Behavioral;
