----------------------------------------------------------------------------------
-- Input & Filter Index Generator
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------
-- Check diff adds are correct, incriment var at end of clock loop, tlast logic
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

    signal input_addr  : std_logic_vector(INPUT_ADDR_WIDTH-1 downto 0) := (others => '0');
    signal filter_addr : std_logic_vector(FILTER_ADDR_WIDTH-1 downto 0) := (others => '0');

    signal prev_conv_idle : std_logic := '1';
    signal running        : std_logic := '0';
    signal tvalid_reg     : std_logic := '0';
    signal tlast          : std_logic := '0';
    signal tlast_prev     : std_logic := '0';
    -- request a one-clock-cycle delayed update that runs the
    -- input/filter addr and s/r/c increments on the clock after
    -- `conv_idle` rises from '0' to '1'
    signal do_one_cycle_update : std_logic := '0';

    -- loop indices
    signal s : integer := 0;  -- along filter width
    signal r : integer := 0;  -- along filter height
    signal c : integer := 0;  -- along channels
    signal q : integer := 0;  -- along output width
    signal p : integer := 0;  -- along output height

    -- max values (stored as integers, computed from inputs)
    signal S_max : integer := 0;
    signal R_max : integer := 0;
    signal C_max : integer := 0;
    signal Q_max : integer := 0;
    signal P_max : integer := 0;

begin

    M_AXIS_TDATA_input_addr  <= input_addr;
    M_AXIS_TDATA_filter_addr <= filter_addr;
    M_AXIS_TVALID            <= tvalid_reg;

    -- TLAST combinational: last element while running
    tlast <= '1' when (running = '1' and
                              s = S_max and
                              r = R_max and
                              c = C_max and
                              q = Q_max and
                              p = P_max)
                    else '0';
    M_AXIS_TLAST <= '1' when (running = '1' and
                              s = S_max and
                              r = R_max and
                              c = C_max)
                    else '0';
    

    process(clk)
    begin
        if rising_edge(clk) then
            
            if rst = '1' or conv_idle = '1' then
                -- Global reset
                running     <= '0';
                tvalid_reg  <= '0';
                -- input_addr  <= (others => '0');
                -- filter_addr <= (others => '0');
                s <= 0; r <= 0; c <= 0; q <= 0; p <= 0;
                S_max <= 0; R_max <= 0; C_max <= 0; Q_max <= 0; P_max <= 0;

            -- elsif conv_idle = '1' then
            --     -- Idle: reset internal state, but keep dimension inputs free to change
            --     running     <= '0';
            --     tvalid_reg  <= '0';
            --     input_addr  <= (others => '0');
            --     filter_addr <= (others => '0');
            --     s <= 0; r <= 0; c <= 0; q <= 0; p <= 0;
            -- elsif tlast = '1' then
            --     -- Finished last element
            --     running     <= '0';
            --     tvalid_reg  <= '0';
            --     -- input_addr <= std_logic_vector(unsigned(input_end_diff_fh) - unsigned(input_end_diff_fw));
            --     filter_addr <= (others => '0');
            --     s <= 0; r <= 0; c <= 0; q <= 0; p <= 0; 
            --     S_max <= 0; R_max <= 0; C_max <= 0; Q_max <= 0; P_max <= 0;

            else
                S_max <= to_integer(unsigned(filter_w))  - 1;
                R_max <= to_integer(unsigned(filter_h))  - 1;
                C_max <= to_integer(unsigned(filter_c))  - 1;
                Q_max <= to_integer(unsigned(output_w))  - 1;
                P_max <= to_integer(unsigned(output_h))  - 1;

                
                
                if (prev_conv_idle = '1' and conv_idle = '0') then
                    running     <= '1';
                    tvalid_reg  <= '1';
                    -- input_addr  <= (others => '0');
                    -- filter_addr <= (others => '0');
                    s <= 0; r <= 0; c <= 0; q <= 0; p <= 0;
                -- elsif (conv_idle = '1' and prev_conv_idle = '0') then


                elsif running = '1' then
                    if (tvalid_reg = '1') and (M_AXIS_TREADY = '1' and conv_idle = '0') then

                        -- Last element just transferred?
                        if tlast = '1' then

                            running    <= '0';
                            tvalid_reg <= '0';

                        else

                            if s < S_max then
                                s          <= s + 1;
                                input_addr <= std_logic_vector(unsigned(input_addr) + 1);

                            else
                                s <= 0;
                                if r < R_max then
                                    r          <= r + 1;
                                    input_addr <= std_logic_vector(unsigned(input_addr) + 
                                                                   unsigned(input_end_diff_fw));
                                else
                                    r <= 0;
                                    if c < C_max then
                                        c          <= c + 1;
                                        input_addr <= std_logic_vector(unsigned(input_addr) + 
                                                                       unsigned(input_end_diff_fh));
                                    else
                                        c <= 0;
                                        if q < Q_max then
                                            q          <= q + 1;
                                            input_addr <= std_logic_vector(unsigned(input_addr) + 
                                                                           unsigned(input_end_diff_fc));
                                        else
                                            q <= 0;
                                            if p < P_max then
                                                p          <= p + 1;
                                                input_addr <= std_logic_vector(unsigned(input_addr) + 
                                                                               unsigned(input_end_diff_ow));
                                            else
                                                input_addr <= (others => '0');
                                                -- Shouldn't actually get here because
                                                -- we’d have hit the "last element" case above.
                                                p <= 0;
                                            end if;
                                        end if;
                                    end if;
                                end if;
                            end if;
                            if (s = S_max) and (r = R_max) and (c = C_max) then
                                filter_addr <= (others => '0');
                                tlast_prev <= '1';
                            else
                                filter_addr <= std_logic_vector(unsigned(filter_addr) + 1);
                            end if;
                            
                        end if;
                    end if; 
                end if; -- running
            end if; -- not reset, not idle
            if (prev_conv_idle = '0' and conv_idle = '1') then
                input_addr <= std_logic_vector(unsigned(input_addr) + 1);
                filter_addr <= std_logic_vector(unsigned(filter_addr) + 1);
                s <= s + 1;
                -- r <= r + 1;
                -- c <= c + 1;
                -- q <= q + 1;
                -- p <= p + 1;
            end if;

            prev_conv_idle <= conv_idle;
        end if; -- rising_edge
    end process;

end Behavioral;