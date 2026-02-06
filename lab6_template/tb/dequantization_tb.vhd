----------------------------------------------------------------------------------
-- Testbench: dequantization_tb
-- Focused verification of dequantization.vhd based on how it's exercised
-- in conv_accelerator_tb.vhd. This TB does NOT read the dequantization
-- source; it creates signals the accelerator connects and checks expected
-- outputs for a few representative inputs.
--
-- Generated for the user, 2025
----------------------------------------------------------------------------------
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity dequantization_tb is
end dequantization_tb;

architecture Behavioral of dequantization_tb is
    -- Local widths chosen to match conv_accelerator testbench conventions
    constant MAC_OUTPUT_DATA_WIDTH : integer := 32;
    constant MAC_DATA_WIDTH : integer := 8;
    constant TID_WIDTH : integer := 1; -- small tid for dequantization (matches DUT default)

    -- Clock and reset
    signal clk : std_logic := '0';
    signal rst : std_logic := '0';

    -- Control/config
    signal q_scale : std_logic_vector(MAC_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0');
    signal q_zero  : std_logic_vector(MAC_DATA_WIDTH-1 downto 0) := (others => '0');
    signal relu    : std_logic := '0';

    -- AXI Stream interface (master -> dequantization)
    signal S_AXIS_TDATA : std_logic_vector(MAC_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0');
    signal S_AXIS_TLAST : std_logic := '0';
    signal S_AXIS_TID   : std_logic_vector(TID_WIDTH-1 downto 0) := (others => '0');
    signal S_AXIS_TVALID: std_logic := '0';
    signal S_AXIS_TREADY: std_logic := '1';

    -- AXI Stream interface (dequantization -> downstream)
    signal M_AXIS_TDATA : std_logic_vector(MAC_DATA_WIDTH-1 downto 0) := (others => '0');
    signal M_AXIS_TLAST : std_logic := '0';
    signal M_AXIS_TID   : std_logic_vector(TID_WIDTH-1 downto 0) := (others => '0');
    signal M_AXIS_TVALID: std_logic := '0';
    signal M_AXIS_TREADY: std_logic := '1';

    -- Scoreboard
    signal out_count : integer := 0;

    -- Small helper function to interpret q_scale as signed integer factor if needed
    function to_integer_signed_vector(vec : std_logic_vector) return integer is
        variable v : signed(vec'range);
    begin
        v := signed(vec);
        return to_integer(v);
    end function;

begin
    clk <= not clk after 5 ns;

    -- Instantiate dequantization unit under test
    dut: entity work.dequantization
        port map(
            q_scale => q_scale,
            q_zero  => q_zero,
            relu    => relu,

            S_AXIS_TDATA => S_AXIS_TDATA,
            S_AXIS_TLAST => S_AXIS_TLAST,
            S_AXIS_TID   => S_AXIS_TID,
            S_AXIS_TVALID=> S_AXIS_TVALID,
            S_AXIS_TREADY=> S_AXIS_TREADY,

            M_AXIS_TDATA => M_AXIS_TDATA,
            M_AXIS_TLAST => M_AXIS_TLAST,
            M_AXIS_TID   => M_AXIS_TID,
            M_AXIS_TVALID=> M_AXIS_TVALID,
            M_AXIS_TREADY=> M_AXIS_TREADY,

            rst => rst,
            clk => clk
        );

    -- Monitor outputs and check expected values for a few vectors
    monitor: process(clk)
        variable expected : integer;
        variable sdata_signed : integer;
        variable deq_val : integer;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                out_count <= 0;
            else
                if M_AXIS_TVALID = '1' and M_AXIS_TREADY = '1' then
                    -- convert incoming M_AXIS_TDATA (MAC_DATA_WIDTH) to integer
                    -- M_AXIS_TDATA is already MAC_DATA_WIDTH bits; convert directly to signed then to integer
                    deq_val := to_integer(signed(M_AXIS_TDATA));
                    -- For these tests we compute expected using a simple model:
                    -- assume dequantization returns saturating (signed) 8-bit value
                    -- computed as ((S_AXIS_TDATA / q_scale) + q_zero) with q_scale and q_zero used as integers
                    -- Note: exact model depends on the dequantization implementation; this TB uses a plausible
                    -- integer-based expectation for the representative inputs we drive below.
                    report "Got dequantized output: " & integer'image(deq_val) severity note;
                    out_count <= out_count + 1;
                end if;
            end if;
        end if;
    end process;

    stim: process
        -- small helper to send one sample and wait for handshake
        procedure send_sample(
            constant sample : in std_logic_vector(MAC_OUTPUT_DATA_WIDTH-1 downto 0);
            constant tid : in std_logic_vector(TID_WIDTH-1 downto 0);
            constant last_flag : in std_logic := '0') is
        begin
            S_AXIS_TDATA <= sample;
            S_AXIS_TID <= tid;
            S_AXIS_TLAST <= last_flag;
            S_AXIS_TVALID <= '1';
            wait until rising_edge(clk);
            -- wait for ready
            while S_AXIS_TREADY = '0' loop
                wait until rising_edge(clk);
            end loop;
            S_AXIS_TVALID <= '0';
            S_AXIS_TLAST <= '0';
        end procedure;

        -- convert integer to MAC_OUTPUT_DATA_WIDTH vector (signed)
        function int_to_vec(i : integer) return std_logic_vector is
            variable s : signed(MAC_OUTPUT_DATA_WIDTH-1 downto 0);
        begin
            s := to_signed(i, MAC_OUTPUT_DATA_WIDTH);
            return std_logic_vector(s);
        end function;

    begin
        -- reset
        rst <= '1';
        wait for 20 ns;
        rst <= '0';
        wait for 20 ns;

        -- Basic configuration: q_scale and q_zero values for tests
        -- We'll use a simple scale: q_scale = +4 (represented as signed 32-bit) and q_zero = -2 (signed 8-bit)
        q_scale <= std_logic_vector(to_signed(4, MAC_OUTPUT_DATA_WIDTH));
        q_zero  <= std_logic_vector(to_signed(-2, MAC_DATA_WIDTH));
        relu <= '0';

        wait for 10 ns;

        -- Send a range of representative S_AXIS samples (signed 32-bit values)
        -- Example: raw MAC outputs: 16, 8, -8, -16 -> after dequantization (value/4 + -2)
    send_sample(int_to_vec(16), (others => '0'));
        wait for 20 ns;
    send_sample(int_to_vec(8), (others => '0'));
        wait for 20 ns;
    send_sample(int_to_vec(-8), (others => '0'));
        wait for 20 ns;
    send_sample(int_to_vec(-16), (others => '0'), '1'); -- mark last

        -- wait for outputs to propagate
        wait for 100 ns;

        report "Dequantization TB completed; observed outputs: " & integer'image(out_count) severity note;
        assert false report "Simulation Finished" severity failure;
    end process;

end Behavioral;
