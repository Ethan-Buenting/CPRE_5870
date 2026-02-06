-- Used Chat4 to generate the edge cases to test
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
entity tb_staged_mac is
end entity;

architecture mixed of tb_staged_mac is 
    constant C_DATA_WIDTH : integer := 8;

    signal ACLK : std_logic := '0';
    signal ARESETN: std_logic := '0';
    signal passing: std_logic := '0';


    signal SD_AXIS_TREADY : std_logic;
    signal SD_AXIS_TDATA : std_logic_vector(C_DATA_WIDTH*2-1 downto 0);
    signal SD_AXIS_TLAST : std_logic;
    signal SD_AXIS_TUSER : std_logic;
    signal SD_AXIS_TVALID : std_logic;
    signal SD_AXIS_TID : std_logic_vector(7 downto 0);


    signal MO_AXIS_TVALID : std_logic;
    signal MO_AXIS_TDATA : std_logic_vector(31 downto 0);
    signal MO_AXIS_TLAST : std_logic;
    signal MO_AXIS_TREADY : std_logic := '1';
    signal MO_AXIS_TID : std_logic_vector(7 downto 0);

    function mult(a, b : integer) return std_logic_vector is
        variable a_s : signed(C_DATA_WIDTH-1 downto 0);
        variable b_s : signed(C_DATA_WIDTH-1 downto 0);
        variable r : std_logic_vector(C_DATA_WIDTH*2-1 downto 0);
    begin
        a_s := to_signed(a, C_DATA_WIDTH);
        b_s := to_signed(b, C_DATA_WIDTH);
        r(C_DATA_WIDTH-1 downto 0) := std_logic_vector(a_s);
        r(C_DATA_WIDTH*2-1 downto C_DATA_WIDTH) := std_logic_vector(b_s);
        return r;
    end function;

    begin
        clk: process
        begin
            ACLK <= '0'; wait for 5ns;
            ACLK <= '1'; wait for 5ns;
        end process;

        
        SMAC: entity work.staged_mac
            generic map(
                C_DATA_WIDTH => C_DATA_WIDTH
            ) port map (
                ACLK => ACLK,
                ARESETN => ARESETN,
                SD_AXIS_TREADY => SD_AXIS_TREADY,
                SD_AXIS_TDATA => SD_AXIS_TDATA,
                SD_AXIS_TLAST => SD_AXIS_TLAST,
                SD_AXIS_TUSER => SD_AXIS_TUSER,
                SD_AXIS_TVALID => SD_AXIS_TVALID,
                SD_AXIS_TID => SD_AXIS_TID,
                MO_AXIS_TVALID => MO_AXIS_TVALID,
                MO_AXIS_TDATA => MO_AXIS_TDATA,
                MO_AXIS_TLAST => MO_AXIS_TLAST,
                MO_AXIS_TREADY => MO_AXIS_TREADY,
                MO_AXIS_TID => MO_AXIS_TID
            );

        stimulus: process
            variable expected : integer;
        begin
            ARESETN <= '0';
            SD_AXIS_TVALID <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TID <= x"2A";
            wait for 40 ns;
            ARESETN <= '1';
            wait for 40 ns;

            -- Test 1 normal, sum of 3 term mult
            expected := 1*5 + (-3)*10 + 7*(-9);

            wait until rising_edge(ACLK) and SD_AXIS_TREADY ='1';
            SD_AXIS_TDATA <= mult(1,5);
            SD_AXIS_TUSER <= '1';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TDATA <= mult(-3,10);
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TDATA <= mult(7,-9);
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TLAST <= '1';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TVALID <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TUSER <= '0';

            wait until MO_AXIS_TVALID = '1';
            if signed(MO_AXIS_TDATA) = to_signed(expected, 32) then
                passing <= '1';
                wait for 50 ns;
                passing <= '0';
            end if;
            wait until rising_edge(ACLK);

            -- Test 2 upper end of i8 values
            
            expected := 127*127+ (-128)*(-128)+ 127*(-128);
            MO_AXIS_TREADY <= '0';

            wait until rising_edge(ACLK) and SD_AXIS_TREADY ='1';
            SD_AXIS_TDATA <= mult(127,127);
            SD_AXIS_TUSER <= '1';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TDATA <= mult(-128,-128);
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TDATA <= mult(127,-128);
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TLAST <= '1';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TVALID <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TUSER <= '0';

            wait until MO_AXIS_TVALID = '1';
            if signed(MO_AXIS_TDATA) = to_signed(expected, 32) then
                passing <= '1';
                wait for 50 ns;
                passing <= '0';
            end if;
            wait until rising_edge(ACLK);

            -- Test 1 normal, sum of 3 term mult
            expected := 0;

            wait until rising_edge(ACLK) and SD_AXIS_TREADY ='1';
            SD_AXIS_TDATA <= mult(0,0);
            SD_AXIS_TUSER <= '1';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TDATA <= mult(0,0);
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TDATA <= mult(0,0);
            SD_AXIS_TUSER <= '0';
            SD_AXIS_TLAST <= '1';
            SD_AXIS_TVALID <= '1';
            wait until rising_edge(ACLK);
            SD_AXIS_TVALID <= '0';
            SD_AXIS_TLAST <= '0';
            SD_AXIS_TUSER <= '0';

            wait until MO_AXIS_TVALID = '1';
            if signed(MO_AXIS_TDATA) = to_signed(expected, 32) then
                passing <= '1';
                wait for 50 ns;
                passing <= '0';
            end if;
            wait until rising_edge(ACLK);

            wait;
        end process;
end architecture;

