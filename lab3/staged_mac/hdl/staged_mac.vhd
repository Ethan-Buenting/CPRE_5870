-------------------------------------------------------------------------
-- Matthew Dwyer
-- Department of Electrical and Computer Engineering
-- Iowa State University
-------------------------------------------------------------------------


-- staged_mac.vhd
-------------------------------------------------------------------------
-- DESCRIPTION: This file contains a basic staged axi-stream mac unit. It
-- multiplies two integer values together and accumulates them.
--
-- NOTES:
-- 10/25/21 by MPD::Inital template creation
-- 9/5/25 by CWS::Minor changes to remove Qx.x
-------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

entity staged_mac is
  generic(
      C_DATA_WIDTH : integer := 8
    );
	port (
        ACLK	: in	std_logic;
		ARESETN	: in	std_logic;       

		SD_AXIS_TREADY	: out	std_logic;
		SD_AXIS_TDATA	: in	std_logic_vector(C_DATA_WIDTH*2-1 downto 0); 
		SD_AXIS_TLAST	: in	std_logic;
        SD_AXIS_TUSER   : in    std_logic;  
		SD_AXIS_TVALID	: in	std_logic;
        SD_AXIS_TID     : in    std_logic_vector(7 downto 0);

		MO_AXIS_TVALID	: out	std_logic;
		MO_AXIS_TDATA	: out	std_logic_vector(31 downto 0);
		MO_AXIS_TLAST	: out	std_logic;
		MO_AXIS_TREADY	: in	std_logic;
		MO_AXIS_TID     : out   std_logic_vector(7 downto 0)
    );

attribute SIGIS : string; 
attribute SIGIS of ACLK : signal is "Clk"; 

end staged_mac;


architecture rtl of staged_mac is
    -- Internal Signals
	
	
	-- Mac state
    type state_t is (IDLE, ACCUM, OUTT);
    signal state, state_n : state_t := IDLE;
	
	-- Debug signals, make sure we aren't going crazy
    signal mac_debug : std_logic_vector(31 downto 0);

    signal a_s, b_s     : signed(C_DATA_WIDTH-1 downto 0);
    signal prod_wide    : signed(2*C_DATA_WIDTH-1 downto 0);
    signal prod_32      : signed(31 downto 0);

    signal acc_q, acc_d : signed(31 downto 0) := (others => '0');

    signal out_data_q   : std_logic_vector(31 downto 0) := (others => '0');
    signal out_valid_q  : std_logic := '0';
    signal out_last_q   : std_logic := '0';
    signal out_tid_q    : std_logic_vector(7 downto 0) := (others => '0');

    signal s_ready, s_fire, m_fire      : std_logic;
    signal sof          : std_logic := '0';

begin
    a_s <= signed(SD_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
    b_s <= signed(SD_AXIS_TDATA(C_DATA_WIDTH*2-1 downto C_DATA_WIDTH));
    prod_wide <= a_s * b_s;
    prod_32 <= resize(prod_wide, 32);


    s_ready <= '1' when (state = IDLE or state = ACCUM) and (out_valid_q = '0') else '0';
    SD_AXIS_TREADY <= s_ready;


    s_fire <= '1' when (SD_AXIS_TVALID = '1' and s_ready = '1') else '0';
    m_fire <= '1' when (out_valid_q = '1' and MO_AXIS_TREADY = '1') else '0';
    process(state, s_fire, m_fire, SD_AXIS_TUSER, SD_AXIS_TLAST, acc_q, prod_32)
    begin
        state_n <= state;
        acc_d <= acc_q;


        case state is
            when IDLE =>
            -- Await first beat move to ACCUM once data arrives
                if s_fire = '1' then
                    if SD_AXIS_TUSER = '1' then
                    -- Start of frame clear acc add first product
                        acc_d <= prod_32;
                    else
                        -- If not explicitly marked SOF still treat as start and add
                        acc_d <= prod_32; 
                    end if;


                    if SD_AXIS_TLAST = '1' then
                    -- Single-beat frame emit result next
                        state_n <= OUTT;
                    else
                        state_n <= ACCUM;
                    end if;
                end if;


            when ACCUM =>
                if s_fire = '1' then
                    -- Accumulate subsequent products
                    acc_d <= acc_q + prod_32;
                    if SD_AXIS_TLAST = '1' then
                        state_n <= OUTT;
                    end if;
                end if;


            when OUTT =>
                -- Stay until master side consumes the result
                if m_fire = '1' then
                    state_n <= IDLE;
                end if;


            when others =>
                state_n <= IDLE;
        end case;
    end process;

    mac_debug <= x"00000001";  -- Double checking sanity
   
    process (ACLK) is
    begin 
        if rising_edge(ACLK) then  
        -- Reset values if reset is low
            if ARESETN = '0' then  
                state       <= IDLE;
                acc_q       <= (others => '0');
                out_data_q  <= (others => '0');
                out_valid_q <= '0';
                out_last_q  <= '0';
                out_tid_q   <= (others => '0');

            else
                state <= state_n;
                acc_q <= acc_d;
                
                if (state /= OUTT) and (state_n = OUTT) then
                    out_data_q <= std_logic_vector(acc_d);
                    out_last_q <= '1';
                    out_valid_q<= '1';
                    out_tid_q  <= SD_AXIS_TID;
                end if;
                
                if m_fire ='1' then
                    out_valid_q <= '0';
                    out_last_q  <= '0';
                end if;
            end if;  
        end if;  
    end process;

    MO_AXIS_TDATA <= out_data_q;
    MO_AXIS_TVALID <= out_valid_q;
    MO_AXIS_TLAST <= out_last_q;
    MO_AXIS_TID <= out_tid_q;
end architecture rtl;
