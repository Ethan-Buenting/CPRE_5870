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
    type state_t is (IDLE, ACCUM, OUTT);
    signal state, state_n : state_t := IDLE;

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

    -- Latches for the current input beat while we do serial multiply
    signal a_reg, b_reg : signed(C_DATA_WIDTH-1 downto 0) := (others => '0');

    -- Runtime precision selection (8/4/2 bits) from SD_AXIS_TID(1 downto 0)
    signal sel_bits     : integer range 2 to 8 := 8; -- effective weight width
    signal bs_busy      : std_logic := '0';          -- '1' while doing serial steps
    signal bit_idx      : integer range 0 to 7 := 0; -- current serial bit index

    -- Latched frame controls for the current beat
    signal tlast_reg    : std_logic := '0';
    signal tuser_reg    : std_logic := '0';
    signal tid_reg      : std_logic_vector(7 downto 0) := (others => '0');

    -- Bit-serial partial sum and helpers
    signal prod_acc_u   : unsigned(2*C_DATA_WIDTH+2 downto 0) := (others => '0'); -- unsigned accumulator
    signal a_mag_u      : unsigned(C_DATA_WIDTH downto 0) := (others => '0');     -- |a|
    signal b_mag_u      : unsigned(C_DATA_WIDTH-1 downto 0) := (others => '0');   -- |b(selected)|
    signal res_sign     : std_logic := '0';                                       -- sign(a) xor sign(b_sel)
    signal prod_ready   : std_logic := '0';                                       -- one-cycle pulse when product ready

begin
    -- Input unpack 
    a_s <= signed(SD_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
    b_s <= signed(SD_AXIS_TDATA(C_DATA_WIDTH*2-1 downto C_DATA_WIDTH));

    -- READY: deassert while engine is busy or when an output is waiting
    s_ready <= '1' when (state = IDLE or state = ACCUM) and (out_valid_q = '0') and (bs_busy = '0') else '0';
    SD_AXIS_TREADY <= s_ready;

    s_fire <= '1' when (SD_AXIS_TVALID = '1' and s_ready = '1') else '0';
    m_fire <= '1' when (out_valid_q = '1' and MO_AXIS_TREADY = '1') else '0';

    -- Precision select  
    -- 00->8 bits, 01->4 bits, 10->2 bits (default 8)
    process(SD_AXIS_TID, bs_busy)
    begin
        if bs_busy = '1' then
            -- hold selection during an active multiply
            null;
        else
            case SD_AXIS_TID(1 downto 0) is
                when "00" => sel_bits <= 8;
                when "01" => sel_bits <= 4;
                when "10" => sel_bits <= 2;
                when others => sel_bits <= 8;
            end case;
        end if;
    end process;

    -- State Machine
    process(state, s_fire, m_fire, SD_AXIS_TUSER, SD_AXIS_TLAST, acc_q, prod_32, prod_ready)
    begin
        state_n <= state;
        acc_d   <= acc_q;

        case state is
            when IDLE =>
                if s_fire = '1' then
                    -- product will be computed by bit-serial engine; wait here
                    state_n <= IDLE;
                end if;
                if prod_ready = '1' then
                    -- First product of the frame
                    acc_d <= prod_32;  -- initialize accumulator to first product
                    if tlast_reg = '1' then
                        state_n <= OUTT;
                    else
                        state_n <= ACCUM;
                    end if;
                end if;

            when ACCUM =>
                if s_fire = '1' then
                    -- accept next beat and start computing, stay in ACCUM
                    state_n <= ACCUM;
                end if;
                if prod_ready = '1' then
                    acc_d <= acc_q + prod_32;
                    if tlast_reg = '1' then
                        state_n <= OUTT;
                    end if;
                end if;

            when OUTT =>
                if m_fire = '1' then
                    state_n <= IDLE;
                end if;

            when others =>
                state_n <= IDLE;
        end case;
    end process;

    mac_debug <= x"00000001";  -- sanity

    -- Sequential / datapath   
    process (ACLK)
        -- helpers for forming selected signed weight with proper sign bit
        variable w_sign  : std_logic;
        variable w_sel   : signed(C_DATA_WIDTH-1 downto 0);
        variable mask    : unsigned(C_DATA_WIDTH-1 downto 0);
        variable addend  : unsigned(prod_acc_u'length-1 downto 0);
        variable prod_signed : signed(prod_acc_u'length-1 downto 0);
    begin
        if rising_edge(ACLK) then
            if ARESETN = '0' then
                state       <= IDLE;
                acc_q       <= (others => '0');
                out_data_q  <= (others => '0');
                out_valid_q <= '0';
                out_last_q  <= '0';
                out_tid_q   <= (others => '0');

                -- engine
                a_reg       <= (others => '0');
                b_reg       <= (others => '0');
                tlast_reg   <= '0';
                tuser_reg   <= '0';
                tid_reg     <= (others => '0');

                bs_busy     <= '0';
                bit_idx     <= 0;
                prod_acc_u  <= (others => '0');
                a_mag_u     <= (others => '0');
                b_mag_u     <= (others => '0');
                res_sign    <= '0';
                prod_ready  <= '0';
                prod_wide   <= (others => '0');
                prod_32     <= (others => '0');

            else
                -- defaults
                state      <= state_n;
                acc_q      <= acc_d;
                prod_ready <= '0';

                -- Output gating (unchanged)
                if (state /= OUTT) and (state_n = OUTT) then
                    out_data_q  <= std_logic_vector(acc_d);
                    out_last_q  <= '1';
                    out_valid_q <= '1';
                    out_tid_q   <= tid_reg;  -- pass through the latched TID
                end if;
                if m_fire = '1' then
                    out_valid_q <= '0';
                    out_last_q  <= '0';
                end if;

                --   Start a new serial multiply when a beat arrives  
                if s_fire = '1' then
                    -- latch operands and frame controls
                    a_reg     <= a_s;
                    b_reg     <= b_s;
                    tlast_reg <= SD_AXIS_TLAST;
                    tuser_reg <= SD_AXIS_TUSER;
                    tid_reg   <= SD_AXIS_TID;

                    -- form selected signed weight (lower sel_bits, with sign in MSB of slice)
                    w_sign := b_s(sel_bits-1);                        -- runtime sign bit of the selected slice
                    w_sel  := (others => w_sign);                     -- start with sign-extended pattern
                    for i in 0 to C_DATA_WIDTH-1 loop                 -- <<< fixed, compile-time loop bounds
                      if i = C_DATA_WIDTH-1 then                      -- keep MSB as sign
                        w_sel(i) := w_sign;
                      elsif i < sel_bits then                         -- only lower sel_bits take original bits
                        w_sel(i) := b_s(i);
                      else
                        w_sel(i) := w_sign;                           -- sign-extend above the slice
                      end if;
                    end loop;

                    -- compute magnitudes and result sign
                    a_mag_u  <= resize(unsigned(abs(a_s)), a_mag_u'length);
                    b_mag_u  <= unsigned(abs(w_sel));
                    res_sign <= a_s(C_DATA_WIDTH-1) xor w_sign;

                    -- init serial engine
                    prod_acc_u <= (others => '0');
                    bit_idx    <= 0;
                    bs_busy    <= '1';
                end if;

                -- Bit-serial engine
                if bs_busy = '1' then
                    -- add shifted |a| when the current bit of |b| is '1'
                    if b_mag_u(bit_idx) = '1' then
                        addend := (others => '0');
                        addend(addend'low + a_mag_u'length-1 downto addend'low) :=
                            resize(a_mag_u, addend'length)(a_mag_u'length-1 downto 0);
                        prod_acc_u <= prod_acc_u + shift_left(addend, bit_idx);
                    end if;

                    -- advance bit index
                    if bit_idx = sel_bits-1 then
                        -- done: apply sign and publish product
                        bs_busy <= '0';

                        prod_signed := signed(resize(prod_acc_u, prod_signed'length));
                        if res_sign = '1' then
                            prod_signed := -prod_signed;
                        end if;

                        -- drive legacy product signals
                        prod_wide <= resize(prod_signed, prod_wide'length);
                        prod_32   <= resize(prod_signed, 32);
                        prod_ready <= '1';
                    else
                        bit_idx <= bit_idx + 1;
                    end if;
                end if;

            end if;
        end if;
    end process;

    -- AXIS master outputs 
    MO_AXIS_TDATA  <= out_data_q;
    MO_AXIS_TVALID <= out_valid_q;
    MO_AXIS_TLAST  <= out_last_q;
    MO_AXIS_TID    <= out_tid_q;

end architecture rtl;
