-------------------------------------------------------------------------
-- Matthew Dwyer
-- Department of Electrical and Computer Engineering
-- Iowa State University
-------------------------------------------------------------------------

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

entity piped_mac is
  generic(
    C_DATA_WIDTH : integer := 4        
  );
  port (
    ACLK            : in  std_logic;
    ARESETN         : in  std_logic;

    -- AXIS slave (inputs)
    SD_AXIS_TREADY  : out std_logic;
    SD_AXIS_TDATA   : in  std_logic_vector(C_DATA_WIDTH*2-1 downto 0);  -- {b,a}
    SD_AXIS_TLAST   : in  std_logic;
    SD_AXIS_TUSER   : in  std_logic;  -- SOF: clear acc before add
    SD_AXIS_TVALID  : in  std_logic;
    SD_AXIS_TID     : in  std_logic_vector(7 downto 0);

    -- AXIS master (outputs)
    MO_AXIS_TVALID  : out std_logic;
    MO_AXIS_TDATA   : out std_logic_vector(31 downto 0);
    MO_AXIS_TLAST   : out std_logic;
    MO_AXIS_TREADY  : in  std_logic;
    MO_AXIS_TID     : out std_logic_vector(7 downto 0)
  );
end piped_mac;

architecture behavioral of piped_mac is

  -- S0: input capture (unpack & register)
  signal s0_fire     : std_logic; -- handshake TVALID&TREADY
  signal s0_a        : signed(C_DATA_WIDTH-1 downto 0);
  signal s0_b        : signed(C_DATA_WIDTH-1 downto 0);
  signal s0_tuser    : std_logic;
  signal s0_tlast    : std_logic;
  signal s0_tid      : std_logic_vector(7 downto 0);
  signal s0_valid    : std_logic := '0';

  -- S1: product + accumulator update
  signal s1_valid    : std_logic := '0';
  signal s1_prod32   : signed(31 downto 0);
  signal s1_tuser    : std_logic;
  signal s1_tlast    : std_logic;
  signal s1_tid      : std_logic_vector(7 downto 0);
  signal s1_prod32_q : signed(31 downto 0) := (others => '0');

  signal s_ready     : std_logic := '0';

  -- multiplier intermediate
  signal mult_wide   : signed(2*C_DATA_WIDTH-1 downto 0);

  -- 32-bit signed accumulator
  signal acc_q       : signed(31 downto 0) := (others => '0');
  signal acc_d       : signed(31 downto 0);
  signal acc_next    : signed(31 downto 0) := (others => '0');

  -- Output registers
  signal out_valid_q : std_logic := '0';
  signal out_last_q  : std_logic := '0';
  signal out_data_q  : std_logic_vector(31 downto 0) := (others => '0');
  signal out_tid_q   : std_logic_vector(7 downto 0)  := (others => '0');

begin
  s_ready <= '1';
  SD_AXIS_TREADY <= s_ready;  -- always ready to take next beat
  s0_fire <= SD_AXIS_TVALID and s_ready;

  -- -- Unpack is done into S0 registers (see sequential process).
  mult_wide <= s0_a * s0_b;
  s1_prod32 <= resize(mult_wide, 32);

  -- Accumulator next value computed in S1 when s1_valid='1'
  acc_d <= (s1_prod32) when (s1_tuser = '1')              -- SOF: clear then add first product
           else (acc_q + s1_prod32);                      -- normal accumulate


  -- S0 capture -> S1 MAC -> OUT regs

  process (ACLK)
    variable acc_next : signed(31 downto 0);
  begin
    if rising_edge(ACLK) then
      if ARESETN = '0' then
        -- Reset pipeline & outputs
        s0_valid    <= '0';
        s1_valid    <= '0';
        s0_a        <= (others => '0');
        s0_b        <= (others => '0');
        s0_tuser    <= '0';
        s0_tlast    <= '0';
        s0_tid      <= (others => '0');
        s1_tuser    <= '0';
        s1_tlast    <= '0';
        s1_tid      <= (others => '0');
        s1_prod32_q <= (others => '0');
        acc_q       <= (others => '0');
        out_valid_q <= '0';
        out_last_q  <= '0';
        out_data_q  <= (others => '0');
        out_tid_q   <= (others => '0');

      else
        -- Stage 0: capture inputs on handshake
        if s0_fire = '1' then
          -- Unpack {b,a} from TDATA: low half = a, high half = b
          s0_a     <= signed(SD_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
          s0_b     <= signed(SD_AXIS_TDATA(2*C_DATA_WIDTH-1 downto C_DATA_WIDTH));
          s0_tuser <= SD_AXIS_TUSER;
          s0_tlast <= SD_AXIS_TLAST;
          s0_tid   <= SD_AXIS_TID;
          s0_valid <= '1';
        else
          s0_valid <= '0';
        end if;

        -- Advance to S1: register product and control
        s1_valid <= s0_valid;
        s1_tuser <= s0_tuser;
        s1_tlast <= s0_tlast;
        s1_tid   <= s0_tid;
        if s0_valid = '1' then
          s1_prod32_q <= resize(s0_a * s0_b, 32);
        end if;

        -- S1: multiply + accumulate (aligned control/data)
        if s1_valid = '1' then
          if s1_tuser = '1' then
            acc_next := s1_prod32_q;            -- SOF: clear then add first product
          else
            acc_next := acc_q + s1_prod32_q;    -- normal accumulate
          end if;

          acc_q <= acc_next;

          if s1_tlast = '1' then
            out_data_q  <= std_logic_vector(acc_next);  -- includes last product
            out_last_q  <= '1';
            out_tid_q   <= s1_tid;
            out_valid_q <= '1';
          end if;
        end if;

        -- Output handshake: hold TVALID until consumed
        if (out_valid_q = '1') and (MO_AXIS_TREADY = '1') then
          out_valid_q <= '0';
          out_last_q  <= '0';
        end if;
      end if;
    end if;
  end process;

  -- outputs
  MO_AXIS_TDATA  <= out_data_q;
  MO_AXIS_TVALID <= out_valid_q;
  MO_AXIS_TLAST  <= out_last_q;
  MO_AXIS_TID    <= out_tid_q;

end architecture behavioral;

