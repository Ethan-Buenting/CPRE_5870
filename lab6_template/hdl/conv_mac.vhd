----------------------------------------------------------------------------------
-- Convolutional MAC Unit
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

entity conv_mac is
  generic(
      C_DATA_WIDTH : integer := 32;
      C_OUTPUT_DATA_WIDTH : integer := 32
    );
    port (  
        S_AXIS_TREADY : out std_logic;
        S_AXIS_TDATA  : in  std_logic_vector(C_DATA_WIDTH*2-1 downto 0);
        S_AXIS_TLAST  : in  std_logic;
        S_AXIS_TVALID : in  std_logic;

        bias : in std_logic_vector(C_OUTPUT_DATA_WIDTH-1 downto 0);

        M_AXIS_TREADY : in  std_logic;
        M_AXIS_TDATA  : out std_logic_vector(C_OUTPUT_DATA_WIDTH-1 downto 0);
        M_AXIS_TLAST  : out std_logic;
        M_AXIS_TVALID : out std_logic;

        rst : in std_logic;
        clk : in std_logic
    );

end conv_mac;


architecture behavioral of conv_mac is

  signal s0_fire     : std_logic; 
  signal s0_a        : signed(C_DATA_WIDTH-1 downto 0);
  signal s0_b        : signed(C_DATA_WIDTH-1 downto 0);
  signal s0_tuser    : std_logic;
  signal s0_tlast    : std_logic;
  signal s0_tid      : std_logic_vector(7 downto 0);
  signal s0_valid    : std_logic := '0';

  signal s1_a        : signed(C_DATA_WIDTH-1 downto 0) := (others => '0'); -- stage1 reg
  signal s1_b        : signed(C_DATA_WIDTH-1 downto 0) := (others => '0');
  signal s1_tuser    : std_logic := '0';
  signal s1_tlast    : std_logic := '0';
  signal s1_tid      : std_logic_vector(7 downto 0) := (others => '0');
  signal s1_valid    : std_logic := '0';


  signal s2_prod_q : signed(C_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0'); -- stage2 product register
  -- synthesis attribute to encourage mapping to DSP blocks (tool hint; may be tool/version dependent)
  attribute use_dsp : string;
  attribute use_dsp of s2_prod_q : signal is "yes";
  signal s2_tuser    : std_logic := '0';
  signal s2_tlast    : std_logic := '0';
  signal s2_tid      : std_logic_vector(7 downto 0) := (others => '0');
  signal s2_valid    : std_logic := '0';

  -- New signals: track first product-of-frame to apply bias
  signal pending_first : std_logic := '1'; -- next product entering pipeline will be first (starts true after reset)
  signal is_first_s2   : std_logic := '0'; -- indicates the s2 product is the first of a frame

  signal s3_acc_q    : signed(C_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0'); -- stage3 accum register (optional mirror)
  signal s3_tuser    : std_logic := '0';
  signal s3_tlast    : std_logic := '0';
  signal s3_tid      : std_logic_vector(7 downto 0) := (others => '0');
  signal s3_valid    : std_logic := '0';

  signal s_ready     : std_logic := '0';

  -- multiplier intermediate
  signal mult_wide   : signed(2*C_DATA_WIDTH-1 downto 0);

  -- output-width signed accumulator (parameterized)
  signal acc_q       : signed(C_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0');
  signal acc_d       : signed(C_OUTPUT_DATA_WIDTH-1 downto 0);
  signal acc_next    : signed(C_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0');

  signal out_valid_q : std_logic := '0';
  signal out_last_q  : std_logic := '0';
  signal out_data_q  : std_logic_vector(C_OUTPUT_DATA_WIDTH-1 downto 0) := (others => '0');
  signal out_tid_q   : std_logic_vector(7 downto 0)  := (others => '0');

begin
  s_ready <= not out_valid_q;   -- stop accepting a new frame while one result is pending
  S_AXIS_TREADY <= s_ready;

  s0_fire <= S_AXIS_TVALID and s_ready;

  -- -- -- Unpack is done into S0 registers (see sequential process).
  -- mult_wide <= s0_a * s0_b;
  -- s1_prod32 <= resize(mult_wide, 32);

  -- -- Accumulator next value computed in S1 when s1_valid='1'
  -- acc_d <= (s1_prod32) when (s1_tuser = '1')              -- SOF: clear then add first product
  --          else (acc_q + s1_prod32);                      -- normal accumulate


  -- S0 capture -> S1 MAC -> OUT regs

  process (clk)
    variable acc_next_var : signed(C_OUTPUT_DATA_WIDTH-1 downto 0);
  begin
    if rising_edge(clk) then
      if rst = '1' then
        -- reset pipeline regs
        s0_valid    <= '0';
        s1_valid    <= '0';
        s2_valid    <= '0';
        s3_valid    <= '0';
        s0_a        <= (others => '0');
        s0_b        <= (others => '0');
        s0_tuser    <= '0';
        s0_tlast    <= '0';
        s0_tid      <= (others => '0');
        s1_a        <= (others => '0');
        s1_b        <= (others => '0');
        s1_tuser    <= '0';
        s1_tlast    <= '0';
        s1_tid      <= (others => '0');
  s2_prod_q <= (others => '0');
        s2_tuser    <= '0';
        s2_tlast    <= '0';
        s2_tid      <= (others => '0');
        acc_q       <= (others => '0');
        out_valid_q <= '0';
        out_last_q  <= '0';
        out_data_q  <= (others => '0');
        out_tid_q   <= (others => '0');
        pending_first <= '1';
        is_first_s2 <= '0';

      else
        -- Stage 0: capture inputs when handshaking
        if s0_fire = '1' then
          s0_a     <= signed(S_AXIS_TDATA(C_DATA_WIDTH-1 downto 0));
          s0_b     <= signed(S_AXIS_TDATA(2*C_DATA_WIDTH-1 downto C_DATA_WIDTH));
          -- no TUSER/TID in this interface; set internal control signals to defaults
          s0_tuser <= '0';
          s0_tlast <= S_AXIS_TLAST;
          s0_tid   <= (others => '0');
          s0_valid <= '1';
        else
          s0_valid <= '0';
        end if;

        --stage 1 register operands / control 
        s1_valid <= s0_valid;
        s1_tuser <= s0_tuser;
        s1_tlast <= s0_tlast;
        s1_tid   <= s0_tid;
        if s0_valid = '1' then
          s1_a <= s0_a;
          s1_b <= s0_b;
        end if;

        --stage 2 perform multiply and register product
        s2_valid <= s1_valid;
        s2_tuser <= s1_tuser;
        s2_tlast <= s1_tlast;
        s2_tid   <= s1_tid;
        if s1_valid = '1' then
          s2_prod_q <= resize(s1_a * s1_b, C_OUTPUT_DATA_WIDTH);
          -- propagate whether this s2 product is the first of a frame (consume pending_first only when a product enters)
          is_first_s2 <= pending_first;
          if pending_first = '1' then
            pending_first <= '0';
          end if;
        else
          is_first_s2 <= '0';
        end if;

        -- if this s2 beat is the last of the frame, mark next frame's first indicator
        if s2_valid = '1' and s2_tlast = '1' then
          pending_first <= '1';
        end if;

        --stage 3 accumulate (take registered product), register acc/control
        s3_valid <= s2_valid;
        s3_tuser <= s2_tuser;
        s3_tlast <= s2_tlast;
        s3_tid   <= s2_tid;
        if s2_valid = '1' then
          if is_first_s2 = '1' then
            -- first product of a frame: add bias to the product
            acc_next_var := s2_prod_q + signed(bias);
          else
            acc_next_var := acc_q + s2_prod_q;
          end if;
          acc_q <= acc_next_var;
          s3_acc_q <= acc_next_var;
        end if;

        --stage 4 output register stage ,drive valid/last/data and hold until accepted
        if s3_valid = '1' and s3_tlast = '1' then
          out_data_q  <= std_logic_vector(s3_acc_q);
          out_last_q  <= '1';
          out_tid_q   <= s3_tid;
          out_valid_q <= '1';
        end if;

        --clear when master accepts
        if (out_valid_q = '1') and (M_AXIS_TREADY = '1') then
          out_valid_q <= '0';
          out_last_q  <= '0';
        end if;
      end if;
    end if;
  end process;

  M_AXIS_TDATA  <= out_data_q;
  M_AXIS_TVALID <= out_valid_q;
  M_AXIS_TLAST  <= out_last_q;

end architecture behavioral;
