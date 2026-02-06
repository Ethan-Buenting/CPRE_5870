----------------------------------------------------------------------------------
-- Dequantization Unit
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity dequantization is
    generic(
        C_DATA_WIDTH : integer := 32;
        C_TID_WIDTH : integer := 1;
        C_OUT_WIDTH : integer := 8
    );
    port(
        S_AXIS_TREADY : out std_logic;
        S_AXIS_TDATA  : in  std_logic_vector(C_DATA_WIDTH-1 downto 0);
        S_AXIS_TLAST  : in  std_logic;
        S_AXIS_TID    : in  std_logic_vector(C_TID_WIDTH-1 downto 0);
        S_AXIS_TVALID : in  std_logic;

        relu : in std_logic;
        q_scale : in std_logic_vector(C_DATA_WIDTH-1 downto 0);
        q_zero : in std_logic_vector(C_OUT_WIDTH-1 downto 0);

        M_AXIS_TREADY : in  std_logic;
        M_AXIS_TDATA  : out std_logic_vector(C_OUT_WIDTH-1 downto 0);
        M_AXIS_TLAST  : out std_logic;
        M_AXIS_TID    : out std_logic_vector(C_TID_WIDTH-1 downto 0);
        M_AXIS_TVALID : out std_logic;

        clk : in std_logic;
        rst : in std_logic
    );
end dequantization;

architecture Behavioral of dequantization is

    signal scaled_data : std_logic_vector(C_OUT_WIDTH-1 downto 0);
    signal after_relu : std_logic_vector(C_OUT_WIDTH-1 downto 0);
    -- signal zerod_value = std_logic_vector(C_DATA_WIDTH-1 downto 0);
    -- signal clamped_value = std_logic_vector(C_OUT_WIDTH-1 downto 0);
    signal tlast_signal : std_logic := '0';
    signal tvalid_signal : std_logic := '0';
    signal tid_signal : std_logic_vector(C_TID_WIDTH-1 downto 0) := (others => '0');
begin
    
    process(clk, rst)
        -- use variables so the freshly computed value is available immediately
        variable s_in      : signed(C_DATA_WIDTH-1 downto 0);
        variable scale_v   : signed(C_DATA_WIDTH-1 downto 0);
        variable zero_v    : signed(C_OUT_WIDTH-1 downto 0);
        variable tmp_out   : signed(C_OUT_WIDTH-1 downto 0);
        variable after_v   : signed(C_OUT_WIDTH-1 downto 0);
    begin
        if rst = '1' then
            scaled_data <= (others => '0');
            after_relu <= (others => '0');
            tlast_signal <= '0';
            tvalid_signal <= '0';
            tid_signal <= (others => '0');

        elsif rising_edge(clk) then
            if S_AXIS_TVALID = '1' and M_AXIS_TREADY = '1' then
                s_in := signed(S_AXIS_TDATA);
                scale_v := signed(q_scale);
                zero_v := resize(signed(q_zero), C_OUT_WIDTH);

                if scale_v = 0 then
                    tmp_out := (others => '0');
                else
                    -- integer division; if you need rounding, adjust here (e.g., add half divisor before divide)
                    tmp_out := resize(s_in * scale_v, C_OUT_WIDTH);
                end if;

                tmp_out := tmp_out + zero_v;

                -- apply relu if enabled
                if relu = '1' then
                    if tmp_out < 0 then
                        after_v := (others => '0');
                    else
                        after_v := tmp_out;
                    end if;
                else
                    after_v := tmp_out;
                end if;

                -- update output registers
                scaled_data <= std_logic_vector(tmp_out);
                after_relu <= std_logic_vector(after_v);
                tlast_signal <= S_AXIS_TLAST;
                tvalid_signal <= '1';
                tid_signal <= S_AXIS_TID;
            else
                tvalid_signal <= '0';
            end if;
        end if;
    end process;

    S_AXIS_TREADY <= M_AXIS_TREADY;
    M_AXIS_TDATA  <= after_relu;
    M_AXIS_TLAST  <= tlast_signal;
    M_AXIS_TID    <= tid_signal;
    M_AXIS_TVALID <= tvalid_signal;

end Behavioral;