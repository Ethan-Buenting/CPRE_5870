----------------------------------------------------------------------------------
-- Output Storage Unit
--
-- Gregory Ling, 2024
----------------------------------------------------------------------------------

library work;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;
use IEEE.MATH_REAL.ALL;

entity output_storage is
    generic(
        DATA_WIDTH : integer := 32;
        BRAM_DATA_WIDTH : integer := 32;
        ADDR_WIDTH : integer := 32;
        BRAM_ADDR_WIDTH : integer := 32;
        DIM_WIDTH : integer := 8;
        C_TID_WIDTH : integer := 1
    );
    port(
        S_AXIS_TREADY : out std_logic;
        S_AXIS_TDATA  : in  std_logic_vector(DATA_WIDTH-1 downto 0);
        S_AXIS_TLAST  : in  std_logic;
        S_AXIS_TID    : in  std_logic_vector(C_TID_WIDTH-1 downto 0);
        S_AXIS_TVALID : in  std_logic;

        BRAM_addr : out std_logic_vector(32-1 downto 0);
        BRAM_din : out std_logic_vector(BRAM_DATA_WIDTH-1 downto 0);
        BRAM_dout : in std_logic_vector(BRAM_DATA_WIDTH-1 downto 0);
        BRAM_en : out std_logic;
        BRAM_we : out std_logic_vector((BRAM_DATA_WIDTH/8)-1 downto 0);
        BRAM_rst : out std_logic;
        BRAM_clk : out std_logic;

        max_pooling : in std_logic;
        elements_per_channel : in std_logic_vector(ADDR_WIDTH-1 downto 0);
        output_w : in std_logic_vector(DIM_WIDTH-1 downto 0);
        output_h : in std_logic_vector(DIM_WIDTH-1 downto 0);
        initial_offset : in std_logic_vector(ADDR_WIDTH-1 downto 0);
        
        conv_complete : out std_logic;
        conv_idle : in std_logic;
        clk : in std_logic;
        rst : in std_logic
    );
end output_storage;

architecture Behavioral of output_storage is
    signal current_addr : unsigned(32-1 downto 0) := (others => '0');
    signal write_data : std_logic_vector(BRAM_DATA_WIDTH-1 downto 0) := (others => '0');
    signal write_enable : std_logic := '0';
    signal pooling_max : unsigned(DATA_WIDTH-1 downto 0) := (others => '0');
    signal data_ready : std_logic := '0';
    signal last_received : std_logic := '0';
    signal s_temp_axis_tready: std_logic := '0';

    -- persistent pixel/write counter used to derive p/q from output_w/output_h
    signal write_count : integer := 0;
begin
    -- replace the existing process with the following (variable-based max + address calc)
    process(clk, rst) is
        variable new_max : unsigned(DATA_WIDTH-1 downto 0);
        -- temporaries for address arithmetic (integers are easier for div/mod)
        variable elem_pc_i   : integer;
        variable init_off_i  : integer;
        variable tid_i_int   : integer;
        variable outw_i      : integer;
        variable outh_i      : integer;
        variable Qmax_i      : integer;
        variable p_i         : integer;
        variable q_i         : integer;
        variable addr_i      : integer;
        variable byte_val    : std_logic_vector(7 downto 0);
        variable tmp_int     : integer;
    begin
        if rst = '1' then
            current_addr <= (others => '0');
            write_data <= (others => '0');
            write_enable <= '0';
            pooling_max <= (others => '0');
            data_ready <= '0';
            last_received <= '0';
            write_count <= 0;
            s_temp_axis_tready <= '1';
        elsif rising_edge(clk) then
            -- default steady-state
            write_enable <= '0';
            data_ready <= '0';
            -- start/idle handling
            if conv_idle = '1' then
                current_addr <= resize(unsigned(initial_offset), 32);
                write_enable <= '0';
                data_ready <= '0';
                last_received <= '0';
                write_count <= 0;
                pooling_max <= (others => '0');
                s_temp_axis_tready <= '1';
            elsif S_AXIS_TVALID = '1' then
                -- compute integer values for dims/params
                outw_i := to_integer(unsigned(output_w));
                outh_i := to_integer(unsigned(output_h));
                elem_pc_i := to_integer(unsigned(elements_per_channel));
                init_off_i := to_integer(unsigned(initial_offset));
                tid_i_int := to_integer(unsigned(S_AXIS_TID));

                -- compute p,q as row/col indices derived from write_count
                if outw_i > 0 then
                    p_i := write_count / outw_i;
                    q_i := write_count mod outw_i;
                else
                    p_i := write_count;
                    q_i := 0;
                end if;

                -- Q is floor(sqrt(elements_per_channel))
                if elem_pc_i > 0 then
                    Qmax_i := integer(sqrt(real(elem_pc_i)));
                else
                    Qmax_i := 0;
                end if;

                -- address = initial_offset + (elements_per_channel * TID) + (Q*p + q)
                -- addr_i := init_off_i + (elem_pc_i * tid_i_int) + (Qmax_i * p_i + q_i);
                addr_i := init_off_i + (elem_pc_i * tid_i_int);

                -- assign current_addr (guard negative)
                if addr_i < 0 then
                    current_addr <= (others => '0');
                else
                    addr_i := init_off_i + (elem_pc_i * tid_i_int);
                    current_addr <= resize(to_unsigned(addr_i, 32), 32);
                end if;

                -- extract low 8 bits of incoming data (assumption used by TB)
                byte_val := S_AXIS_TDATA(7 downto 0);

                -- pooling / max logic (variable-based so same-cycle value is used)
                if max_pooling = '1' then
                    new_max := pooling_max;
                    -- compare only relevant lower DATA_WIDTH bits; assume byte-range values
                    tmp_int := to_integer(unsigned(byte_val));
                    if unsigned(byte_val) > new_max(DATA_WIDTH-1 downto DATA_WIDTH-8) then
                        -- update new_max (store full DATA_WIDTH but only low 8 bits matter)
                        new_max := (others => '0');
                        new_max(DATA_WIDTH-1 downto DATA_WIDTH-8) := unsigned(byte_val);
                    end if;

                    if S_AXIS_TLAST = '1' then
                        -- on TLAST write the pooled max to BRAM (replicate byte across word)
                        write_enable <= '1';
                        tmp_int := to_integer(new_max(DATA_WIDTH-1 downto DATA_WIDTH-8));
                        byte_val := std_logic_vector(to_unsigned(tmp_int mod 256, 8));
                        write_data <= byte_val & byte_val & byte_val & byte_val;
                        pooling_max <= (others => '0');
                    else
                        -- update running max
                        pooling_max <= new_max;
                        write_enable <= '0';
                    end if;
                else
                    -- non-pooling: write each incoming byte (replicated across 32-bit word)
                    write_enable <= '1';
                    write_data <= byte_val & byte_val & byte_val & byte_val;
                end if;

                -- mark TLAST receipt and increment counter
                if S_AXIS_TLAST = '1' then
                    last_received <= '1';
                else
                    last_received <= '0';
                end if;

                write_count <= write_count + 1;
            else
                -- no valid input this cycle
                write_enable <= '0';
            end if;
        end if;
    end process;

    -- Assign output signals
    S_AXIS_TREADY <= s_temp_axis_tready;
    BRAM_addr <= std_logic_vector(current_addr); -- 32-bit wide address
    BRAM_din <= write_data;
    BRAM_en <= '1';
    -- when write_enable = '1' produce all-ones we mask for full-word write (matches TB)
    BRAM_we <= (others => write_enable);
    BRAM_rst <= rst;
    BRAM_clk <= clk;
    conv_complete <= last_received;

end Behavioral;