-- Copyright 1986-2020 Xilinx, Inc. All Rights Reserved.
-- --------------------------------------------------------------------------------
-- Tool Version: Vivado v.2020.1 (lin64) Build 2902540 Wed May 27 19:54:35 MDT 2020
-- Date        : Mon Oct 20 12:53:00 2025
-- Host        : co2050-13.ece.iastate.edu running 64-bit unknown
-- Command     : write_vhdl -force -mode funcsim
--               /home/buenting/Documents/cpre_5870/lab3/simple_interface/vivado/simple_interface/simple_interface.srcs/sources_1/bd/staged_mac_bd/ip/staged_mac_bd_staged_mac_0_0/staged_mac_bd_staged_mac_0_0_sim_netlist.vhdl
-- Design      : staged_mac_bd_staged_mac_0_0
-- Purpose     : This VHDL netlist is a functional simulation representation of the design and should not be modified or
--               synthesized. This netlist cannot be used for SDF annotated simulation.
-- Device      : xc7z020clg484-1
-- --------------------------------------------------------------------------------
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
library UNISIM;
use UNISIM.VCOMPONENTS.ALL;
entity staged_mac_bd_staged_mac_0_0_staged_mac is
  port (
    out_valid_q_reg_0 : out STD_LOGIC;
    MO_AXIS_TDATA : out STD_LOGIC_VECTOR ( 31 downto 0 );
    MO_AXIS_TID : out STD_LOGIC_VECTOR ( 7 downto 0 );
    SD_AXIS_TREADY : out STD_LOGIC;
    SD_AXIS_TDATA : in STD_LOGIC_VECTOR ( 15 downto 0 );
    SD_AXIS_TLAST : in STD_LOGIC;
    SD_AXIS_TVALID : in STD_LOGIC;
    ARESETN : in STD_LOGIC;
    MO_AXIS_TREADY : in STD_LOGIC;
    ACLK : in STD_LOGIC;
    SD_AXIS_TID : in STD_LOGIC_VECTOR ( 7 downto 0 )
  );
  attribute ORIG_REF_NAME : string;
  attribute ORIG_REF_NAME of staged_mac_bd_staged_mac_0_0_staged_mac : entity is "staged_mac";
end staged_mac_bd_staged_mac_0_0_staged_mac;

architecture STRUCTURE of staged_mac_bd_staged_mac_0_0_staged_mac is
  signal \_carry__0_i_1_n_0\ : STD_LOGIC;
  signal \_carry__0_i_2_n_0\ : STD_LOGIC;
  signal \_carry__0_i_3_n_0\ : STD_LOGIC;
  signal \_carry__0_i_4_n_0\ : STD_LOGIC;
  signal \_carry__0_n_0\ : STD_LOGIC;
  signal \_carry__0_n_1\ : STD_LOGIC;
  signal \_carry__0_n_2\ : STD_LOGIC;
  signal \_carry__0_n_3\ : STD_LOGIC;
  signal \_carry__0_n_4\ : STD_LOGIC;
  signal \_carry__0_n_5\ : STD_LOGIC;
  signal \_carry__0_n_6\ : STD_LOGIC;
  signal \_carry__0_n_7\ : STD_LOGIC;
  signal \_carry__1_i_1_n_0\ : STD_LOGIC;
  signal \_carry__1_i_2_n_0\ : STD_LOGIC;
  signal \_carry__1_i_3_n_0\ : STD_LOGIC;
  signal \_carry__1_i_4_n_0\ : STD_LOGIC;
  signal \_carry__1_n_0\ : STD_LOGIC;
  signal \_carry__1_n_1\ : STD_LOGIC;
  signal \_carry__1_n_2\ : STD_LOGIC;
  signal \_carry__1_n_3\ : STD_LOGIC;
  signal \_carry__1_n_4\ : STD_LOGIC;
  signal \_carry__1_n_5\ : STD_LOGIC;
  signal \_carry__1_n_6\ : STD_LOGIC;
  signal \_carry__1_n_7\ : STD_LOGIC;
  signal \_carry__2_i_1_n_0\ : STD_LOGIC;
  signal \_carry__2_i_2_n_0\ : STD_LOGIC;
  signal \_carry__2_i_3_n_0\ : STD_LOGIC;
  signal \_carry__2_i_4_n_0\ : STD_LOGIC;
  signal \_carry__2_n_0\ : STD_LOGIC;
  signal \_carry__2_n_1\ : STD_LOGIC;
  signal \_carry__2_n_2\ : STD_LOGIC;
  signal \_carry__2_n_3\ : STD_LOGIC;
  signal \_carry__2_n_4\ : STD_LOGIC;
  signal \_carry__2_n_5\ : STD_LOGIC;
  signal \_carry__2_n_6\ : STD_LOGIC;
  signal \_carry__2_n_7\ : STD_LOGIC;
  signal \_carry__3_i_1_n_0\ : STD_LOGIC;
  signal \_carry__3_i_2_n_0\ : STD_LOGIC;
  signal \_carry__3_i_3_n_0\ : STD_LOGIC;
  signal \_carry__3_i_4_n_0\ : STD_LOGIC;
  signal \_carry__3_n_0\ : STD_LOGIC;
  signal \_carry__3_n_1\ : STD_LOGIC;
  signal \_carry__3_n_2\ : STD_LOGIC;
  signal \_carry__3_n_3\ : STD_LOGIC;
  signal \_carry__3_n_4\ : STD_LOGIC;
  signal \_carry__3_n_5\ : STD_LOGIC;
  signal \_carry__3_n_6\ : STD_LOGIC;
  signal \_carry__3_n_7\ : STD_LOGIC;
  signal \_carry__4_i_1_n_0\ : STD_LOGIC;
  signal \_carry__4_i_2_n_0\ : STD_LOGIC;
  signal \_carry__4_i_3_n_0\ : STD_LOGIC;
  signal \_carry__4_i_4_n_0\ : STD_LOGIC;
  signal \_carry__4_n_0\ : STD_LOGIC;
  signal \_carry__4_n_1\ : STD_LOGIC;
  signal \_carry__4_n_2\ : STD_LOGIC;
  signal \_carry__4_n_3\ : STD_LOGIC;
  signal \_carry__4_n_4\ : STD_LOGIC;
  signal \_carry__4_n_5\ : STD_LOGIC;
  signal \_carry__4_n_6\ : STD_LOGIC;
  signal \_carry__4_n_7\ : STD_LOGIC;
  signal \_carry__5_i_1_n_0\ : STD_LOGIC;
  signal \_carry__5_i_2_n_0\ : STD_LOGIC;
  signal \_carry__5_i_3_n_0\ : STD_LOGIC;
  signal \_carry__5_i_4_n_0\ : STD_LOGIC;
  signal \_carry__5_n_0\ : STD_LOGIC;
  signal \_carry__5_n_1\ : STD_LOGIC;
  signal \_carry__5_n_2\ : STD_LOGIC;
  signal \_carry__5_n_3\ : STD_LOGIC;
  signal \_carry__5_n_4\ : STD_LOGIC;
  signal \_carry__5_n_5\ : STD_LOGIC;
  signal \_carry__5_n_6\ : STD_LOGIC;
  signal \_carry__5_n_7\ : STD_LOGIC;
  signal \_carry__6_i_1_n_0\ : STD_LOGIC;
  signal \_carry__6_i_2_n_0\ : STD_LOGIC;
  signal \_carry__6_i_3_n_0\ : STD_LOGIC;
  signal \_carry__6_i_4_n_0\ : STD_LOGIC;
  signal \_carry__6_n_1\ : STD_LOGIC;
  signal \_carry__6_n_2\ : STD_LOGIC;
  signal \_carry__6_n_3\ : STD_LOGIC;
  signal \_carry__6_n_4\ : STD_LOGIC;
  signal \_carry__6_n_5\ : STD_LOGIC;
  signal \_carry__6_n_6\ : STD_LOGIC;
  signal \_carry__6_n_7\ : STD_LOGIC;
  signal \_carry_i_1_n_0\ : STD_LOGIC;
  signal \_carry_i_2_n_0\ : STD_LOGIC;
  signal \_carry_i_3_n_0\ : STD_LOGIC;
  signal \_carry_i_4_n_0\ : STD_LOGIC;
  signal \_carry_n_0\ : STD_LOGIC;
  signal \_carry_n_1\ : STD_LOGIC;
  signal \_carry_n_2\ : STD_LOGIC;
  signal \_carry_n_3\ : STD_LOGIC;
  signal \_carry_n_4\ : STD_LOGIC;
  signal \_carry_n_5\ : STD_LOGIC;
  signal \_carry_n_6\ : STD_LOGIC;
  signal \_carry_n_7\ : STD_LOGIC;
  signal acc_d : STD_LOGIC_VECTOR ( 31 downto 0 );
  signal acc_q : STD_LOGIC_VECTOR ( 31 downto 0 );
  signal out_data_q0 : STD_LOGIC;
  signal out_valid_q_i_1_n_0 : STD_LOGIC;
  signal \^out_valid_q_reg_0\ : STD_LOGIC;
  signal p_0_in : STD_LOGIC;
  signal prod_wide : STD_LOGIC_VECTOR ( 15 downto 0 );
  signal \prod_wide__0_carry__0_i_10_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_11_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_12_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_8_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_i_9_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_1\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_2\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_3\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_4\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_5\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_6\ : STD_LOGIC;
  signal \prod_wide__0_carry__0_n_7\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_n_1\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_n_3\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_n_6\ : STD_LOGIC;
  signal \prod_wide__0_carry__1_n_7\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_i_8_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_n_0\ : STD_LOGIC;
  signal \prod_wide__0_carry_n_1\ : STD_LOGIC;
  signal \prod_wide__0_carry_n_2\ : STD_LOGIC;
  signal \prod_wide__0_carry_n_3\ : STD_LOGIC;
  signal \prod_wide__0_carry_n_4\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_10_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_11_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_12_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_8_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_i_9_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_1\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_2\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_3\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_4\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_5\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_6\ : STD_LOGIC;
  signal \prod_wide__30_carry__0_n_7\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_n_1\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_n_3\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_n_6\ : STD_LOGIC;
  signal \prod_wide__30_carry__1_n_7\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_i_8_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_0\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_1\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_2\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_3\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_4\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_5\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_6\ : STD_LOGIC;
  signal \prod_wide__30_carry_n_7\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_i_8_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_1\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_2\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_3\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_4\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_5\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_6\ : STD_LOGIC;
  signal \prod_wide__59_carry__0_n_7\ : STD_LOGIC;
  signal \prod_wide__59_carry__1_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__1_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry__1_n_3\ : STD_LOGIC;
  signal \prod_wide__59_carry__1_n_6\ : STD_LOGIC;
  signal \prod_wide__59_carry__1_n_7\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_0\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_1\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_2\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_3\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_4\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_5\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_6\ : STD_LOGIC;
  signal \prod_wide__59_carry_n_7\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_i_8_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_n_1\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_n_2\ : STD_LOGIC;
  signal \prod_wide__86_carry__0_n_3\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_n_1\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_n_2\ : STD_LOGIC;
  signal \prod_wide__86_carry__1_n_3\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_1_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_2_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_3_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_4_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_5_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_6_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_i_7_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_n_0\ : STD_LOGIC;
  signal \prod_wide__86_carry_n_1\ : STD_LOGIC;
  signal \prod_wide__86_carry_n_2\ : STD_LOGIC;
  signal \prod_wide__86_carry_n_3\ : STD_LOGIC;
  signal s_fire : STD_LOGIC;
  signal state : STD_LOGIC_VECTOR ( 1 downto 0 );
  signal state_n : STD_LOGIC_VECTOR ( 1 downto 0 );
  signal \NLW__carry__6_CO_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 to 3 );
  signal \NLW_prod_wide__0_carry__1_CO_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 1 );
  signal \NLW_prod_wide__0_carry__1_O_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 2 );
  signal \NLW_prod_wide__30_carry__1_CO_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 1 );
  signal \NLW_prod_wide__30_carry__1_O_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 2 );
  signal \NLW_prod_wide__59_carry__1_CO_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 1 );
  signal \NLW_prod_wide__59_carry__1_O_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 2 );
  signal \NLW_prod_wide__86_carry__2_CO_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 0 );
  signal \NLW_prod_wide__86_carry__2_O_UNCONNECTED\ : STD_LOGIC_VECTOR ( 3 downto 1 );
  attribute SOFT_HLUTNM : string;
  attribute SOFT_HLUTNM of SD_AXIS_TREADY_INST_0 : label is "soft_lutpair0";
  attribute ADDER_THRESHOLD : integer;
  attribute ADDER_THRESHOLD of \_carry\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__0\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__1\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__2\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__3\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__4\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__5\ : label is 35;
  attribute ADDER_THRESHOLD of \_carry__6\ : label is 35;
  attribute SOFT_HLUTNM of \prod_wide__0_carry__0_i_10\ : label is "soft_lutpair3";
  attribute SOFT_HLUTNM of \prod_wide__0_carry__0_i_11\ : label is "soft_lutpair1";
  attribute SOFT_HLUTNM of \prod_wide__0_carry__0_i_12\ : label is "soft_lutpair2";
  attribute SOFT_HLUTNM of \prod_wide__0_carry__0_i_9\ : label is "soft_lutpair4";
  attribute SOFT_HLUTNM of \prod_wide__0_carry_i_8\ : label is "soft_lutpair1";
  attribute SOFT_HLUTNM of \prod_wide__30_carry__0_i_10\ : label is "soft_lutpair3";
  attribute SOFT_HLUTNM of \prod_wide__30_carry__0_i_11\ : label is "soft_lutpair5";
  attribute SOFT_HLUTNM of \prod_wide__30_carry__0_i_12\ : label is "soft_lutpair2";
  attribute SOFT_HLUTNM of \prod_wide__30_carry__0_i_9\ : label is "soft_lutpair4";
  attribute SOFT_HLUTNM of \prod_wide__30_carry_i_8\ : label is "soft_lutpair5";
  attribute ADDER_THRESHOLD of \prod_wide__86_carry\ : label is 35;
  attribute ADDER_THRESHOLD of \prod_wide__86_carry__0\ : label is 35;
  attribute HLUTNM : string;
  attribute HLUTNM of \prod_wide__86_carry__0_i_2\ : label is "lutpair2";
  attribute HLUTNM of \prod_wide__86_carry__0_i_3\ : label is "lutpair1";
  attribute HLUTNM of \prod_wide__86_carry__0_i_4\ : label is "lutpair0";
  attribute HLUTNM of \prod_wide__86_carry__0_i_7\ : label is "lutpair2";
  attribute HLUTNM of \prod_wide__86_carry__0_i_8\ : label is "lutpair1";
  attribute ADDER_THRESHOLD of \prod_wide__86_carry__1\ : label is 35;
  attribute ADDER_THRESHOLD of \prod_wide__86_carry__2\ : label is 35;
  attribute HLUTNM of \prod_wide__86_carry_i_1\ : label is "lutpair3";
  attribute HLUTNM of \prod_wide__86_carry_i_4\ : label is "lutpair0";
  attribute HLUTNM of \prod_wide__86_carry_i_5\ : label is "lutpair3";
  attribute SOFT_HLUTNM of \state[0]_i_1\ : label is "soft_lutpair0";
begin
  out_valid_q_reg_0 <= \^out_valid_q_reg_0\;
SD_AXIS_TREADY_INST_0: unisim.vcomponents.LUT2
    generic map(
      INIT => X"1"
    )
        port map (
      I0 => state(1),
      I1 => \^out_valid_q_reg_0\,
      O => SD_AXIS_TREADY
    );
\_carry\: unisim.vcomponents.CARRY4
     port map (
      CI => '0',
      CO(3) => \_carry_n_0\,
      CO(2) => \_carry_n_1\,
      CO(1) => \_carry_n_2\,
      CO(0) => \_carry_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(3 downto 0),
      O(3) => \_carry_n_4\,
      O(2) => \_carry_n_5\,
      O(1) => \_carry_n_6\,
      O(0) => \_carry_n_7\,
      S(3) => \_carry_i_1_n_0\,
      S(2) => \_carry_i_2_n_0\,
      S(1) => \_carry_i_3_n_0\,
      S(0) => \_carry_i_4_n_0\
    );
\_carry__0\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry_n_0\,
      CO(3) => \_carry__0_n_0\,
      CO(2) => \_carry__0_n_1\,
      CO(1) => \_carry__0_n_2\,
      CO(0) => \_carry__0_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(7 downto 4),
      O(3) => \_carry__0_n_4\,
      O(2) => \_carry__0_n_5\,
      O(1) => \_carry__0_n_6\,
      O(0) => \_carry__0_n_7\,
      S(3) => \_carry__0_i_1_n_0\,
      S(2) => \_carry__0_i_2_n_0\,
      S(1) => \_carry__0_i_3_n_0\,
      S(0) => \_carry__0_i_4_n_0\
    );
\_carry__0_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(7),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(7),
      O => \_carry__0_i_1_n_0\
    );
\_carry__0_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(6),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(6),
      O => \_carry__0_i_2_n_0\
    );
\_carry__0_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(5),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(5),
      O => \_carry__0_i_3_n_0\
    );
\_carry__0_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(4),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(4),
      O => \_carry__0_i_4_n_0\
    );
\_carry__1\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry__0_n_0\,
      CO(3) => \_carry__1_n_0\,
      CO(2) => \_carry__1_n_1\,
      CO(1) => \_carry__1_n_2\,
      CO(0) => \_carry__1_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(11 downto 8),
      O(3) => \_carry__1_n_4\,
      O(2) => \_carry__1_n_5\,
      O(1) => \_carry__1_n_6\,
      O(0) => \_carry__1_n_7\,
      S(3) => \_carry__1_i_1_n_0\,
      S(2) => \_carry__1_i_2_n_0\,
      S(1) => \_carry__1_i_3_n_0\,
      S(0) => \_carry__1_i_4_n_0\
    );
\_carry__1_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(11),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(11),
      O => \_carry__1_i_1_n_0\
    );
\_carry__1_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(10),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(10),
      O => \_carry__1_i_2_n_0\
    );
\_carry__1_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(9),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(9),
      O => \_carry__1_i_3_n_0\
    );
\_carry__1_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(8),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(8),
      O => \_carry__1_i_4_n_0\
    );
\_carry__2\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry__1_n_0\,
      CO(3) => \_carry__2_n_0\,
      CO(2) => \_carry__2_n_1\,
      CO(1) => \_carry__2_n_2\,
      CO(0) => \_carry__2_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(15 downto 12),
      O(3) => \_carry__2_n_4\,
      O(2) => \_carry__2_n_5\,
      O(1) => \_carry__2_n_6\,
      O(0) => \_carry__2_n_7\,
      S(3) => \_carry__2_i_1_n_0\,
      S(2) => \_carry__2_i_2_n_0\,
      S(1) => \_carry__2_i_3_n_0\,
      S(0) => \_carry__2_i_4_n_0\
    );
\_carry__2_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(15),
      O => \_carry__2_i_1_n_0\
    );
\_carry__2_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(14),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(14),
      O => \_carry__2_i_2_n_0\
    );
\_carry__2_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(13),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(13),
      O => \_carry__2_i_3_n_0\
    );
\_carry__2_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(12),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(12),
      O => \_carry__2_i_4_n_0\
    );
\_carry__3\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry__2_n_0\,
      CO(3) => \_carry__3_n_0\,
      CO(2) => \_carry__3_n_1\,
      CO(1) => \_carry__3_n_2\,
      CO(0) => \_carry__3_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(19 downto 16),
      O(3) => \_carry__3_n_4\,
      O(2) => \_carry__3_n_5\,
      O(1) => \_carry__3_n_6\,
      O(0) => \_carry__3_n_7\,
      S(3) => \_carry__3_i_1_n_0\,
      S(2) => \_carry__3_i_2_n_0\,
      S(1) => \_carry__3_i_3_n_0\,
      S(0) => \_carry__3_i_4_n_0\
    );
\_carry__3_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(19),
      O => \_carry__3_i_1_n_0\
    );
\_carry__3_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(18),
      O => \_carry__3_i_2_n_0\
    );
\_carry__3_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(17),
      O => \_carry__3_i_3_n_0\
    );
\_carry__3_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(16),
      O => \_carry__3_i_4_n_0\
    );
\_carry__4\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry__3_n_0\,
      CO(3) => \_carry__4_n_0\,
      CO(2) => \_carry__4_n_1\,
      CO(1) => \_carry__4_n_2\,
      CO(0) => \_carry__4_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(23 downto 20),
      O(3) => \_carry__4_n_4\,
      O(2) => \_carry__4_n_5\,
      O(1) => \_carry__4_n_6\,
      O(0) => \_carry__4_n_7\,
      S(3) => \_carry__4_i_1_n_0\,
      S(2) => \_carry__4_i_2_n_0\,
      S(1) => \_carry__4_i_3_n_0\,
      S(0) => \_carry__4_i_4_n_0\
    );
\_carry__4_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(23),
      O => \_carry__4_i_1_n_0\
    );
\_carry__4_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(22),
      O => \_carry__4_i_2_n_0\
    );
\_carry__4_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(21),
      O => \_carry__4_i_3_n_0\
    );
\_carry__4_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(20),
      O => \_carry__4_i_4_n_0\
    );
\_carry__5\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry__4_n_0\,
      CO(3) => \_carry__5_n_0\,
      CO(2) => \_carry__5_n_1\,
      CO(1) => \_carry__5_n_2\,
      CO(0) => \_carry__5_n_3\,
      CYINIT => '0',
      DI(3 downto 0) => acc_q(27 downto 24),
      O(3) => \_carry__5_n_4\,
      O(2) => \_carry__5_n_5\,
      O(1) => \_carry__5_n_6\,
      O(0) => \_carry__5_n_7\,
      S(3) => \_carry__5_i_1_n_0\,
      S(2) => \_carry__5_i_2_n_0\,
      S(1) => \_carry__5_i_3_n_0\,
      S(0) => \_carry__5_i_4_n_0\
    );
\_carry__5_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(27),
      O => \_carry__5_i_1_n_0\
    );
\_carry__5_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(26),
      O => \_carry__5_i_2_n_0\
    );
\_carry__5_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(25),
      O => \_carry__5_i_3_n_0\
    );
\_carry__5_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(24),
      O => \_carry__5_i_4_n_0\
    );
\_carry__6\: unisim.vcomponents.CARRY4
     port map (
      CI => \_carry__5_n_0\,
      CO(3) => \NLW__carry__6_CO_UNCONNECTED\(3),
      CO(2) => \_carry__6_n_1\,
      CO(1) => \_carry__6_n_2\,
      CO(0) => \_carry__6_n_3\,
      CYINIT => '0',
      DI(3) => '0',
      DI(2 downto 0) => acc_q(30 downto 28),
      O(3) => \_carry__6_n_4\,
      O(2) => \_carry__6_n_5\,
      O(1) => \_carry__6_n_6\,
      O(0) => \_carry__6_n_7\,
      S(3) => \_carry__6_i_1_n_0\,
      S(2) => \_carry__6_i_2_n_0\,
      S(1) => \_carry__6_i_3_n_0\,
      S(0) => \_carry__6_i_4_n_0\
    );
\_carry__6_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(31),
      O => \_carry__6_i_1_n_0\
    );
\_carry__6_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(30),
      O => \_carry__6_i_2_n_0\
    );
\_carry__6_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(29),
      O => \_carry__6_i_3_n_0\
    );
\_carry__6_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(15),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(28),
      O => \_carry__6_i_4_n_0\
    );
\_carry_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(3),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(3),
      O => \_carry_i_1_n_0\
    );
\_carry_i_2\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(2),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(2),
      O => \_carry_i_2_n_0\
    );
\_carry_i_3\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(1),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(1),
      O => \_carry_i_3_n_0\
    );
\_carry_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"FFF70008"
    )
        port map (
      I0 => prod_wide(0),
      I1 => SD_AXIS_TVALID,
      I2 => \^out_valid_q_reg_0\,
      I3 => state(1),
      I4 => acc_q(0),
      O => \_carry_i_4_n_0\
    );
\acc_q_reg[0]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(0),
      Q => acc_q(0),
      R => p_0_in
    );
\acc_q_reg[10]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(10),
      Q => acc_q(10),
      R => p_0_in
    );
\acc_q_reg[11]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(11),
      Q => acc_q(11),
      R => p_0_in
    );
\acc_q_reg[12]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(12),
      Q => acc_q(12),
      R => p_0_in
    );
\acc_q_reg[13]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(13),
      Q => acc_q(13),
      R => p_0_in
    );
\acc_q_reg[14]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(14),
      Q => acc_q(14),
      R => p_0_in
    );
\acc_q_reg[15]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(15),
      Q => acc_q(15),
      R => p_0_in
    );
\acc_q_reg[16]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(16),
      Q => acc_q(16),
      R => p_0_in
    );
\acc_q_reg[17]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(17),
      Q => acc_q(17),
      R => p_0_in
    );
\acc_q_reg[18]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(18),
      Q => acc_q(18),
      R => p_0_in
    );
\acc_q_reg[19]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(19),
      Q => acc_q(19),
      R => p_0_in
    );
\acc_q_reg[1]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(1),
      Q => acc_q(1),
      R => p_0_in
    );
\acc_q_reg[20]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(20),
      Q => acc_q(20),
      R => p_0_in
    );
\acc_q_reg[21]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(21),
      Q => acc_q(21),
      R => p_0_in
    );
\acc_q_reg[22]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(22),
      Q => acc_q(22),
      R => p_0_in
    );
\acc_q_reg[23]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(23),
      Q => acc_q(23),
      R => p_0_in
    );
\acc_q_reg[24]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(24),
      Q => acc_q(24),
      R => p_0_in
    );
\acc_q_reg[25]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(25),
      Q => acc_q(25),
      R => p_0_in
    );
\acc_q_reg[26]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(26),
      Q => acc_q(26),
      R => p_0_in
    );
\acc_q_reg[27]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(27),
      Q => acc_q(27),
      R => p_0_in
    );
\acc_q_reg[28]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(28),
      Q => acc_q(28),
      R => p_0_in
    );
\acc_q_reg[29]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(29),
      Q => acc_q(29),
      R => p_0_in
    );
\acc_q_reg[2]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(2),
      Q => acc_q(2),
      R => p_0_in
    );
\acc_q_reg[30]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(30),
      Q => acc_q(30),
      R => p_0_in
    );
\acc_q_reg[31]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(31),
      Q => acc_q(31),
      R => p_0_in
    );
\acc_q_reg[3]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(3),
      Q => acc_q(3),
      R => p_0_in
    );
\acc_q_reg[4]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(4),
      Q => acc_q(4),
      R => p_0_in
    );
\acc_q_reg[5]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(5),
      Q => acc_q(5),
      R => p_0_in
    );
\acc_q_reg[6]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(6),
      Q => acc_q(6),
      R => p_0_in
    );
\acc_q_reg[7]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(7),
      Q => acc_q(7),
      R => p_0_in
    );
\acc_q_reg[8]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(8),
      Q => acc_q(8),
      R => p_0_in
    );
\acc_q_reg[9]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => acc_d(9),
      Q => acc_q(9),
      R => p_0_in
    );
\out_data_q[0]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry_n_7\,
      I1 => s_fire,
      I2 => prod_wide(0),
      I3 => acc_q(0),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(0)
    );
\out_data_q[10]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__1_n_5\,
      I1 => s_fire,
      I2 => prod_wide(10),
      I3 => acc_q(10),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(10)
    );
\out_data_q[11]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__1_n_4\,
      I1 => s_fire,
      I2 => prod_wide(11),
      I3 => acc_q(11),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(11)
    );
\out_data_q[12]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__2_n_7\,
      I1 => s_fire,
      I2 => prod_wide(12),
      I3 => acc_q(12),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(12)
    );
\out_data_q[13]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__2_n_6\,
      I1 => s_fire,
      I2 => prod_wide(13),
      I3 => acc_q(13),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(13)
    );
\out_data_q[14]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__2_n_5\,
      I1 => s_fire,
      I2 => prod_wide(14),
      I3 => acc_q(14),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(14)
    );
\out_data_q[15]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__2_n_4\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(15),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(15)
    );
\out_data_q[16]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__3_n_7\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(16),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(16)
    );
\out_data_q[17]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__3_n_6\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(17),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(17)
    );
\out_data_q[18]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__3_n_5\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(18),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(18)
    );
\out_data_q[19]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__3_n_4\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(19),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(19)
    );
\out_data_q[1]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry_n_6\,
      I1 => s_fire,
      I2 => prod_wide(1),
      I3 => acc_q(1),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(1)
    );
\out_data_q[20]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__4_n_7\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(20),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(20)
    );
\out_data_q[21]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__4_n_6\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(21),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(21)
    );
\out_data_q[22]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__4_n_5\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(22),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(22)
    );
\out_data_q[23]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__4_n_4\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(23),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(23)
    );
\out_data_q[24]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__5_n_7\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(24),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(24)
    );
\out_data_q[25]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__5_n_6\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(25),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(25)
    );
\out_data_q[26]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__5_n_5\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(26),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(26)
    );
\out_data_q[27]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__5_n_4\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(27),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(27)
    );
\out_data_q[28]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__6_n_7\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(28),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(28)
    );
\out_data_q[29]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__6_n_6\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(29),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(29)
    );
\out_data_q[2]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry_n_5\,
      I1 => s_fire,
      I2 => prod_wide(2),
      I3 => acc_q(2),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(2)
    );
\out_data_q[30]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__6_n_5\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(30),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(30)
    );
\out_data_q[31]_i_1\: unisim.vcomponents.LUT1
    generic map(
      INIT => X"1"
    )
        port map (
      I0 => ARESETN,
      O => p_0_in
    );
\out_data_q[31]_i_2\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"0040"
    )
        port map (
      I0 => state(1),
      I1 => SD_AXIS_TLAST,
      I2 => SD_AXIS_TVALID,
      I3 => \^out_valid_q_reg_0\,
      O => out_data_q0
    );
\out_data_q[31]_i_3\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__6_n_4\,
      I1 => s_fire,
      I2 => prod_wide(15),
      I3 => acc_q(31),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(31)
    );
\out_data_q[31]_i_4\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"02"
    )
        port map (
      I0 => SD_AXIS_TVALID,
      I1 => \^out_valid_q_reg_0\,
      I2 => state(1),
      O => s_fire
    );
\out_data_q[3]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry_n_4\,
      I1 => s_fire,
      I2 => prod_wide(3),
      I3 => acc_q(3),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(3)
    );
\out_data_q[4]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__0_n_7\,
      I1 => s_fire,
      I2 => prod_wide(4),
      I3 => acc_q(4),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(4)
    );
\out_data_q[5]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__0_n_6\,
      I1 => s_fire,
      I2 => prod_wide(5),
      I3 => acc_q(5),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(5)
    );
\out_data_q[6]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__0_n_5\,
      I1 => s_fire,
      I2 => prod_wide(6),
      I3 => acc_q(6),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(6)
    );
\out_data_q[7]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__0_n_4\,
      I1 => s_fire,
      I2 => prod_wide(7),
      I3 => acc_q(7),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(7)
    );
\out_data_q[8]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__1_n_7\,
      I1 => s_fire,
      I2 => prod_wide(8),
      I3 => acc_q(8),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(8)
    );
\out_data_q[9]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"FF00FF00AAAAF3C0"
    )
        port map (
      I0 => \_carry__1_n_6\,
      I1 => s_fire,
      I2 => prod_wide(9),
      I3 => acc_q(9),
      I4 => state(0),
      I5 => state(1),
      O => acc_d(9)
    );
\out_data_q_reg[0]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(0),
      Q => MO_AXIS_TDATA(0),
      R => p_0_in
    );
\out_data_q_reg[10]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(10),
      Q => MO_AXIS_TDATA(10),
      R => p_0_in
    );
\out_data_q_reg[11]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(11),
      Q => MO_AXIS_TDATA(11),
      R => p_0_in
    );
\out_data_q_reg[12]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(12),
      Q => MO_AXIS_TDATA(12),
      R => p_0_in
    );
\out_data_q_reg[13]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(13),
      Q => MO_AXIS_TDATA(13),
      R => p_0_in
    );
\out_data_q_reg[14]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(14),
      Q => MO_AXIS_TDATA(14),
      R => p_0_in
    );
\out_data_q_reg[15]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(15),
      Q => MO_AXIS_TDATA(15),
      R => p_0_in
    );
\out_data_q_reg[16]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(16),
      Q => MO_AXIS_TDATA(16),
      R => p_0_in
    );
\out_data_q_reg[17]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(17),
      Q => MO_AXIS_TDATA(17),
      R => p_0_in
    );
\out_data_q_reg[18]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(18),
      Q => MO_AXIS_TDATA(18),
      R => p_0_in
    );
\out_data_q_reg[19]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(19),
      Q => MO_AXIS_TDATA(19),
      R => p_0_in
    );
\out_data_q_reg[1]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(1),
      Q => MO_AXIS_TDATA(1),
      R => p_0_in
    );
\out_data_q_reg[20]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(20),
      Q => MO_AXIS_TDATA(20),
      R => p_0_in
    );
\out_data_q_reg[21]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(21),
      Q => MO_AXIS_TDATA(21),
      R => p_0_in
    );
\out_data_q_reg[22]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(22),
      Q => MO_AXIS_TDATA(22),
      R => p_0_in
    );
\out_data_q_reg[23]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(23),
      Q => MO_AXIS_TDATA(23),
      R => p_0_in
    );
\out_data_q_reg[24]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(24),
      Q => MO_AXIS_TDATA(24),
      R => p_0_in
    );
\out_data_q_reg[25]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(25),
      Q => MO_AXIS_TDATA(25),
      R => p_0_in
    );
\out_data_q_reg[26]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(26),
      Q => MO_AXIS_TDATA(26),
      R => p_0_in
    );
\out_data_q_reg[27]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(27),
      Q => MO_AXIS_TDATA(27),
      R => p_0_in
    );
\out_data_q_reg[28]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(28),
      Q => MO_AXIS_TDATA(28),
      R => p_0_in
    );
\out_data_q_reg[29]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(29),
      Q => MO_AXIS_TDATA(29),
      R => p_0_in
    );
\out_data_q_reg[2]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(2),
      Q => MO_AXIS_TDATA(2),
      R => p_0_in
    );
\out_data_q_reg[30]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(30),
      Q => MO_AXIS_TDATA(30),
      R => p_0_in
    );
\out_data_q_reg[31]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(31),
      Q => MO_AXIS_TDATA(31),
      R => p_0_in
    );
\out_data_q_reg[3]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(3),
      Q => MO_AXIS_TDATA(3),
      R => p_0_in
    );
\out_data_q_reg[4]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(4),
      Q => MO_AXIS_TDATA(4),
      R => p_0_in
    );
\out_data_q_reg[5]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(5),
      Q => MO_AXIS_TDATA(5),
      R => p_0_in
    );
\out_data_q_reg[6]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(6),
      Q => MO_AXIS_TDATA(6),
      R => p_0_in
    );
\out_data_q_reg[7]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(7),
      Q => MO_AXIS_TDATA(7),
      R => p_0_in
    );
\out_data_q_reg[8]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(8),
      Q => MO_AXIS_TDATA(8),
      R => p_0_in
    );
\out_data_q_reg[9]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => acc_d(9),
      Q => MO_AXIS_TDATA(9),
      R => p_0_in
    );
\out_tid_q_reg[0]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(0),
      Q => MO_AXIS_TID(0),
      R => p_0_in
    );
\out_tid_q_reg[1]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(1),
      Q => MO_AXIS_TID(1),
      R => p_0_in
    );
\out_tid_q_reg[2]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(2),
      Q => MO_AXIS_TID(2),
      R => p_0_in
    );
\out_tid_q_reg[3]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(3),
      Q => MO_AXIS_TID(3),
      R => p_0_in
    );
\out_tid_q_reg[4]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(4),
      Q => MO_AXIS_TID(4),
      R => p_0_in
    );
\out_tid_q_reg[5]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(5),
      Q => MO_AXIS_TID(5),
      R => p_0_in
    );
\out_tid_q_reg[6]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(6),
      Q => MO_AXIS_TID(6),
      R => p_0_in
    );
\out_tid_q_reg[7]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => out_data_q0,
      D => SD_AXIS_TID(7),
      Q => MO_AXIS_TID(7),
      R => p_0_in
    );
out_valid_q_i_1: unisim.vcomponents.LUT6
    generic map(
      INIT => X"00400000FF400000"
    )
        port map (
      I0 => state(1),
      I1 => SD_AXIS_TLAST,
      I2 => SD_AXIS_TVALID,
      I3 => \^out_valid_q_reg_0\,
      I4 => ARESETN,
      I5 => MO_AXIS_TREADY,
      O => out_valid_q_i_1_n_0
    );
out_valid_q_reg: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => out_valid_q_i_1_n_0,
      Q => \^out_valid_q_reg_0\,
      R => '0'
    );
\prod_wide__0_carry\: unisim.vcomponents.CARRY4
     port map (
      CI => '0',
      CO(3) => \prod_wide__0_carry_n_0\,
      CO(2) => \prod_wide__0_carry_n_1\,
      CO(1) => \prod_wide__0_carry_n_2\,
      CO(0) => \prod_wide__0_carry_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__0_carry_i_1_n_0\,
      DI(2) => \prod_wide__0_carry_i_2_n_0\,
      DI(1) => \prod_wide__0_carry_i_3_n_0\,
      DI(0) => '0',
      O(3) => \prod_wide__0_carry_n_4\,
      O(2 downto 0) => prod_wide(2 downto 0),
      S(3) => \prod_wide__0_carry_i_4_n_0\,
      S(2) => \prod_wide__0_carry_i_5_n_0\,
      S(1) => \prod_wide__0_carry_i_6_n_0\,
      S(0) => \prod_wide__0_carry_i_7_n_0\
    );
\prod_wide__0_carry__0\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__0_carry_n_0\,
      CO(3) => \prod_wide__0_carry__0_n_0\,
      CO(2) => \prod_wide__0_carry__0_n_1\,
      CO(1) => \prod_wide__0_carry__0_n_2\,
      CO(0) => \prod_wide__0_carry__0_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__0_carry__0_i_1_n_0\,
      DI(2) => \prod_wide__0_carry__0_i_2_n_0\,
      DI(1) => \prod_wide__0_carry__0_i_3_n_0\,
      DI(0) => \prod_wide__0_carry__0_i_4_n_0\,
      O(3) => \prod_wide__0_carry__0_n_4\,
      O(2) => \prod_wide__0_carry__0_n_5\,
      O(1) => \prod_wide__0_carry__0_n_6\,
      O(0) => \prod_wide__0_carry__0_n_7\,
      S(3) => \prod_wide__0_carry__0_i_5_n_0\,
      S(2) => \prod_wide__0_carry__0_i_6_n_0\,
      S(1) => \prod_wide__0_carry__0_i_7_n_0\,
      S(0) => \prod_wide__0_carry__0_i_8_n_0\
    );
\prod_wide__0_carry__0_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(10),
      I1 => SD_AXIS_TDATA(4),
      I2 => SD_AXIS_TDATA(9),
      I3 => SD_AXIS_TDATA(5),
      I4 => SD_AXIS_TDATA(8),
      I5 => SD_AXIS_TDATA(6),
      O => \prod_wide__0_carry__0_i_1_n_0\
    );
\prod_wide__0_carry__0_i_10\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(4),
      I1 => SD_AXIS_TDATA(10),
      O => \prod_wide__0_carry__0_i_10_n_0\
    );
\prod_wide__0_carry__0_i_11\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(3),
      I1 => SD_AXIS_TDATA(10),
      O => \prod_wide__0_carry__0_i_11_n_0\
    );
\prod_wide__0_carry__0_i_12\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(2),
      I1 => SD_AXIS_TDATA(10),
      O => \prod_wide__0_carry__0_i_12_n_0\
    );
\prod_wide__0_carry__0_i_2\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(10),
      I1 => SD_AXIS_TDATA(3),
      I2 => SD_AXIS_TDATA(9),
      I3 => SD_AXIS_TDATA(4),
      I4 => SD_AXIS_TDATA(8),
      I5 => SD_AXIS_TDATA(5),
      O => \prod_wide__0_carry__0_i_2_n_0\
    );
\prod_wide__0_carry__0_i_3\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(10),
      I1 => SD_AXIS_TDATA(2),
      I2 => SD_AXIS_TDATA(9),
      I3 => SD_AXIS_TDATA(3),
      I4 => SD_AXIS_TDATA(8),
      I5 => SD_AXIS_TDATA(4),
      O => \prod_wide__0_carry__0_i_3_n_0\
    );
\prod_wide__0_carry__0_i_4\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(10),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(9),
      I3 => SD_AXIS_TDATA(2),
      I4 => SD_AXIS_TDATA(8),
      I5 => SD_AXIS_TDATA(3),
      O => \prod_wide__0_carry__0_i_4_n_0\
    );
\prod_wide__0_carry__0_i_5\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"6A95956A956A956A"
    )
        port map (
      I0 => \prod_wide__0_carry__0_i_1_n_0\,
      I1 => SD_AXIS_TDATA(9),
      I2 => SD_AXIS_TDATA(6),
      I3 => \prod_wide__0_carry__0_i_9_n_0\,
      I4 => SD_AXIS_TDATA(7),
      I5 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry__0_i_5_n_0\
    );
\prod_wide__0_carry__0_i_6\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"956A6A956A956A95"
    )
        port map (
      I0 => \prod_wide__0_carry__0_i_2_n_0\,
      I1 => SD_AXIS_TDATA(9),
      I2 => SD_AXIS_TDATA(5),
      I3 => \prod_wide__0_carry__0_i_10_n_0\,
      I4 => SD_AXIS_TDATA(6),
      I5 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry__0_i_6_n_0\
    );
\prod_wide__0_carry__0_i_7\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"956A6A956A956A95"
    )
        port map (
      I0 => \prod_wide__0_carry__0_i_3_n_0\,
      I1 => SD_AXIS_TDATA(9),
      I2 => SD_AXIS_TDATA(4),
      I3 => \prod_wide__0_carry__0_i_11_n_0\,
      I4 => SD_AXIS_TDATA(5),
      I5 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry__0_i_7_n_0\
    );
\prod_wide__0_carry__0_i_8\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"956A6A956A956A95"
    )
        port map (
      I0 => \prod_wide__0_carry__0_i_4_n_0\,
      I1 => SD_AXIS_TDATA(9),
      I2 => SD_AXIS_TDATA(3),
      I3 => \prod_wide__0_carry__0_i_12_n_0\,
      I4 => SD_AXIS_TDATA(4),
      I5 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry__0_i_8_n_0\
    );
\prod_wide__0_carry__0_i_9\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(5),
      I1 => SD_AXIS_TDATA(10),
      O => \prod_wide__0_carry__0_i_9_n_0\
    );
\prod_wide__0_carry__1\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__0_carry__0_n_0\,
      CO(3) => \NLW_prod_wide__0_carry__1_CO_UNCONNECTED\(3),
      CO(2) => \prod_wide__0_carry__1_n_1\,
      CO(1) => \NLW_prod_wide__0_carry__1_CO_UNCONNECTED\(1),
      CO(0) => \prod_wide__0_carry__1_n_3\,
      CYINIT => '0',
      DI(3 downto 2) => B"00",
      DI(1) => \prod_wide__0_carry__1_i_1_n_0\,
      DI(0) => \prod_wide__0_carry__1_i_2_n_0\,
      O(3 downto 2) => \NLW_prod_wide__0_carry__1_O_UNCONNECTED\(3 downto 2),
      O(1) => \prod_wide__0_carry__1_n_6\,
      O(0) => \prod_wide__0_carry__1_n_7\,
      S(3 downto 2) => B"01",
      S(1) => \prod_wide__0_carry__1_i_3_n_0\,
      S(0) => \prod_wide__0_carry__1_i_4_n_0\
    );
\prod_wide__0_carry__1_i_1\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7000"
    )
        port map (
      I0 => SD_AXIS_TDATA(9),
      I1 => SD_AXIS_TDATA(7),
      I2 => SD_AXIS_TDATA(10),
      I3 => SD_AXIS_TDATA(6),
      O => \prod_wide__0_carry__1_i_1_n_0\
    );
\prod_wide__0_carry__1_i_2\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"8000F888F888F888"
    )
        port map (
      I0 => SD_AXIS_TDATA(10),
      I1 => SD_AXIS_TDATA(5),
      I2 => SD_AXIS_TDATA(9),
      I3 => SD_AXIS_TDATA(6),
      I4 => SD_AXIS_TDATA(8),
      I5 => SD_AXIS_TDATA(7),
      O => \prod_wide__0_carry__1_i_2_n_0\
    );
\prod_wide__0_carry__1_i_3\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"2F5F"
    )
        port map (
      I0 => SD_AXIS_TDATA(6),
      I1 => SD_AXIS_TDATA(9),
      I2 => SD_AXIS_TDATA(10),
      I3 => SD_AXIS_TDATA(7),
      O => \prod_wide__0_carry__1_i_3_n_0\
    );
\prod_wide__0_carry__1_i_4\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"2450F30F4BFFC3FF"
    )
        port map (
      I0 => SD_AXIS_TDATA(8),
      I1 => SD_AXIS_TDATA(5),
      I2 => SD_AXIS_TDATA(6),
      I3 => SD_AXIS_TDATA(10),
      I4 => SD_AXIS_TDATA(7),
      I5 => SD_AXIS_TDATA(9),
      O => \prod_wide__0_carry__1_i_4_n_0\
    );
\prod_wide__0_carry_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"8777788878887888"
    )
        port map (
      I0 => SD_AXIS_TDATA(9),
      I1 => SD_AXIS_TDATA(2),
      I2 => SD_AXIS_TDATA(10),
      I3 => SD_AXIS_TDATA(1),
      I4 => SD_AXIS_TDATA(3),
      I5 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry_i_1_n_0\
    );
\prod_wide__0_carry_i_2\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7888"
    )
        port map (
      I0 => SD_AXIS_TDATA(9),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(10),
      I3 => SD_AXIS_TDATA(0),
      O => \prod_wide__0_carry_i_2_n_0\
    );
\prod_wide__0_carry_i_3\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => SD_AXIS_TDATA(8),
      I1 => SD_AXIS_TDATA(1),
      O => \prod_wide__0_carry_i_3_n_0\
    );
\prod_wide__0_carry_i_4\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"99C369C399339933"
    )
        port map (
      I0 => SD_AXIS_TDATA(2),
      I1 => \prod_wide__0_carry_i_8_n_0\,
      I2 => SD_AXIS_TDATA(1),
      I3 => SD_AXIS_TDATA(9),
      I4 => SD_AXIS_TDATA(0),
      I5 => SD_AXIS_TDATA(10),
      O => \prod_wide__0_carry_i_4_n_0\
    );
\prod_wide__0_carry_i_5\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"8777788878887888"
    )
        port map (
      I0 => SD_AXIS_TDATA(0),
      I1 => SD_AXIS_TDATA(10),
      I2 => SD_AXIS_TDATA(1),
      I3 => SD_AXIS_TDATA(9),
      I4 => SD_AXIS_TDATA(8),
      I5 => SD_AXIS_TDATA(2),
      O => \prod_wide__0_carry_i_5_n_0\
    );
\prod_wide__0_carry_i_6\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7888"
    )
        port map (
      I0 => SD_AXIS_TDATA(8),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(9),
      I3 => SD_AXIS_TDATA(0),
      O => \prod_wide__0_carry_i_6_n_0\
    );
\prod_wide__0_carry_i_7\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => SD_AXIS_TDATA(0),
      I1 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry_i_7_n_0\
    );
\prod_wide__0_carry_i_8\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(3),
      I1 => SD_AXIS_TDATA(8),
      O => \prod_wide__0_carry_i_8_n_0\
    );
\prod_wide__30_carry\: unisim.vcomponents.CARRY4
     port map (
      CI => '0',
      CO(3) => \prod_wide__30_carry_n_0\,
      CO(2) => \prod_wide__30_carry_n_1\,
      CO(1) => \prod_wide__30_carry_n_2\,
      CO(0) => \prod_wide__30_carry_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__30_carry_i_1_n_0\,
      DI(2) => \prod_wide__30_carry_i_2_n_0\,
      DI(1) => \prod_wide__30_carry_i_3_n_0\,
      DI(0) => '0',
      O(3) => \prod_wide__30_carry_n_4\,
      O(2) => \prod_wide__30_carry_n_5\,
      O(1) => \prod_wide__30_carry_n_6\,
      O(0) => \prod_wide__30_carry_n_7\,
      S(3) => \prod_wide__30_carry_i_4_n_0\,
      S(2) => \prod_wide__30_carry_i_5_n_0\,
      S(1) => \prod_wide__30_carry_i_6_n_0\,
      S(0) => \prod_wide__30_carry_i_7_n_0\
    );
\prod_wide__30_carry__0\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__30_carry_n_0\,
      CO(3) => \prod_wide__30_carry__0_n_0\,
      CO(2) => \prod_wide__30_carry__0_n_1\,
      CO(1) => \prod_wide__30_carry__0_n_2\,
      CO(0) => \prod_wide__30_carry__0_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__30_carry__0_i_1_n_0\,
      DI(2) => \prod_wide__30_carry__0_i_2_n_0\,
      DI(1) => \prod_wide__30_carry__0_i_3_n_0\,
      DI(0) => \prod_wide__30_carry__0_i_4_n_0\,
      O(3) => \prod_wide__30_carry__0_n_4\,
      O(2) => \prod_wide__30_carry__0_n_5\,
      O(1) => \prod_wide__30_carry__0_n_6\,
      O(0) => \prod_wide__30_carry__0_n_7\,
      S(3) => \prod_wide__30_carry__0_i_5_n_0\,
      S(2) => \prod_wide__30_carry__0_i_6_n_0\,
      S(1) => \prod_wide__30_carry__0_i_7_n_0\,
      S(0) => \prod_wide__30_carry__0_i_8_n_0\
    );
\prod_wide__30_carry__0_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(13),
      I1 => SD_AXIS_TDATA(4),
      I2 => SD_AXIS_TDATA(12),
      I3 => SD_AXIS_TDATA(5),
      I4 => SD_AXIS_TDATA(11),
      I5 => SD_AXIS_TDATA(6),
      O => \prod_wide__30_carry__0_i_1_n_0\
    );
\prod_wide__30_carry__0_i_10\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(4),
      I1 => SD_AXIS_TDATA(13),
      O => \prod_wide__30_carry__0_i_10_n_0\
    );
\prod_wide__30_carry__0_i_11\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(3),
      I1 => SD_AXIS_TDATA(13),
      O => \prod_wide__30_carry__0_i_11_n_0\
    );
\prod_wide__30_carry__0_i_12\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(2),
      I1 => SD_AXIS_TDATA(13),
      O => \prod_wide__30_carry__0_i_12_n_0\
    );
\prod_wide__30_carry__0_i_2\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(13),
      I1 => SD_AXIS_TDATA(3),
      I2 => SD_AXIS_TDATA(12),
      I3 => SD_AXIS_TDATA(4),
      I4 => SD_AXIS_TDATA(11),
      I5 => SD_AXIS_TDATA(5),
      O => \prod_wide__30_carry__0_i_2_n_0\
    );
\prod_wide__30_carry__0_i_3\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(13),
      I1 => SD_AXIS_TDATA(2),
      I2 => SD_AXIS_TDATA(12),
      I3 => SD_AXIS_TDATA(3),
      I4 => SD_AXIS_TDATA(11),
      I5 => SD_AXIS_TDATA(4),
      O => \prod_wide__30_carry__0_i_3_n_0\
    );
\prod_wide__30_carry__0_i_4\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"F888800080008000"
    )
        port map (
      I0 => SD_AXIS_TDATA(13),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(12),
      I3 => SD_AXIS_TDATA(2),
      I4 => SD_AXIS_TDATA(11),
      I5 => SD_AXIS_TDATA(3),
      O => \prod_wide__30_carry__0_i_4_n_0\
    );
\prod_wide__30_carry__0_i_5\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"6A95956A956A956A"
    )
        port map (
      I0 => \prod_wide__30_carry__0_i_1_n_0\,
      I1 => SD_AXIS_TDATA(12),
      I2 => SD_AXIS_TDATA(6),
      I3 => \prod_wide__30_carry__0_i_9_n_0\,
      I4 => SD_AXIS_TDATA(7),
      I5 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry__0_i_5_n_0\
    );
\prod_wide__30_carry__0_i_6\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"956A6A956A956A95"
    )
        port map (
      I0 => \prod_wide__30_carry__0_i_2_n_0\,
      I1 => SD_AXIS_TDATA(12),
      I2 => SD_AXIS_TDATA(5),
      I3 => \prod_wide__30_carry__0_i_10_n_0\,
      I4 => SD_AXIS_TDATA(6),
      I5 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry__0_i_6_n_0\
    );
\prod_wide__30_carry__0_i_7\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"956A6A956A956A95"
    )
        port map (
      I0 => \prod_wide__30_carry__0_i_3_n_0\,
      I1 => SD_AXIS_TDATA(12),
      I2 => SD_AXIS_TDATA(4),
      I3 => \prod_wide__30_carry__0_i_11_n_0\,
      I4 => SD_AXIS_TDATA(5),
      I5 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry__0_i_7_n_0\
    );
\prod_wide__30_carry__0_i_8\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"956A6A956A956A95"
    )
        port map (
      I0 => \prod_wide__30_carry__0_i_4_n_0\,
      I1 => SD_AXIS_TDATA(12),
      I2 => SD_AXIS_TDATA(3),
      I3 => \prod_wide__30_carry__0_i_12_n_0\,
      I4 => SD_AXIS_TDATA(4),
      I5 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry__0_i_8_n_0\
    );
\prod_wide__30_carry__0_i_9\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(5),
      I1 => SD_AXIS_TDATA(13),
      O => \prod_wide__30_carry__0_i_9_n_0\
    );
\prod_wide__30_carry__1\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__30_carry__0_n_0\,
      CO(3) => \NLW_prod_wide__30_carry__1_CO_UNCONNECTED\(3),
      CO(2) => \prod_wide__30_carry__1_n_1\,
      CO(1) => \NLW_prod_wide__30_carry__1_CO_UNCONNECTED\(1),
      CO(0) => \prod_wide__30_carry__1_n_3\,
      CYINIT => '0',
      DI(3 downto 2) => B"00",
      DI(1) => \prod_wide__30_carry__1_i_1_n_0\,
      DI(0) => \prod_wide__30_carry__1_i_2_n_0\,
      O(3 downto 2) => \NLW_prod_wide__30_carry__1_O_UNCONNECTED\(3 downto 2),
      O(1) => \prod_wide__30_carry__1_n_6\,
      O(0) => \prod_wide__30_carry__1_n_7\,
      S(3 downto 2) => B"01",
      S(1) => \prod_wide__30_carry__1_i_3_n_0\,
      S(0) => \prod_wide__30_carry__1_i_4_n_0\
    );
\prod_wide__30_carry__1_i_1\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7000"
    )
        port map (
      I0 => SD_AXIS_TDATA(12),
      I1 => SD_AXIS_TDATA(7),
      I2 => SD_AXIS_TDATA(13),
      I3 => SD_AXIS_TDATA(6),
      O => \prod_wide__30_carry__1_i_1_n_0\
    );
\prod_wide__30_carry__1_i_2\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"8000F888F888F888"
    )
        port map (
      I0 => SD_AXIS_TDATA(13),
      I1 => SD_AXIS_TDATA(5),
      I2 => SD_AXIS_TDATA(12),
      I3 => SD_AXIS_TDATA(6),
      I4 => SD_AXIS_TDATA(11),
      I5 => SD_AXIS_TDATA(7),
      O => \prod_wide__30_carry__1_i_2_n_0\
    );
\prod_wide__30_carry__1_i_3\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"2F5F"
    )
        port map (
      I0 => SD_AXIS_TDATA(6),
      I1 => SD_AXIS_TDATA(12),
      I2 => SD_AXIS_TDATA(13),
      I3 => SD_AXIS_TDATA(7),
      O => \prod_wide__30_carry__1_i_3_n_0\
    );
\prod_wide__30_carry__1_i_4\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"2450F30F4BFFC3FF"
    )
        port map (
      I0 => SD_AXIS_TDATA(11),
      I1 => SD_AXIS_TDATA(5),
      I2 => SD_AXIS_TDATA(6),
      I3 => SD_AXIS_TDATA(13),
      I4 => SD_AXIS_TDATA(7),
      I5 => SD_AXIS_TDATA(12),
      O => \prod_wide__30_carry__1_i_4_n_0\
    );
\prod_wide__30_carry_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"8777788878887888"
    )
        port map (
      I0 => SD_AXIS_TDATA(12),
      I1 => SD_AXIS_TDATA(2),
      I2 => SD_AXIS_TDATA(13),
      I3 => SD_AXIS_TDATA(1),
      I4 => SD_AXIS_TDATA(3),
      I5 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry_i_1_n_0\
    );
\prod_wide__30_carry_i_2\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7888"
    )
        port map (
      I0 => SD_AXIS_TDATA(12),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(13),
      I3 => SD_AXIS_TDATA(0),
      O => \prod_wide__30_carry_i_2_n_0\
    );
\prod_wide__30_carry_i_3\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => SD_AXIS_TDATA(11),
      I1 => SD_AXIS_TDATA(1),
      O => \prod_wide__30_carry_i_3_n_0\
    );
\prod_wide__30_carry_i_4\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"99C369C399339933"
    )
        port map (
      I0 => SD_AXIS_TDATA(2),
      I1 => \prod_wide__30_carry_i_8_n_0\,
      I2 => SD_AXIS_TDATA(1),
      I3 => SD_AXIS_TDATA(12),
      I4 => SD_AXIS_TDATA(0),
      I5 => SD_AXIS_TDATA(13),
      O => \prod_wide__30_carry_i_4_n_0\
    );
\prod_wide__30_carry_i_5\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"8777788878887888"
    )
        port map (
      I0 => SD_AXIS_TDATA(0),
      I1 => SD_AXIS_TDATA(13),
      I2 => SD_AXIS_TDATA(1),
      I3 => SD_AXIS_TDATA(12),
      I4 => SD_AXIS_TDATA(11),
      I5 => SD_AXIS_TDATA(2),
      O => \prod_wide__30_carry_i_5_n_0\
    );
\prod_wide__30_carry_i_6\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7888"
    )
        port map (
      I0 => SD_AXIS_TDATA(11),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(12),
      I3 => SD_AXIS_TDATA(0),
      O => \prod_wide__30_carry_i_6_n_0\
    );
\prod_wide__30_carry_i_7\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => SD_AXIS_TDATA(0),
      I1 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry_i_7_n_0\
    );
\prod_wide__30_carry_i_8\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(3),
      I1 => SD_AXIS_TDATA(11),
      O => \prod_wide__30_carry_i_8_n_0\
    );
\prod_wide__59_carry\: unisim.vcomponents.CARRY4
     port map (
      CI => '0',
      CO(3) => \prod_wide__59_carry_n_0\,
      CO(2) => \prod_wide__59_carry_n_1\,
      CO(1) => \prod_wide__59_carry_n_2\,
      CO(0) => \prod_wide__59_carry_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__59_carry_i_1_n_0\,
      DI(2) => \prod_wide__59_carry_i_2_n_0\,
      DI(1) => \prod_wide__59_carry_i_3_n_0\,
      DI(0) => '0',
      O(3) => \prod_wide__59_carry_n_4\,
      O(2) => \prod_wide__59_carry_n_5\,
      O(1) => \prod_wide__59_carry_n_6\,
      O(0) => \prod_wide__59_carry_n_7\,
      S(3) => \prod_wide__59_carry_i_4_n_0\,
      S(2) => \prod_wide__59_carry_i_5_n_0\,
      S(1) => \prod_wide__59_carry_i_6_n_0\,
      S(0) => \prod_wide__59_carry_i_7_n_0\
    );
\prod_wide__59_carry__0\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__59_carry_n_0\,
      CO(3) => \prod_wide__59_carry__0_n_0\,
      CO(2) => \prod_wide__59_carry__0_n_1\,
      CO(1) => \prod_wide__59_carry__0_n_2\,
      CO(0) => \prod_wide__59_carry__0_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__59_carry__0_i_1_n_0\,
      DI(2) => \prod_wide__59_carry__0_i_2_n_0\,
      DI(1) => \prod_wide__59_carry__0_i_3_n_0\,
      DI(0) => \prod_wide__59_carry__0_i_4_n_0\,
      O(3) => \prod_wide__59_carry__0_n_4\,
      O(2) => \prod_wide__59_carry__0_n_5\,
      O(1) => \prod_wide__59_carry__0_n_6\,
      O(0) => \prod_wide__59_carry__0_n_7\,
      S(3) => \prod_wide__59_carry__0_i_5_n_0\,
      S(2) => \prod_wide__59_carry__0_i_6_n_0\,
      S(1) => \prod_wide__59_carry__0_i_7_n_0\,
      S(0) => \prod_wide__59_carry__0_i_8_n_0\
    );
\prod_wide__59_carry__0_i_1\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7000"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(5),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(6),
      O => \prod_wide__59_carry__0_i_1_n_0\
    );
\prod_wide__59_carry__0_i_2\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7000"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(4),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(5),
      O => \prod_wide__59_carry__0_i_2_n_0\
    );
\prod_wide__59_carry__0_i_3\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7000"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(3),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(4),
      O => \prod_wide__59_carry__0_i_3_n_0\
    );
\prod_wide__59_carry__0_i_4\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7000"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(2),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(3),
      O => \prod_wide__59_carry__0_i_4_n_0\
    );
\prod_wide__59_carry__0_i_5\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"738CC0C0"
    )
        port map (
      I0 => SD_AXIS_TDATA(5),
      I1 => SD_AXIS_TDATA(6),
      I2 => SD_AXIS_TDATA(15),
      I3 => SD_AXIS_TDATA(7),
      I4 => SD_AXIS_TDATA(14),
      O => \prod_wide__59_carry__0_i_5_n_0\
    );
\prod_wide__59_carry__0_i_6\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"8C733F3F"
    )
        port map (
      I0 => SD_AXIS_TDATA(4),
      I1 => SD_AXIS_TDATA(5),
      I2 => SD_AXIS_TDATA(15),
      I3 => SD_AXIS_TDATA(6),
      I4 => SD_AXIS_TDATA(14),
      O => \prod_wide__59_carry__0_i_6_n_0\
    );
\prod_wide__59_carry__0_i_7\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"8C733F3F"
    )
        port map (
      I0 => SD_AXIS_TDATA(3),
      I1 => SD_AXIS_TDATA(4),
      I2 => SD_AXIS_TDATA(15),
      I3 => SD_AXIS_TDATA(5),
      I4 => SD_AXIS_TDATA(14),
      O => \prod_wide__59_carry__0_i_7_n_0\
    );
\prod_wide__59_carry__0_i_8\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"8C733F3F"
    )
        port map (
      I0 => SD_AXIS_TDATA(2),
      I1 => SD_AXIS_TDATA(3),
      I2 => SD_AXIS_TDATA(15),
      I3 => SD_AXIS_TDATA(4),
      I4 => SD_AXIS_TDATA(14),
      O => \prod_wide__59_carry__0_i_8_n_0\
    );
\prod_wide__59_carry__1\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__59_carry__0_n_0\,
      CO(3 downto 1) => \NLW_prod_wide__59_carry__1_CO_UNCONNECTED\(3 downto 1),
      CO(0) => \prod_wide__59_carry__1_n_3\,
      CYINIT => '0',
      DI(3 downto 1) => B"000",
      DI(0) => \prod_wide__59_carry__1_i_1_n_0\,
      O(3 downto 2) => \NLW_prod_wide__59_carry__1_O_UNCONNECTED\(3 downto 2),
      O(1) => \prod_wide__59_carry__1_n_6\,
      O(0) => \prod_wide__59_carry__1_n_7\,
      S(3 downto 1) => B"001",
      S(0) => \prod_wide__59_carry__1_i_2_n_0\
    );
\prod_wide__59_carry__1_i_1\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"0777"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(6),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(7),
      O => \prod_wide__59_carry__1_i_1_n_0\
    );
\prod_wide__59_carry__1_i_2\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"E53F"
    )
        port map (
      I0 => SD_AXIS_TDATA(14),
      I1 => SD_AXIS_TDATA(6),
      I2 => SD_AXIS_TDATA(15),
      I3 => SD_AXIS_TDATA(7),
      O => \prod_wide__59_carry__1_i_2_n_0\
    );
\prod_wide__59_carry_i_1\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(1),
      I1 => SD_AXIS_TDATA(15),
      O => \prod_wide__59_carry_i_1_n_0\
    );
\prod_wide__59_carry_i_2\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(1),
      O => \prod_wide__59_carry_i_2_n_0\
    );
\prod_wide__59_carry_i_3\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"7"
    )
        port map (
      I0 => SD_AXIS_TDATA(0),
      I1 => SD_AXIS_TDATA(15),
      O => \prod_wide__59_carry_i_3_n_0\
    );
\prod_wide__59_carry_i_4\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"9F606060"
    )
        port map (
      I0 => SD_AXIS_TDATA(1),
      I1 => SD_AXIS_TDATA(2),
      I2 => SD_AXIS_TDATA(15),
      I3 => SD_AXIS_TDATA(3),
      I4 => SD_AXIS_TDATA(14),
      O => \prod_wide__59_carry_i_4_n_0\
    );
\prod_wide__59_carry_i_5\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"7888"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(1),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(2),
      O => \prod_wide__59_carry_i_5_n_0\
    );
\prod_wide__59_carry_i_6\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"8777"
    )
        port map (
      I0 => SD_AXIS_TDATA(15),
      I1 => SD_AXIS_TDATA(0),
      I2 => SD_AXIS_TDATA(14),
      I3 => SD_AXIS_TDATA(1),
      O => \prod_wide__59_carry_i_6_n_0\
    );
\prod_wide__59_carry_i_7\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => SD_AXIS_TDATA(0),
      I1 => SD_AXIS_TDATA(14),
      O => \prod_wide__59_carry_i_7_n_0\
    );
\prod_wide__86_carry\: unisim.vcomponents.CARRY4
     port map (
      CI => '0',
      CO(3) => \prod_wide__86_carry_n_0\,
      CO(2) => \prod_wide__86_carry_n_1\,
      CO(1) => \prod_wide__86_carry_n_2\,
      CO(0) => \prod_wide__86_carry_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__86_carry_i_1_n_0\,
      DI(2) => \prod_wide__86_carry_i_2_n_0\,
      DI(1) => \prod_wide__86_carry_i_3_n_0\,
      DI(0) => '0',
      O(3 downto 0) => prod_wide(6 downto 3),
      S(3) => \prod_wide__86_carry_i_4_n_0\,
      S(2) => \prod_wide__86_carry_i_5_n_0\,
      S(1) => \prod_wide__86_carry_i_6_n_0\,
      S(0) => \prod_wide__86_carry_i_7_n_0\
    );
\prod_wide__86_carry__0\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__86_carry_n_0\,
      CO(3) => \prod_wide__86_carry__0_n_0\,
      CO(2) => \prod_wide__86_carry__0_n_1\,
      CO(1) => \prod_wide__86_carry__0_n_2\,
      CO(0) => \prod_wide__86_carry__0_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__86_carry__0_i_1_n_0\,
      DI(2) => \prod_wide__86_carry__0_i_2_n_0\,
      DI(1) => \prod_wide__86_carry__0_i_3_n_0\,
      DI(0) => \prod_wide__86_carry__0_i_4_n_0\,
      O(3 downto 0) => prod_wide(10 downto 7),
      S(3) => \prod_wide__86_carry__0_i_5_n_0\,
      S(2) => \prod_wide__86_carry__0_i_6_n_0\,
      S(1) => \prod_wide__86_carry__0_i_7_n_0\,
      S(0) => \prod_wide__86_carry__0_i_8_n_0\
    );
\prod_wide__86_carry__0_i_1\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"E8"
    )
        port map (
      I0 => \prod_wide__59_carry_n_4\,
      I1 => \prod_wide__30_carry__0_n_5\,
      I2 => \prod_wide__0_carry__1_n_6\,
      O => \prod_wide__86_carry__0_i_1_n_0\
    );
\prod_wide__86_carry__0_i_2\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"E8"
    )
        port map (
      I0 => \prod_wide__59_carry_n_5\,
      I1 => \prod_wide__30_carry__0_n_6\,
      I2 => \prod_wide__0_carry__1_n_7\,
      O => \prod_wide__86_carry__0_i_2_n_0\
    );
\prod_wide__86_carry__0_i_3\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"E8"
    )
        port map (
      I0 => \prod_wide__59_carry_n_6\,
      I1 => \prod_wide__30_carry__0_n_7\,
      I2 => \prod_wide__0_carry__0_n_4\,
      O => \prod_wide__86_carry__0_i_3_n_0\
    );
\prod_wide__86_carry__0_i_4\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"E8"
    )
        port map (
      I0 => \prod_wide__59_carry_n_7\,
      I1 => \prod_wide__30_carry_n_4\,
      I2 => \prod_wide__0_carry__0_n_5\,
      O => \prod_wide__86_carry__0_i_4_n_0\
    );
\prod_wide__86_carry__0_i_5\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"6996"
    )
        port map (
      I0 => \prod_wide__86_carry__0_i_1_n_0\,
      I1 => \prod_wide__30_carry__0_n_4\,
      I2 => \prod_wide__59_carry__0_n_7\,
      I3 => \prod_wide__0_carry__1_n_1\,
      O => \prod_wide__86_carry__0_i_5_n_0\
    );
\prod_wide__86_carry__0_i_6\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"6996"
    )
        port map (
      I0 => \prod_wide__59_carry_n_4\,
      I1 => \prod_wide__30_carry__0_n_5\,
      I2 => \prod_wide__0_carry__1_n_6\,
      I3 => \prod_wide__86_carry__0_i_2_n_0\,
      O => \prod_wide__86_carry__0_i_6_n_0\
    );
\prod_wide__86_carry__0_i_7\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"6996"
    )
        port map (
      I0 => \prod_wide__59_carry_n_5\,
      I1 => \prod_wide__30_carry__0_n_6\,
      I2 => \prod_wide__0_carry__1_n_7\,
      I3 => \prod_wide__86_carry__0_i_3_n_0\,
      O => \prod_wide__86_carry__0_i_7_n_0\
    );
\prod_wide__86_carry__0_i_8\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"6996"
    )
        port map (
      I0 => \prod_wide__59_carry_n_6\,
      I1 => \prod_wide__30_carry__0_n_7\,
      I2 => \prod_wide__0_carry__0_n_4\,
      I3 => \prod_wide__86_carry__0_i_4_n_0\,
      O => \prod_wide__86_carry__0_i_8_n_0\
    );
\prod_wide__86_carry__1\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__86_carry__0_n_0\,
      CO(3) => \prod_wide__86_carry__1_n_0\,
      CO(2) => \prod_wide__86_carry__1_n_1\,
      CO(1) => \prod_wide__86_carry__1_n_2\,
      CO(0) => \prod_wide__86_carry__1_n_3\,
      CYINIT => '0',
      DI(3) => \prod_wide__59_carry__1_n_7\,
      DI(2) => \prod_wide__86_carry__1_i_1_n_0\,
      DI(1) => \prod_wide__86_carry__1_i_2_n_0\,
      DI(0) => \prod_wide__86_carry__1_i_3_n_0\,
      O(3 downto 0) => prod_wide(14 downto 11),
      S(3) => \prod_wide__86_carry__1_i_4_n_0\,
      S(2) => \prod_wide__86_carry__1_i_5_n_0\,
      S(1) => \prod_wide__86_carry__1_i_6_n_0\,
      S(0) => \prod_wide__86_carry__1_i_7_n_0\
    );
\prod_wide__86_carry__1_i_1\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => \prod_wide__30_carry__1_n_6\,
      I1 => \prod_wide__59_carry__0_n_5\,
      O => \prod_wide__86_carry__1_i_1_n_0\
    );
\prod_wide__86_carry__1_i_2\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => \prod_wide__30_carry__1_n_7\,
      I1 => \prod_wide__59_carry__0_n_6\,
      O => \prod_wide__86_carry__1_i_2_n_0\
    );
\prod_wide__86_carry__1_i_3\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"E8"
    )
        port map (
      I0 => \prod_wide__59_carry__0_n_7\,
      I1 => \prod_wide__30_carry__0_n_4\,
      I2 => \prod_wide__0_carry__1_n_1\,
      O => \prod_wide__86_carry__1_i_3_n_0\
    );
\prod_wide__86_carry__1_i_4\: unisim.vcomponents.LUT3
    generic map(
      INIT => X"78"
    )
        port map (
      I0 => \prod_wide__30_carry__1_n_1\,
      I1 => \prod_wide__59_carry__0_n_4\,
      I2 => \prod_wide__59_carry__1_n_7\,
      O => \prod_wide__86_carry__1_i_4_n_0\
    );
\prod_wide__86_carry__1_i_5\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"8778"
    )
        port map (
      I0 => \prod_wide__30_carry__1_n_6\,
      I1 => \prod_wide__59_carry__0_n_5\,
      I2 => \prod_wide__59_carry__0_n_4\,
      I3 => \prod_wide__30_carry__1_n_1\,
      O => \prod_wide__86_carry__1_i_5_n_0\
    );
\prod_wide__86_carry__1_i_6\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"8778"
    )
        port map (
      I0 => \prod_wide__30_carry__1_n_7\,
      I1 => \prod_wide__59_carry__0_n_6\,
      I2 => \prod_wide__59_carry__0_n_5\,
      I3 => \prod_wide__30_carry__1_n_6\,
      O => \prod_wide__86_carry__1_i_6_n_0\
    );
\prod_wide__86_carry__1_i_7\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"E81717E8"
    )
        port map (
      I0 => \prod_wide__0_carry__1_n_1\,
      I1 => \prod_wide__30_carry__0_n_4\,
      I2 => \prod_wide__59_carry__0_n_7\,
      I3 => \prod_wide__59_carry__0_n_6\,
      I4 => \prod_wide__30_carry__1_n_7\,
      O => \prod_wide__86_carry__1_i_7_n_0\
    );
\prod_wide__86_carry__2\: unisim.vcomponents.CARRY4
     port map (
      CI => \prod_wide__86_carry__1_n_0\,
      CO(3 downto 0) => \NLW_prod_wide__86_carry__2_CO_UNCONNECTED\(3 downto 0),
      CYINIT => '0',
      DI(3 downto 0) => B"0000",
      O(3 downto 1) => \NLW_prod_wide__86_carry__2_O_UNCONNECTED\(3 downto 1),
      O(0) => prod_wide(15),
      S(3 downto 1) => B"000",
      S(0) => \prod_wide__59_carry__1_n_6\
    );
\prod_wide__86_carry_i_1\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => \prod_wide__30_carry_n_5\,
      I1 => \prod_wide__0_carry__0_n_6\,
      O => \prod_wide__86_carry_i_1_n_0\
    );
\prod_wide__86_carry_i_2\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => \prod_wide__0_carry__0_n_7\,
      I1 => \prod_wide__30_carry_n_6\,
      O => \prod_wide__86_carry_i_2_n_0\
    );
\prod_wide__86_carry_i_3\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"8"
    )
        port map (
      I0 => \prod_wide__0_carry_n_4\,
      I1 => \prod_wide__30_carry_n_7\,
      O => \prod_wide__86_carry_i_3_n_0\
    );
\prod_wide__86_carry_i_4\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"6996"
    )
        port map (
      I0 => \prod_wide__59_carry_n_7\,
      I1 => \prod_wide__30_carry_n_4\,
      I2 => \prod_wide__0_carry__0_n_5\,
      I3 => \prod_wide__86_carry_i_1_n_0\,
      O => \prod_wide__86_carry_i_4_n_0\
    );
\prod_wide__86_carry_i_5\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"9666"
    )
        port map (
      I0 => \prod_wide__30_carry_n_5\,
      I1 => \prod_wide__0_carry__0_n_6\,
      I2 => \prod_wide__0_carry__0_n_7\,
      I3 => \prod_wide__30_carry_n_6\,
      O => \prod_wide__86_carry_i_5_n_0\
    );
\prod_wide__86_carry_i_6\: unisim.vcomponents.LUT4
    generic map(
      INIT => X"8778"
    )
        port map (
      I0 => \prod_wide__0_carry_n_4\,
      I1 => \prod_wide__30_carry_n_7\,
      I2 => \prod_wide__30_carry_n_6\,
      I3 => \prod_wide__0_carry__0_n_7\,
      O => \prod_wide__86_carry_i_6_n_0\
    );
\prod_wide__86_carry_i_7\: unisim.vcomponents.LUT2
    generic map(
      INIT => X"6"
    )
        port map (
      I0 => \prod_wide__0_carry_n_4\,
      I1 => \prod_wide__30_carry_n_7\,
      O => \prod_wide__86_carry_i_7_n_0\
    );
\state[0]_i_1\: unisim.vcomponents.LUT5
    generic map(
      INIT => X"22220322"
    )
        port map (
      I0 => state(0),
      I1 => state(1),
      I2 => SD_AXIS_TLAST,
      I3 => SD_AXIS_TVALID,
      I4 => \^out_valid_q_reg_0\,
      O => state_n(0)
    );
\state[1]_i_1\: unisim.vcomponents.LUT6
    generic map(
      INIT => X"101010105F505050"
    )
        port map (
      I0 => state(0),
      I1 => MO_AXIS_TREADY,
      I2 => state(1),
      I3 => SD_AXIS_TLAST,
      I4 => SD_AXIS_TVALID,
      I5 => \^out_valid_q_reg_0\,
      O => state_n(1)
    );
\state_reg[0]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => state_n(0),
      Q => state(0),
      R => p_0_in
    );
\state_reg[1]\: unisim.vcomponents.FDRE
    generic map(
      INIT => '0'
    )
        port map (
      C => ACLK,
      CE => '1',
      D => state_n(1),
      Q => state(1),
      R => p_0_in
    );
end STRUCTURE;
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
library UNISIM;
use UNISIM.VCOMPONENTS.ALL;
entity staged_mac_bd_staged_mac_0_0 is
  port (
    ACLK : in STD_LOGIC;
    ARESETN : in STD_LOGIC;
    SD_AXIS_TREADY : out STD_LOGIC;
    SD_AXIS_TDATA : in STD_LOGIC_VECTOR ( 15 downto 0 );
    SD_AXIS_TLAST : in STD_LOGIC;
    SD_AXIS_TUSER : in STD_LOGIC;
    SD_AXIS_TVALID : in STD_LOGIC;
    SD_AXIS_TID : in STD_LOGIC_VECTOR ( 7 downto 0 );
    MO_AXIS_TVALID : out STD_LOGIC;
    MO_AXIS_TDATA : out STD_LOGIC_VECTOR ( 31 downto 0 );
    MO_AXIS_TLAST : out STD_LOGIC;
    MO_AXIS_TREADY : in STD_LOGIC;
    MO_AXIS_TID : out STD_LOGIC_VECTOR ( 7 downto 0 )
  );
  attribute NotValidForBitStream : boolean;
  attribute NotValidForBitStream of staged_mac_bd_staged_mac_0_0 : entity is true;
  attribute CHECK_LICENSE_TYPE : string;
  attribute CHECK_LICENSE_TYPE of staged_mac_bd_staged_mac_0_0 : entity is "staged_mac_bd_staged_mac_0_0,staged_mac,{}";
  attribute DowngradeIPIdentifiedWarnings : string;
  attribute DowngradeIPIdentifiedWarnings of staged_mac_bd_staged_mac_0_0 : entity is "yes";
  attribute IP_DEFINITION_SOURCE : string;
  attribute IP_DEFINITION_SOURCE of staged_mac_bd_staged_mac_0_0 : entity is "module_ref";
  attribute X_CORE_INFO : string;
  attribute X_CORE_INFO of staged_mac_bd_staged_mac_0_0 : entity is "staged_mac,Vivado 2020.1";
end staged_mac_bd_staged_mac_0_0;

architecture STRUCTURE of staged_mac_bd_staged_mac_0_0 is
  signal \^mo_axis_tvalid\ : STD_LOGIC;
  attribute X_INTERFACE_INFO : string;
  attribute X_INTERFACE_INFO of ACLK : signal is "xilinx.com:signal:clock:1.0 ACLK CLK";
  attribute X_INTERFACE_PARAMETER : string;
  attribute X_INTERFACE_PARAMETER of ACLK : signal is "XIL_INTERFACENAME ACLK, ASSOCIATED_BUSIF MO_AXIS:SD_AXIS, ASSOCIATED_RESET ARESETN, FREQ_HZ 100000000, FREQ_TOLERANCE_HZ 0, PHASE 0.000, CLK_DOMAIN staged_mac_bd_processing_system7_0_0_FCLK_CLK0, INSERT_VIP 0";
  attribute sigis : string;
  attribute sigis of ACLK : signal is "Clk";
  attribute X_INTERFACE_INFO of ARESETN : signal is "xilinx.com:signal:reset:1.0 ARESETN RST";
  attribute X_INTERFACE_PARAMETER of ARESETN : signal is "XIL_INTERFACENAME ARESETN, POLARITY ACTIVE_LOW, INSERT_VIP 0";
  attribute X_INTERFACE_INFO of MO_AXIS_TLAST : signal is "xilinx.com:interface:axis:1.0 MO_AXIS TLAST";
  attribute X_INTERFACE_INFO of MO_AXIS_TREADY : signal is "xilinx.com:interface:axis:1.0 MO_AXIS TREADY";
  attribute X_INTERFACE_INFO of MO_AXIS_TVALID : signal is "xilinx.com:interface:axis:1.0 MO_AXIS TVALID";
  attribute X_INTERFACE_INFO of SD_AXIS_TLAST : signal is "xilinx.com:interface:axis:1.0 SD_AXIS TLAST";
  attribute X_INTERFACE_INFO of SD_AXIS_TREADY : signal is "xilinx.com:interface:axis:1.0 SD_AXIS TREADY";
  attribute X_INTERFACE_INFO of SD_AXIS_TUSER : signal is "xilinx.com:interface:axis:1.0 SD_AXIS TUSER";
  attribute X_INTERFACE_INFO of SD_AXIS_TVALID : signal is "xilinx.com:interface:axis:1.0 SD_AXIS TVALID";
  attribute X_INTERFACE_INFO of MO_AXIS_TDATA : signal is "xilinx.com:interface:axis:1.0 MO_AXIS TDATA";
  attribute X_INTERFACE_INFO of MO_AXIS_TID : signal is "xilinx.com:interface:axis:1.0 MO_AXIS TID";
  attribute X_INTERFACE_PARAMETER of MO_AXIS_TID : signal is "XIL_INTERFACENAME MO_AXIS, TDATA_NUM_BYTES 4, TDEST_WIDTH 0, TID_WIDTH 8, TUSER_WIDTH 0, HAS_TREADY 1, HAS_TSTRB 0, HAS_TKEEP 0, HAS_TLAST 1, FREQ_HZ 100000000, PHASE 0.000, CLK_DOMAIN staged_mac_bd_processing_system7_0_0_FCLK_CLK0, LAYERED_METADATA undef, INSERT_VIP 0";
  attribute X_INTERFACE_INFO of SD_AXIS_TDATA : signal is "xilinx.com:interface:axis:1.0 SD_AXIS TDATA";
  attribute X_INTERFACE_INFO of SD_AXIS_TID : signal is "xilinx.com:interface:axis:1.0 SD_AXIS TID";
  attribute X_INTERFACE_PARAMETER of SD_AXIS_TID : signal is "XIL_INTERFACENAME SD_AXIS, TDATA_NUM_BYTES 2, TDEST_WIDTH 0, TID_WIDTH 8, TUSER_WIDTH 1, HAS_TREADY 1, HAS_TSTRB 0, HAS_TKEEP 0, HAS_TLAST 1, FREQ_HZ 100000000, PHASE 0.000, CLK_DOMAIN staged_mac_bd_processing_system7_0_0_FCLK_CLK0, LAYERED_METADATA undef, INSERT_VIP 0";
begin
  MO_AXIS_TLAST <= \^mo_axis_tvalid\;
  MO_AXIS_TVALID <= \^mo_axis_tvalid\;
inst: entity work.staged_mac_bd_staged_mac_0_0_staged_mac
     port map (
      ACLK => ACLK,
      ARESETN => ARESETN,
      MO_AXIS_TDATA(31 downto 0) => MO_AXIS_TDATA(31 downto 0),
      MO_AXIS_TID(7 downto 0) => MO_AXIS_TID(7 downto 0),
      MO_AXIS_TREADY => MO_AXIS_TREADY,
      SD_AXIS_TDATA(15 downto 0) => SD_AXIS_TDATA(15 downto 0),
      SD_AXIS_TID(7 downto 0) => SD_AXIS_TID(7 downto 0),
      SD_AXIS_TLAST => SD_AXIS_TLAST,
      SD_AXIS_TREADY => SD_AXIS_TREADY,
      SD_AXIS_TVALID => SD_AXIS_TVALID,
      out_valid_q_reg_0 => \^mo_axis_tvalid\
    );
end STRUCTURE;
