// Copyright 1986-2020 Xilinx, Inc. All Rights Reserved.
// --------------------------------------------------------------------------------
// Tool Version: Vivado v.2020.1 (lin64) Build 2902540 Wed May 27 19:54:35 MDT 2020
// Date        : Mon Oct 20 12:53:00 2025
// Host        : co2050-13.ece.iastate.edu running 64-bit unknown
// Command     : write_verilog -force -mode funcsim
//               /home/buenting/Documents/cpre_5870/lab3/simple_interface/vivado/simple_interface/simple_interface.srcs/sources_1/bd/staged_mac_bd/ip/staged_mac_bd_staged_mac_0_0/staged_mac_bd_staged_mac_0_0_sim_netlist.v
// Design      : staged_mac_bd_staged_mac_0_0
// Purpose     : This verilog netlist is a functional simulation representation of the design and should not be modified
//               or synthesized. This netlist cannot be used for SDF annotated simulation.
// Device      : xc7z020clg484-1
// --------------------------------------------------------------------------------
`timescale 1 ps / 1 ps

(* CHECK_LICENSE_TYPE = "staged_mac_bd_staged_mac_0_0,staged_mac,{}" *) (* DowngradeIPIdentifiedWarnings = "yes" *) (* IP_DEFINITION_SOURCE = "module_ref" *) 
(* X_CORE_INFO = "staged_mac,Vivado 2020.1" *) 
(* NotValidForBitStream *)
module staged_mac_bd_staged_mac_0_0
   (ACLK,
    ARESETN,
    SD_AXIS_TREADY,
    SD_AXIS_TDATA,
    SD_AXIS_TLAST,
    SD_AXIS_TUSER,
    SD_AXIS_TVALID,
    SD_AXIS_TID,
    MO_AXIS_TVALID,
    MO_AXIS_TDATA,
    MO_AXIS_TLAST,
    MO_AXIS_TREADY,
    MO_AXIS_TID);
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ACLK CLK" *) (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME ACLK, ASSOCIATED_BUSIF MO_AXIS:SD_AXIS, ASSOCIATED_RESET ARESETN, FREQ_HZ 100000000, FREQ_TOLERANCE_HZ 0, PHASE 0.000, CLK_DOMAIN staged_mac_bd_processing_system7_0_0_FCLK_CLK0, INSERT_VIP 0" *) (* sigis = "Clk" *) input ACLK;
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 ARESETN RST" *) (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME ARESETN, POLARITY ACTIVE_LOW, INSERT_VIP 0" *) input ARESETN;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 SD_AXIS TREADY" *) output SD_AXIS_TREADY;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 SD_AXIS TDATA" *) input [15:0]SD_AXIS_TDATA;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 SD_AXIS TLAST" *) input SD_AXIS_TLAST;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 SD_AXIS TUSER" *) input SD_AXIS_TUSER;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 SD_AXIS TVALID" *) input SD_AXIS_TVALID;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 SD_AXIS TID" *) (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME SD_AXIS, TDATA_NUM_BYTES 2, TDEST_WIDTH 0, TID_WIDTH 8, TUSER_WIDTH 1, HAS_TREADY 1, HAS_TSTRB 0, HAS_TKEEP 0, HAS_TLAST 1, FREQ_HZ 100000000, PHASE 0.000, CLK_DOMAIN staged_mac_bd_processing_system7_0_0_FCLK_CLK0, LAYERED_METADATA undef, INSERT_VIP 0" *) input [7:0]SD_AXIS_TID;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 MO_AXIS TVALID" *) output MO_AXIS_TVALID;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 MO_AXIS TDATA" *) output [31:0]MO_AXIS_TDATA;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 MO_AXIS TLAST" *) output MO_AXIS_TLAST;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 MO_AXIS TREADY" *) input MO_AXIS_TREADY;
  (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 MO_AXIS TID" *) (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME MO_AXIS, TDATA_NUM_BYTES 4, TDEST_WIDTH 0, TID_WIDTH 8, TUSER_WIDTH 0, HAS_TREADY 1, HAS_TSTRB 0, HAS_TKEEP 0, HAS_TLAST 1, FREQ_HZ 100000000, PHASE 0.000, CLK_DOMAIN staged_mac_bd_processing_system7_0_0_FCLK_CLK0, LAYERED_METADATA undef, INSERT_VIP 0" *) output [7:0]MO_AXIS_TID;

  wire ACLK;
  wire ARESETN;
  wire [31:0]MO_AXIS_TDATA;
  wire [7:0]MO_AXIS_TID;
  wire MO_AXIS_TREADY;
  wire MO_AXIS_TVALID;
  wire [15:0]SD_AXIS_TDATA;
  wire [7:0]SD_AXIS_TID;
  wire SD_AXIS_TLAST;
  wire SD_AXIS_TREADY;
  wire SD_AXIS_TVALID;

  assign MO_AXIS_TLAST = MO_AXIS_TVALID;
  staged_mac_bd_staged_mac_0_0_staged_mac inst
       (.ACLK(ACLK),
        .ARESETN(ARESETN),
        .MO_AXIS_TDATA(MO_AXIS_TDATA),
        .MO_AXIS_TID(MO_AXIS_TID),
        .MO_AXIS_TREADY(MO_AXIS_TREADY),
        .SD_AXIS_TDATA(SD_AXIS_TDATA),
        .SD_AXIS_TID(SD_AXIS_TID),
        .SD_AXIS_TLAST(SD_AXIS_TLAST),
        .SD_AXIS_TREADY(SD_AXIS_TREADY),
        .SD_AXIS_TVALID(SD_AXIS_TVALID),
        .out_valid_q_reg_0(MO_AXIS_TVALID));
endmodule

(* ORIG_REF_NAME = "staged_mac" *) 
module staged_mac_bd_staged_mac_0_0_staged_mac
   (out_valid_q_reg_0,
    MO_AXIS_TDATA,
    MO_AXIS_TID,
    SD_AXIS_TREADY,
    SD_AXIS_TDATA,
    SD_AXIS_TLAST,
    SD_AXIS_TVALID,
    ARESETN,
    MO_AXIS_TREADY,
    ACLK,
    SD_AXIS_TID);
  output out_valid_q_reg_0;
  output [31:0]MO_AXIS_TDATA;
  output [7:0]MO_AXIS_TID;
  output SD_AXIS_TREADY;
  input [15:0]SD_AXIS_TDATA;
  input SD_AXIS_TLAST;
  input SD_AXIS_TVALID;
  input ARESETN;
  input MO_AXIS_TREADY;
  input ACLK;
  input [7:0]SD_AXIS_TID;

  wire ACLK;
  wire ARESETN;
  wire [31:0]MO_AXIS_TDATA;
  wire [7:0]MO_AXIS_TID;
  wire MO_AXIS_TREADY;
  wire [15:0]SD_AXIS_TDATA;
  wire [7:0]SD_AXIS_TID;
  wire SD_AXIS_TLAST;
  wire SD_AXIS_TREADY;
  wire SD_AXIS_TVALID;
  wire _carry__0_i_1_n_0;
  wire _carry__0_i_2_n_0;
  wire _carry__0_i_3_n_0;
  wire _carry__0_i_4_n_0;
  wire _carry__0_n_0;
  wire _carry__0_n_1;
  wire _carry__0_n_2;
  wire _carry__0_n_3;
  wire _carry__0_n_4;
  wire _carry__0_n_5;
  wire _carry__0_n_6;
  wire _carry__0_n_7;
  wire _carry__1_i_1_n_0;
  wire _carry__1_i_2_n_0;
  wire _carry__1_i_3_n_0;
  wire _carry__1_i_4_n_0;
  wire _carry__1_n_0;
  wire _carry__1_n_1;
  wire _carry__1_n_2;
  wire _carry__1_n_3;
  wire _carry__1_n_4;
  wire _carry__1_n_5;
  wire _carry__1_n_6;
  wire _carry__1_n_7;
  wire _carry__2_i_1_n_0;
  wire _carry__2_i_2_n_0;
  wire _carry__2_i_3_n_0;
  wire _carry__2_i_4_n_0;
  wire _carry__2_n_0;
  wire _carry__2_n_1;
  wire _carry__2_n_2;
  wire _carry__2_n_3;
  wire _carry__2_n_4;
  wire _carry__2_n_5;
  wire _carry__2_n_6;
  wire _carry__2_n_7;
  wire _carry__3_i_1_n_0;
  wire _carry__3_i_2_n_0;
  wire _carry__3_i_3_n_0;
  wire _carry__3_i_4_n_0;
  wire _carry__3_n_0;
  wire _carry__3_n_1;
  wire _carry__3_n_2;
  wire _carry__3_n_3;
  wire _carry__3_n_4;
  wire _carry__3_n_5;
  wire _carry__3_n_6;
  wire _carry__3_n_7;
  wire _carry__4_i_1_n_0;
  wire _carry__4_i_2_n_0;
  wire _carry__4_i_3_n_0;
  wire _carry__4_i_4_n_0;
  wire _carry__4_n_0;
  wire _carry__4_n_1;
  wire _carry__4_n_2;
  wire _carry__4_n_3;
  wire _carry__4_n_4;
  wire _carry__4_n_5;
  wire _carry__4_n_6;
  wire _carry__4_n_7;
  wire _carry__5_i_1_n_0;
  wire _carry__5_i_2_n_0;
  wire _carry__5_i_3_n_0;
  wire _carry__5_i_4_n_0;
  wire _carry__5_n_0;
  wire _carry__5_n_1;
  wire _carry__5_n_2;
  wire _carry__5_n_3;
  wire _carry__5_n_4;
  wire _carry__5_n_5;
  wire _carry__5_n_6;
  wire _carry__5_n_7;
  wire _carry__6_i_1_n_0;
  wire _carry__6_i_2_n_0;
  wire _carry__6_i_3_n_0;
  wire _carry__6_i_4_n_0;
  wire _carry__6_n_1;
  wire _carry__6_n_2;
  wire _carry__6_n_3;
  wire _carry__6_n_4;
  wire _carry__6_n_5;
  wire _carry__6_n_6;
  wire _carry__6_n_7;
  wire _carry_i_1_n_0;
  wire _carry_i_2_n_0;
  wire _carry_i_3_n_0;
  wire _carry_i_4_n_0;
  wire _carry_n_0;
  wire _carry_n_1;
  wire _carry_n_2;
  wire _carry_n_3;
  wire _carry_n_4;
  wire _carry_n_5;
  wire _carry_n_6;
  wire _carry_n_7;
  wire [31:0]acc_d;
  wire [31:0]acc_q;
  wire out_data_q0;
  wire out_valid_q_i_1_n_0;
  wire out_valid_q_reg_0;
  wire p_0_in;
  wire [15:0]prod_wide;
  wire prod_wide__0_carry__0_i_10_n_0;
  wire prod_wide__0_carry__0_i_11_n_0;
  wire prod_wide__0_carry__0_i_12_n_0;
  wire prod_wide__0_carry__0_i_1_n_0;
  wire prod_wide__0_carry__0_i_2_n_0;
  wire prod_wide__0_carry__0_i_3_n_0;
  wire prod_wide__0_carry__0_i_4_n_0;
  wire prod_wide__0_carry__0_i_5_n_0;
  wire prod_wide__0_carry__0_i_6_n_0;
  wire prod_wide__0_carry__0_i_7_n_0;
  wire prod_wide__0_carry__0_i_8_n_0;
  wire prod_wide__0_carry__0_i_9_n_0;
  wire prod_wide__0_carry__0_n_0;
  wire prod_wide__0_carry__0_n_1;
  wire prod_wide__0_carry__0_n_2;
  wire prod_wide__0_carry__0_n_3;
  wire prod_wide__0_carry__0_n_4;
  wire prod_wide__0_carry__0_n_5;
  wire prod_wide__0_carry__0_n_6;
  wire prod_wide__0_carry__0_n_7;
  wire prod_wide__0_carry__1_i_1_n_0;
  wire prod_wide__0_carry__1_i_2_n_0;
  wire prod_wide__0_carry__1_i_3_n_0;
  wire prod_wide__0_carry__1_i_4_n_0;
  wire prod_wide__0_carry__1_n_1;
  wire prod_wide__0_carry__1_n_3;
  wire prod_wide__0_carry__1_n_6;
  wire prod_wide__0_carry__1_n_7;
  wire prod_wide__0_carry_i_1_n_0;
  wire prod_wide__0_carry_i_2_n_0;
  wire prod_wide__0_carry_i_3_n_0;
  wire prod_wide__0_carry_i_4_n_0;
  wire prod_wide__0_carry_i_5_n_0;
  wire prod_wide__0_carry_i_6_n_0;
  wire prod_wide__0_carry_i_7_n_0;
  wire prod_wide__0_carry_i_8_n_0;
  wire prod_wide__0_carry_n_0;
  wire prod_wide__0_carry_n_1;
  wire prod_wide__0_carry_n_2;
  wire prod_wide__0_carry_n_3;
  wire prod_wide__0_carry_n_4;
  wire prod_wide__30_carry__0_i_10_n_0;
  wire prod_wide__30_carry__0_i_11_n_0;
  wire prod_wide__30_carry__0_i_12_n_0;
  wire prod_wide__30_carry__0_i_1_n_0;
  wire prod_wide__30_carry__0_i_2_n_0;
  wire prod_wide__30_carry__0_i_3_n_0;
  wire prod_wide__30_carry__0_i_4_n_0;
  wire prod_wide__30_carry__0_i_5_n_0;
  wire prod_wide__30_carry__0_i_6_n_0;
  wire prod_wide__30_carry__0_i_7_n_0;
  wire prod_wide__30_carry__0_i_8_n_0;
  wire prod_wide__30_carry__0_i_9_n_0;
  wire prod_wide__30_carry__0_n_0;
  wire prod_wide__30_carry__0_n_1;
  wire prod_wide__30_carry__0_n_2;
  wire prod_wide__30_carry__0_n_3;
  wire prod_wide__30_carry__0_n_4;
  wire prod_wide__30_carry__0_n_5;
  wire prod_wide__30_carry__0_n_6;
  wire prod_wide__30_carry__0_n_7;
  wire prod_wide__30_carry__1_i_1_n_0;
  wire prod_wide__30_carry__1_i_2_n_0;
  wire prod_wide__30_carry__1_i_3_n_0;
  wire prod_wide__30_carry__1_i_4_n_0;
  wire prod_wide__30_carry__1_n_1;
  wire prod_wide__30_carry__1_n_3;
  wire prod_wide__30_carry__1_n_6;
  wire prod_wide__30_carry__1_n_7;
  wire prod_wide__30_carry_i_1_n_0;
  wire prod_wide__30_carry_i_2_n_0;
  wire prod_wide__30_carry_i_3_n_0;
  wire prod_wide__30_carry_i_4_n_0;
  wire prod_wide__30_carry_i_5_n_0;
  wire prod_wide__30_carry_i_6_n_0;
  wire prod_wide__30_carry_i_7_n_0;
  wire prod_wide__30_carry_i_8_n_0;
  wire prod_wide__30_carry_n_0;
  wire prod_wide__30_carry_n_1;
  wire prod_wide__30_carry_n_2;
  wire prod_wide__30_carry_n_3;
  wire prod_wide__30_carry_n_4;
  wire prod_wide__30_carry_n_5;
  wire prod_wide__30_carry_n_6;
  wire prod_wide__30_carry_n_7;
  wire prod_wide__59_carry__0_i_1_n_0;
  wire prod_wide__59_carry__0_i_2_n_0;
  wire prod_wide__59_carry__0_i_3_n_0;
  wire prod_wide__59_carry__0_i_4_n_0;
  wire prod_wide__59_carry__0_i_5_n_0;
  wire prod_wide__59_carry__0_i_6_n_0;
  wire prod_wide__59_carry__0_i_7_n_0;
  wire prod_wide__59_carry__0_i_8_n_0;
  wire prod_wide__59_carry__0_n_0;
  wire prod_wide__59_carry__0_n_1;
  wire prod_wide__59_carry__0_n_2;
  wire prod_wide__59_carry__0_n_3;
  wire prod_wide__59_carry__0_n_4;
  wire prod_wide__59_carry__0_n_5;
  wire prod_wide__59_carry__0_n_6;
  wire prod_wide__59_carry__0_n_7;
  wire prod_wide__59_carry__1_i_1_n_0;
  wire prod_wide__59_carry__1_i_2_n_0;
  wire prod_wide__59_carry__1_n_3;
  wire prod_wide__59_carry__1_n_6;
  wire prod_wide__59_carry__1_n_7;
  wire prod_wide__59_carry_i_1_n_0;
  wire prod_wide__59_carry_i_2_n_0;
  wire prod_wide__59_carry_i_3_n_0;
  wire prod_wide__59_carry_i_4_n_0;
  wire prod_wide__59_carry_i_5_n_0;
  wire prod_wide__59_carry_i_6_n_0;
  wire prod_wide__59_carry_i_7_n_0;
  wire prod_wide__59_carry_n_0;
  wire prod_wide__59_carry_n_1;
  wire prod_wide__59_carry_n_2;
  wire prod_wide__59_carry_n_3;
  wire prod_wide__59_carry_n_4;
  wire prod_wide__59_carry_n_5;
  wire prod_wide__59_carry_n_6;
  wire prod_wide__59_carry_n_7;
  wire prod_wide__86_carry__0_i_1_n_0;
  wire prod_wide__86_carry__0_i_2_n_0;
  wire prod_wide__86_carry__0_i_3_n_0;
  wire prod_wide__86_carry__0_i_4_n_0;
  wire prod_wide__86_carry__0_i_5_n_0;
  wire prod_wide__86_carry__0_i_6_n_0;
  wire prod_wide__86_carry__0_i_7_n_0;
  wire prod_wide__86_carry__0_i_8_n_0;
  wire prod_wide__86_carry__0_n_0;
  wire prod_wide__86_carry__0_n_1;
  wire prod_wide__86_carry__0_n_2;
  wire prod_wide__86_carry__0_n_3;
  wire prod_wide__86_carry__1_i_1_n_0;
  wire prod_wide__86_carry__1_i_2_n_0;
  wire prod_wide__86_carry__1_i_3_n_0;
  wire prod_wide__86_carry__1_i_4_n_0;
  wire prod_wide__86_carry__1_i_5_n_0;
  wire prod_wide__86_carry__1_i_6_n_0;
  wire prod_wide__86_carry__1_i_7_n_0;
  wire prod_wide__86_carry__1_n_0;
  wire prod_wide__86_carry__1_n_1;
  wire prod_wide__86_carry__1_n_2;
  wire prod_wide__86_carry__1_n_3;
  wire prod_wide__86_carry_i_1_n_0;
  wire prod_wide__86_carry_i_2_n_0;
  wire prod_wide__86_carry_i_3_n_0;
  wire prod_wide__86_carry_i_4_n_0;
  wire prod_wide__86_carry_i_5_n_0;
  wire prod_wide__86_carry_i_6_n_0;
  wire prod_wide__86_carry_i_7_n_0;
  wire prod_wide__86_carry_n_0;
  wire prod_wide__86_carry_n_1;
  wire prod_wide__86_carry_n_2;
  wire prod_wide__86_carry_n_3;
  wire s_fire;
  wire [1:0]state;
  wire [1:0]state_n;
  wire [3:3]NLW__carry__6_CO_UNCONNECTED;
  wire [3:1]NLW_prod_wide__0_carry__1_CO_UNCONNECTED;
  wire [3:2]NLW_prod_wide__0_carry__1_O_UNCONNECTED;
  wire [3:1]NLW_prod_wide__30_carry__1_CO_UNCONNECTED;
  wire [3:2]NLW_prod_wide__30_carry__1_O_UNCONNECTED;
  wire [3:1]NLW_prod_wide__59_carry__1_CO_UNCONNECTED;
  wire [3:2]NLW_prod_wide__59_carry__1_O_UNCONNECTED;
  wire [3:0]NLW_prod_wide__86_carry__2_CO_UNCONNECTED;
  wire [3:1]NLW_prod_wide__86_carry__2_O_UNCONNECTED;

  (* SOFT_HLUTNM = "soft_lutpair0" *) 
  LUT2 #(
    .INIT(4'h1)) 
    SD_AXIS_TREADY_INST_0
       (.I0(state[1]),
        .I1(out_valid_q_reg_0),
        .O(SD_AXIS_TREADY));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry
       (.CI(1'b0),
        .CO({_carry_n_0,_carry_n_1,_carry_n_2,_carry_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[3:0]),
        .O({_carry_n_4,_carry_n_5,_carry_n_6,_carry_n_7}),
        .S({_carry_i_1_n_0,_carry_i_2_n_0,_carry_i_3_n_0,_carry_i_4_n_0}));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__0
       (.CI(_carry_n_0),
        .CO({_carry__0_n_0,_carry__0_n_1,_carry__0_n_2,_carry__0_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[7:4]),
        .O({_carry__0_n_4,_carry__0_n_5,_carry__0_n_6,_carry__0_n_7}),
        .S({_carry__0_i_1_n_0,_carry__0_i_2_n_0,_carry__0_i_3_n_0,_carry__0_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__0_i_1
       (.I0(prod_wide[7]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[7]),
        .O(_carry__0_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__0_i_2
       (.I0(prod_wide[6]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[6]),
        .O(_carry__0_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__0_i_3
       (.I0(prod_wide[5]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[5]),
        .O(_carry__0_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__0_i_4
       (.I0(prod_wide[4]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[4]),
        .O(_carry__0_i_4_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__1
       (.CI(_carry__0_n_0),
        .CO({_carry__1_n_0,_carry__1_n_1,_carry__1_n_2,_carry__1_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[11:8]),
        .O({_carry__1_n_4,_carry__1_n_5,_carry__1_n_6,_carry__1_n_7}),
        .S({_carry__1_i_1_n_0,_carry__1_i_2_n_0,_carry__1_i_3_n_0,_carry__1_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__1_i_1
       (.I0(prod_wide[11]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[11]),
        .O(_carry__1_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__1_i_2
       (.I0(prod_wide[10]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[10]),
        .O(_carry__1_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__1_i_3
       (.I0(prod_wide[9]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[9]),
        .O(_carry__1_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__1_i_4
       (.I0(prod_wide[8]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[8]),
        .O(_carry__1_i_4_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__2
       (.CI(_carry__1_n_0),
        .CO({_carry__2_n_0,_carry__2_n_1,_carry__2_n_2,_carry__2_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[15:12]),
        .O({_carry__2_n_4,_carry__2_n_5,_carry__2_n_6,_carry__2_n_7}),
        .S({_carry__2_i_1_n_0,_carry__2_i_2_n_0,_carry__2_i_3_n_0,_carry__2_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__2_i_1
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[15]),
        .O(_carry__2_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__2_i_2
       (.I0(prod_wide[14]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[14]),
        .O(_carry__2_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__2_i_3
       (.I0(prod_wide[13]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[13]),
        .O(_carry__2_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__2_i_4
       (.I0(prod_wide[12]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[12]),
        .O(_carry__2_i_4_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__3
       (.CI(_carry__2_n_0),
        .CO({_carry__3_n_0,_carry__3_n_1,_carry__3_n_2,_carry__3_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[19:16]),
        .O({_carry__3_n_4,_carry__3_n_5,_carry__3_n_6,_carry__3_n_7}),
        .S({_carry__3_i_1_n_0,_carry__3_i_2_n_0,_carry__3_i_3_n_0,_carry__3_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__3_i_1
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[19]),
        .O(_carry__3_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__3_i_2
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[18]),
        .O(_carry__3_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__3_i_3
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[17]),
        .O(_carry__3_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__3_i_4
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[16]),
        .O(_carry__3_i_4_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__4
       (.CI(_carry__3_n_0),
        .CO({_carry__4_n_0,_carry__4_n_1,_carry__4_n_2,_carry__4_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[23:20]),
        .O({_carry__4_n_4,_carry__4_n_5,_carry__4_n_6,_carry__4_n_7}),
        .S({_carry__4_i_1_n_0,_carry__4_i_2_n_0,_carry__4_i_3_n_0,_carry__4_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__4_i_1
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[23]),
        .O(_carry__4_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__4_i_2
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[22]),
        .O(_carry__4_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__4_i_3
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[21]),
        .O(_carry__4_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__4_i_4
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[20]),
        .O(_carry__4_i_4_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__5
       (.CI(_carry__4_n_0),
        .CO({_carry__5_n_0,_carry__5_n_1,_carry__5_n_2,_carry__5_n_3}),
        .CYINIT(1'b0),
        .DI(acc_q[27:24]),
        .O({_carry__5_n_4,_carry__5_n_5,_carry__5_n_6,_carry__5_n_7}),
        .S({_carry__5_i_1_n_0,_carry__5_i_2_n_0,_carry__5_i_3_n_0,_carry__5_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__5_i_1
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[27]),
        .O(_carry__5_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__5_i_2
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[26]),
        .O(_carry__5_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__5_i_3
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[25]),
        .O(_carry__5_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__5_i_4
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[24]),
        .O(_carry__5_i_4_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 _carry__6
       (.CI(_carry__5_n_0),
        .CO({NLW__carry__6_CO_UNCONNECTED[3],_carry__6_n_1,_carry__6_n_2,_carry__6_n_3}),
        .CYINIT(1'b0),
        .DI({1'b0,acc_q[30:28]}),
        .O({_carry__6_n_4,_carry__6_n_5,_carry__6_n_6,_carry__6_n_7}),
        .S({_carry__6_i_1_n_0,_carry__6_i_2_n_0,_carry__6_i_3_n_0,_carry__6_i_4_n_0}));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__6_i_1
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[31]),
        .O(_carry__6_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__6_i_2
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[30]),
        .O(_carry__6_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__6_i_3
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[29]),
        .O(_carry__6_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry__6_i_4
       (.I0(prod_wide[15]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[28]),
        .O(_carry__6_i_4_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry_i_1
       (.I0(prod_wide[3]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[3]),
        .O(_carry_i_1_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry_i_2
       (.I0(prod_wide[2]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[2]),
        .O(_carry_i_2_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry_i_3
       (.I0(prod_wide[1]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[1]),
        .O(_carry_i_3_n_0));
  LUT5 #(
    .INIT(32'hFFF70008)) 
    _carry_i_4
       (.I0(prod_wide[0]),
        .I1(SD_AXIS_TVALID),
        .I2(out_valid_q_reg_0),
        .I3(state[1]),
        .I4(acc_q[0]),
        .O(_carry_i_4_n_0));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[0] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[0]),
        .Q(acc_q[0]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[10] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[10]),
        .Q(acc_q[10]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[11] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[11]),
        .Q(acc_q[11]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[12] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[12]),
        .Q(acc_q[12]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[13] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[13]),
        .Q(acc_q[13]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[14] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[14]),
        .Q(acc_q[14]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[15] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[15]),
        .Q(acc_q[15]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[16] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[16]),
        .Q(acc_q[16]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[17] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[17]),
        .Q(acc_q[17]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[18] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[18]),
        .Q(acc_q[18]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[19] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[19]),
        .Q(acc_q[19]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[1] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[1]),
        .Q(acc_q[1]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[20] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[20]),
        .Q(acc_q[20]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[21] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[21]),
        .Q(acc_q[21]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[22] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[22]),
        .Q(acc_q[22]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[23] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[23]),
        .Q(acc_q[23]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[24] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[24]),
        .Q(acc_q[24]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[25] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[25]),
        .Q(acc_q[25]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[26] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[26]),
        .Q(acc_q[26]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[27] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[27]),
        .Q(acc_q[27]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[28] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[28]),
        .Q(acc_q[28]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[29] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[29]),
        .Q(acc_q[29]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[2] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[2]),
        .Q(acc_q[2]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[30] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[30]),
        .Q(acc_q[30]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[31] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[31]),
        .Q(acc_q[31]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[3] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[3]),
        .Q(acc_q[3]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[4] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[4]),
        .Q(acc_q[4]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[5] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[5]),
        .Q(acc_q[5]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[6] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[6]),
        .Q(acc_q[6]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[7] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[7]),
        .Q(acc_q[7]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[8] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[8]),
        .Q(acc_q[8]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \acc_q_reg[9] 
       (.C(ACLK),
        .CE(1'b1),
        .D(acc_d[9]),
        .Q(acc_q[9]),
        .R(p_0_in));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[0]_i_1 
       (.I0(_carry_n_7),
        .I1(s_fire),
        .I2(prod_wide[0]),
        .I3(acc_q[0]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[0]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[10]_i_1 
       (.I0(_carry__1_n_5),
        .I1(s_fire),
        .I2(prod_wide[10]),
        .I3(acc_q[10]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[10]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[11]_i_1 
       (.I0(_carry__1_n_4),
        .I1(s_fire),
        .I2(prod_wide[11]),
        .I3(acc_q[11]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[11]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[12]_i_1 
       (.I0(_carry__2_n_7),
        .I1(s_fire),
        .I2(prod_wide[12]),
        .I3(acc_q[12]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[12]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[13]_i_1 
       (.I0(_carry__2_n_6),
        .I1(s_fire),
        .I2(prod_wide[13]),
        .I3(acc_q[13]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[13]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[14]_i_1 
       (.I0(_carry__2_n_5),
        .I1(s_fire),
        .I2(prod_wide[14]),
        .I3(acc_q[14]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[14]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[15]_i_1 
       (.I0(_carry__2_n_4),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[15]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[15]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[16]_i_1 
       (.I0(_carry__3_n_7),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[16]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[16]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[17]_i_1 
       (.I0(_carry__3_n_6),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[17]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[17]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[18]_i_1 
       (.I0(_carry__3_n_5),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[18]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[18]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[19]_i_1 
       (.I0(_carry__3_n_4),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[19]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[19]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[1]_i_1 
       (.I0(_carry_n_6),
        .I1(s_fire),
        .I2(prod_wide[1]),
        .I3(acc_q[1]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[1]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[20]_i_1 
       (.I0(_carry__4_n_7),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[20]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[20]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[21]_i_1 
       (.I0(_carry__4_n_6),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[21]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[21]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[22]_i_1 
       (.I0(_carry__4_n_5),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[22]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[22]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[23]_i_1 
       (.I0(_carry__4_n_4),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[23]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[23]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[24]_i_1 
       (.I0(_carry__5_n_7),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[24]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[24]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[25]_i_1 
       (.I0(_carry__5_n_6),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[25]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[25]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[26]_i_1 
       (.I0(_carry__5_n_5),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[26]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[26]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[27]_i_1 
       (.I0(_carry__5_n_4),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[27]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[27]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[28]_i_1 
       (.I0(_carry__6_n_7),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[28]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[28]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[29]_i_1 
       (.I0(_carry__6_n_6),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[29]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[29]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[2]_i_1 
       (.I0(_carry_n_5),
        .I1(s_fire),
        .I2(prod_wide[2]),
        .I3(acc_q[2]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[2]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[30]_i_1 
       (.I0(_carry__6_n_5),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[30]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[30]));
  LUT1 #(
    .INIT(2'h1)) 
    \out_data_q[31]_i_1 
       (.I0(ARESETN),
        .O(p_0_in));
  LUT4 #(
    .INIT(16'h0040)) 
    \out_data_q[31]_i_2 
       (.I0(state[1]),
        .I1(SD_AXIS_TLAST),
        .I2(SD_AXIS_TVALID),
        .I3(out_valid_q_reg_0),
        .O(out_data_q0));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[31]_i_3 
       (.I0(_carry__6_n_4),
        .I1(s_fire),
        .I2(prod_wide[15]),
        .I3(acc_q[31]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[31]));
  LUT3 #(
    .INIT(8'h02)) 
    \out_data_q[31]_i_4 
       (.I0(SD_AXIS_TVALID),
        .I1(out_valid_q_reg_0),
        .I2(state[1]),
        .O(s_fire));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[3]_i_1 
       (.I0(_carry_n_4),
        .I1(s_fire),
        .I2(prod_wide[3]),
        .I3(acc_q[3]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[3]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[4]_i_1 
       (.I0(_carry__0_n_7),
        .I1(s_fire),
        .I2(prod_wide[4]),
        .I3(acc_q[4]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[4]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[5]_i_1 
       (.I0(_carry__0_n_6),
        .I1(s_fire),
        .I2(prod_wide[5]),
        .I3(acc_q[5]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[5]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[6]_i_1 
       (.I0(_carry__0_n_5),
        .I1(s_fire),
        .I2(prod_wide[6]),
        .I3(acc_q[6]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[6]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[7]_i_1 
       (.I0(_carry__0_n_4),
        .I1(s_fire),
        .I2(prod_wide[7]),
        .I3(acc_q[7]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[7]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[8]_i_1 
       (.I0(_carry__1_n_7),
        .I1(s_fire),
        .I2(prod_wide[8]),
        .I3(acc_q[8]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[8]));
  LUT6 #(
    .INIT(64'hFF00FF00AAAAF3C0)) 
    \out_data_q[9]_i_1 
       (.I0(_carry__1_n_6),
        .I1(s_fire),
        .I2(prod_wide[9]),
        .I3(acc_q[9]),
        .I4(state[0]),
        .I5(state[1]),
        .O(acc_d[9]));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[0] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[0]),
        .Q(MO_AXIS_TDATA[0]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[10] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[10]),
        .Q(MO_AXIS_TDATA[10]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[11] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[11]),
        .Q(MO_AXIS_TDATA[11]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[12] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[12]),
        .Q(MO_AXIS_TDATA[12]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[13] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[13]),
        .Q(MO_AXIS_TDATA[13]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[14] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[14]),
        .Q(MO_AXIS_TDATA[14]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[15] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[15]),
        .Q(MO_AXIS_TDATA[15]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[16] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[16]),
        .Q(MO_AXIS_TDATA[16]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[17] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[17]),
        .Q(MO_AXIS_TDATA[17]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[18] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[18]),
        .Q(MO_AXIS_TDATA[18]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[19] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[19]),
        .Q(MO_AXIS_TDATA[19]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[1] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[1]),
        .Q(MO_AXIS_TDATA[1]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[20] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[20]),
        .Q(MO_AXIS_TDATA[20]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[21] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[21]),
        .Q(MO_AXIS_TDATA[21]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[22] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[22]),
        .Q(MO_AXIS_TDATA[22]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[23] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[23]),
        .Q(MO_AXIS_TDATA[23]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[24] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[24]),
        .Q(MO_AXIS_TDATA[24]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[25] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[25]),
        .Q(MO_AXIS_TDATA[25]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[26] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[26]),
        .Q(MO_AXIS_TDATA[26]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[27] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[27]),
        .Q(MO_AXIS_TDATA[27]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[28] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[28]),
        .Q(MO_AXIS_TDATA[28]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[29] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[29]),
        .Q(MO_AXIS_TDATA[29]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[2] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[2]),
        .Q(MO_AXIS_TDATA[2]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[30] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[30]),
        .Q(MO_AXIS_TDATA[30]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[31] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[31]),
        .Q(MO_AXIS_TDATA[31]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[3] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[3]),
        .Q(MO_AXIS_TDATA[3]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[4] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[4]),
        .Q(MO_AXIS_TDATA[4]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[5] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[5]),
        .Q(MO_AXIS_TDATA[5]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[6] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[6]),
        .Q(MO_AXIS_TDATA[6]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[7] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[7]),
        .Q(MO_AXIS_TDATA[7]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[8] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[8]),
        .Q(MO_AXIS_TDATA[8]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_data_q_reg[9] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(acc_d[9]),
        .Q(MO_AXIS_TDATA[9]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[0] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[0]),
        .Q(MO_AXIS_TID[0]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[1] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[1]),
        .Q(MO_AXIS_TID[1]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[2] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[2]),
        .Q(MO_AXIS_TID[2]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[3] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[3]),
        .Q(MO_AXIS_TID[3]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[4] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[4]),
        .Q(MO_AXIS_TID[4]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[5] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[5]),
        .Q(MO_AXIS_TID[5]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[6] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[6]),
        .Q(MO_AXIS_TID[6]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \out_tid_q_reg[7] 
       (.C(ACLK),
        .CE(out_data_q0),
        .D(SD_AXIS_TID[7]),
        .Q(MO_AXIS_TID[7]),
        .R(p_0_in));
  LUT6 #(
    .INIT(64'h00400000FF400000)) 
    out_valid_q_i_1
       (.I0(state[1]),
        .I1(SD_AXIS_TLAST),
        .I2(SD_AXIS_TVALID),
        .I3(out_valid_q_reg_0),
        .I4(ARESETN),
        .I5(MO_AXIS_TREADY),
        .O(out_valid_q_i_1_n_0));
  FDRE #(
    .INIT(1'b0)) 
    out_valid_q_reg
       (.C(ACLK),
        .CE(1'b1),
        .D(out_valid_q_i_1_n_0),
        .Q(out_valid_q_reg_0),
        .R(1'b0));
  CARRY4 prod_wide__0_carry
       (.CI(1'b0),
        .CO({prod_wide__0_carry_n_0,prod_wide__0_carry_n_1,prod_wide__0_carry_n_2,prod_wide__0_carry_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__0_carry_i_1_n_0,prod_wide__0_carry_i_2_n_0,prod_wide__0_carry_i_3_n_0,1'b0}),
        .O({prod_wide__0_carry_n_4,prod_wide[2:0]}),
        .S({prod_wide__0_carry_i_4_n_0,prod_wide__0_carry_i_5_n_0,prod_wide__0_carry_i_6_n_0,prod_wide__0_carry_i_7_n_0}));
  CARRY4 prod_wide__0_carry__0
       (.CI(prod_wide__0_carry_n_0),
        .CO({prod_wide__0_carry__0_n_0,prod_wide__0_carry__0_n_1,prod_wide__0_carry__0_n_2,prod_wide__0_carry__0_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__0_carry__0_i_1_n_0,prod_wide__0_carry__0_i_2_n_0,prod_wide__0_carry__0_i_3_n_0,prod_wide__0_carry__0_i_4_n_0}),
        .O({prod_wide__0_carry__0_n_4,prod_wide__0_carry__0_n_5,prod_wide__0_carry__0_n_6,prod_wide__0_carry__0_n_7}),
        .S({prod_wide__0_carry__0_i_5_n_0,prod_wide__0_carry__0_i_6_n_0,prod_wide__0_carry__0_i_7_n_0,prod_wide__0_carry__0_i_8_n_0}));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__0_carry__0_i_1
       (.I0(SD_AXIS_TDATA[10]),
        .I1(SD_AXIS_TDATA[4]),
        .I2(SD_AXIS_TDATA[9]),
        .I3(SD_AXIS_TDATA[5]),
        .I4(SD_AXIS_TDATA[8]),
        .I5(SD_AXIS_TDATA[6]),
        .O(prod_wide__0_carry__0_i_1_n_0));
  (* SOFT_HLUTNM = "soft_lutpair3" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__0_carry__0_i_10
       (.I0(SD_AXIS_TDATA[4]),
        .I1(SD_AXIS_TDATA[10]),
        .O(prod_wide__0_carry__0_i_10_n_0));
  (* SOFT_HLUTNM = "soft_lutpair1" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__0_carry__0_i_11
       (.I0(SD_AXIS_TDATA[3]),
        .I1(SD_AXIS_TDATA[10]),
        .O(prod_wide__0_carry__0_i_11_n_0));
  (* SOFT_HLUTNM = "soft_lutpair2" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__0_carry__0_i_12
       (.I0(SD_AXIS_TDATA[2]),
        .I1(SD_AXIS_TDATA[10]),
        .O(prod_wide__0_carry__0_i_12_n_0));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__0_carry__0_i_2
       (.I0(SD_AXIS_TDATA[10]),
        .I1(SD_AXIS_TDATA[3]),
        .I2(SD_AXIS_TDATA[9]),
        .I3(SD_AXIS_TDATA[4]),
        .I4(SD_AXIS_TDATA[8]),
        .I5(SD_AXIS_TDATA[5]),
        .O(prod_wide__0_carry__0_i_2_n_0));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__0_carry__0_i_3
       (.I0(SD_AXIS_TDATA[10]),
        .I1(SD_AXIS_TDATA[2]),
        .I2(SD_AXIS_TDATA[9]),
        .I3(SD_AXIS_TDATA[3]),
        .I4(SD_AXIS_TDATA[8]),
        .I5(SD_AXIS_TDATA[4]),
        .O(prod_wide__0_carry__0_i_3_n_0));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__0_carry__0_i_4
       (.I0(SD_AXIS_TDATA[10]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[9]),
        .I3(SD_AXIS_TDATA[2]),
        .I4(SD_AXIS_TDATA[8]),
        .I5(SD_AXIS_TDATA[3]),
        .O(prod_wide__0_carry__0_i_4_n_0));
  LUT6 #(
    .INIT(64'h6A95956A956A956A)) 
    prod_wide__0_carry__0_i_5
       (.I0(prod_wide__0_carry__0_i_1_n_0),
        .I1(SD_AXIS_TDATA[9]),
        .I2(SD_AXIS_TDATA[6]),
        .I3(prod_wide__0_carry__0_i_9_n_0),
        .I4(SD_AXIS_TDATA[7]),
        .I5(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry__0_i_5_n_0));
  LUT6 #(
    .INIT(64'h956A6A956A956A95)) 
    prod_wide__0_carry__0_i_6
       (.I0(prod_wide__0_carry__0_i_2_n_0),
        .I1(SD_AXIS_TDATA[9]),
        .I2(SD_AXIS_TDATA[5]),
        .I3(prod_wide__0_carry__0_i_10_n_0),
        .I4(SD_AXIS_TDATA[6]),
        .I5(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry__0_i_6_n_0));
  LUT6 #(
    .INIT(64'h956A6A956A956A95)) 
    prod_wide__0_carry__0_i_7
       (.I0(prod_wide__0_carry__0_i_3_n_0),
        .I1(SD_AXIS_TDATA[9]),
        .I2(SD_AXIS_TDATA[4]),
        .I3(prod_wide__0_carry__0_i_11_n_0),
        .I4(SD_AXIS_TDATA[5]),
        .I5(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry__0_i_7_n_0));
  LUT6 #(
    .INIT(64'h956A6A956A956A95)) 
    prod_wide__0_carry__0_i_8
       (.I0(prod_wide__0_carry__0_i_4_n_0),
        .I1(SD_AXIS_TDATA[9]),
        .I2(SD_AXIS_TDATA[3]),
        .I3(prod_wide__0_carry__0_i_12_n_0),
        .I4(SD_AXIS_TDATA[4]),
        .I5(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry__0_i_8_n_0));
  (* SOFT_HLUTNM = "soft_lutpair4" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__0_carry__0_i_9
       (.I0(SD_AXIS_TDATA[5]),
        .I1(SD_AXIS_TDATA[10]),
        .O(prod_wide__0_carry__0_i_9_n_0));
  CARRY4 prod_wide__0_carry__1
       (.CI(prod_wide__0_carry__0_n_0),
        .CO({NLW_prod_wide__0_carry__1_CO_UNCONNECTED[3],prod_wide__0_carry__1_n_1,NLW_prod_wide__0_carry__1_CO_UNCONNECTED[1],prod_wide__0_carry__1_n_3}),
        .CYINIT(1'b0),
        .DI({1'b0,1'b0,prod_wide__0_carry__1_i_1_n_0,prod_wide__0_carry__1_i_2_n_0}),
        .O({NLW_prod_wide__0_carry__1_O_UNCONNECTED[3:2],prod_wide__0_carry__1_n_6,prod_wide__0_carry__1_n_7}),
        .S({1'b0,1'b1,prod_wide__0_carry__1_i_3_n_0,prod_wide__0_carry__1_i_4_n_0}));
  LUT4 #(
    .INIT(16'h7000)) 
    prod_wide__0_carry__1_i_1
       (.I0(SD_AXIS_TDATA[9]),
        .I1(SD_AXIS_TDATA[7]),
        .I2(SD_AXIS_TDATA[10]),
        .I3(SD_AXIS_TDATA[6]),
        .O(prod_wide__0_carry__1_i_1_n_0));
  LUT6 #(
    .INIT(64'h8000F888F888F888)) 
    prod_wide__0_carry__1_i_2
       (.I0(SD_AXIS_TDATA[10]),
        .I1(SD_AXIS_TDATA[5]),
        .I2(SD_AXIS_TDATA[9]),
        .I3(SD_AXIS_TDATA[6]),
        .I4(SD_AXIS_TDATA[8]),
        .I5(SD_AXIS_TDATA[7]),
        .O(prod_wide__0_carry__1_i_2_n_0));
  LUT4 #(
    .INIT(16'h2F5F)) 
    prod_wide__0_carry__1_i_3
       (.I0(SD_AXIS_TDATA[6]),
        .I1(SD_AXIS_TDATA[9]),
        .I2(SD_AXIS_TDATA[10]),
        .I3(SD_AXIS_TDATA[7]),
        .O(prod_wide__0_carry__1_i_3_n_0));
  LUT6 #(
    .INIT(64'h2450F30F4BFFC3FF)) 
    prod_wide__0_carry__1_i_4
       (.I0(SD_AXIS_TDATA[8]),
        .I1(SD_AXIS_TDATA[5]),
        .I2(SD_AXIS_TDATA[6]),
        .I3(SD_AXIS_TDATA[10]),
        .I4(SD_AXIS_TDATA[7]),
        .I5(SD_AXIS_TDATA[9]),
        .O(prod_wide__0_carry__1_i_4_n_0));
  LUT6 #(
    .INIT(64'h8777788878887888)) 
    prod_wide__0_carry_i_1
       (.I0(SD_AXIS_TDATA[9]),
        .I1(SD_AXIS_TDATA[2]),
        .I2(SD_AXIS_TDATA[10]),
        .I3(SD_AXIS_TDATA[1]),
        .I4(SD_AXIS_TDATA[3]),
        .I5(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry_i_1_n_0));
  LUT4 #(
    .INIT(16'h7888)) 
    prod_wide__0_carry_i_2
       (.I0(SD_AXIS_TDATA[9]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[10]),
        .I3(SD_AXIS_TDATA[0]),
        .O(prod_wide__0_carry_i_2_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__0_carry_i_3
       (.I0(SD_AXIS_TDATA[8]),
        .I1(SD_AXIS_TDATA[1]),
        .O(prod_wide__0_carry_i_3_n_0));
  LUT6 #(
    .INIT(64'h99C369C399339933)) 
    prod_wide__0_carry_i_4
       (.I0(SD_AXIS_TDATA[2]),
        .I1(prod_wide__0_carry_i_8_n_0),
        .I2(SD_AXIS_TDATA[1]),
        .I3(SD_AXIS_TDATA[9]),
        .I4(SD_AXIS_TDATA[0]),
        .I5(SD_AXIS_TDATA[10]),
        .O(prod_wide__0_carry_i_4_n_0));
  LUT6 #(
    .INIT(64'h8777788878887888)) 
    prod_wide__0_carry_i_5
       (.I0(SD_AXIS_TDATA[0]),
        .I1(SD_AXIS_TDATA[10]),
        .I2(SD_AXIS_TDATA[1]),
        .I3(SD_AXIS_TDATA[9]),
        .I4(SD_AXIS_TDATA[8]),
        .I5(SD_AXIS_TDATA[2]),
        .O(prod_wide__0_carry_i_5_n_0));
  LUT4 #(
    .INIT(16'h7888)) 
    prod_wide__0_carry_i_6
       (.I0(SD_AXIS_TDATA[8]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[9]),
        .I3(SD_AXIS_TDATA[0]),
        .O(prod_wide__0_carry_i_6_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__0_carry_i_7
       (.I0(SD_AXIS_TDATA[0]),
        .I1(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry_i_7_n_0));
  (* SOFT_HLUTNM = "soft_lutpair1" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__0_carry_i_8
       (.I0(SD_AXIS_TDATA[3]),
        .I1(SD_AXIS_TDATA[8]),
        .O(prod_wide__0_carry_i_8_n_0));
  CARRY4 prod_wide__30_carry
       (.CI(1'b0),
        .CO({prod_wide__30_carry_n_0,prod_wide__30_carry_n_1,prod_wide__30_carry_n_2,prod_wide__30_carry_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__30_carry_i_1_n_0,prod_wide__30_carry_i_2_n_0,prod_wide__30_carry_i_3_n_0,1'b0}),
        .O({prod_wide__30_carry_n_4,prod_wide__30_carry_n_5,prod_wide__30_carry_n_6,prod_wide__30_carry_n_7}),
        .S({prod_wide__30_carry_i_4_n_0,prod_wide__30_carry_i_5_n_0,prod_wide__30_carry_i_6_n_0,prod_wide__30_carry_i_7_n_0}));
  CARRY4 prod_wide__30_carry__0
       (.CI(prod_wide__30_carry_n_0),
        .CO({prod_wide__30_carry__0_n_0,prod_wide__30_carry__0_n_1,prod_wide__30_carry__0_n_2,prod_wide__30_carry__0_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__30_carry__0_i_1_n_0,prod_wide__30_carry__0_i_2_n_0,prod_wide__30_carry__0_i_3_n_0,prod_wide__30_carry__0_i_4_n_0}),
        .O({prod_wide__30_carry__0_n_4,prod_wide__30_carry__0_n_5,prod_wide__30_carry__0_n_6,prod_wide__30_carry__0_n_7}),
        .S({prod_wide__30_carry__0_i_5_n_0,prod_wide__30_carry__0_i_6_n_0,prod_wide__30_carry__0_i_7_n_0,prod_wide__30_carry__0_i_8_n_0}));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__30_carry__0_i_1
       (.I0(SD_AXIS_TDATA[13]),
        .I1(SD_AXIS_TDATA[4]),
        .I2(SD_AXIS_TDATA[12]),
        .I3(SD_AXIS_TDATA[5]),
        .I4(SD_AXIS_TDATA[11]),
        .I5(SD_AXIS_TDATA[6]),
        .O(prod_wide__30_carry__0_i_1_n_0));
  (* SOFT_HLUTNM = "soft_lutpair3" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__30_carry__0_i_10
       (.I0(SD_AXIS_TDATA[4]),
        .I1(SD_AXIS_TDATA[13]),
        .O(prod_wide__30_carry__0_i_10_n_0));
  (* SOFT_HLUTNM = "soft_lutpair5" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__30_carry__0_i_11
       (.I0(SD_AXIS_TDATA[3]),
        .I1(SD_AXIS_TDATA[13]),
        .O(prod_wide__30_carry__0_i_11_n_0));
  (* SOFT_HLUTNM = "soft_lutpair2" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__30_carry__0_i_12
       (.I0(SD_AXIS_TDATA[2]),
        .I1(SD_AXIS_TDATA[13]),
        .O(prod_wide__30_carry__0_i_12_n_0));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__30_carry__0_i_2
       (.I0(SD_AXIS_TDATA[13]),
        .I1(SD_AXIS_TDATA[3]),
        .I2(SD_AXIS_TDATA[12]),
        .I3(SD_AXIS_TDATA[4]),
        .I4(SD_AXIS_TDATA[11]),
        .I5(SD_AXIS_TDATA[5]),
        .O(prod_wide__30_carry__0_i_2_n_0));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__30_carry__0_i_3
       (.I0(SD_AXIS_TDATA[13]),
        .I1(SD_AXIS_TDATA[2]),
        .I2(SD_AXIS_TDATA[12]),
        .I3(SD_AXIS_TDATA[3]),
        .I4(SD_AXIS_TDATA[11]),
        .I5(SD_AXIS_TDATA[4]),
        .O(prod_wide__30_carry__0_i_3_n_0));
  LUT6 #(
    .INIT(64'hF888800080008000)) 
    prod_wide__30_carry__0_i_4
       (.I0(SD_AXIS_TDATA[13]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[12]),
        .I3(SD_AXIS_TDATA[2]),
        .I4(SD_AXIS_TDATA[11]),
        .I5(SD_AXIS_TDATA[3]),
        .O(prod_wide__30_carry__0_i_4_n_0));
  LUT6 #(
    .INIT(64'h6A95956A956A956A)) 
    prod_wide__30_carry__0_i_5
       (.I0(prod_wide__30_carry__0_i_1_n_0),
        .I1(SD_AXIS_TDATA[12]),
        .I2(SD_AXIS_TDATA[6]),
        .I3(prod_wide__30_carry__0_i_9_n_0),
        .I4(SD_AXIS_TDATA[7]),
        .I5(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry__0_i_5_n_0));
  LUT6 #(
    .INIT(64'h956A6A956A956A95)) 
    prod_wide__30_carry__0_i_6
       (.I0(prod_wide__30_carry__0_i_2_n_0),
        .I1(SD_AXIS_TDATA[12]),
        .I2(SD_AXIS_TDATA[5]),
        .I3(prod_wide__30_carry__0_i_10_n_0),
        .I4(SD_AXIS_TDATA[6]),
        .I5(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry__0_i_6_n_0));
  LUT6 #(
    .INIT(64'h956A6A956A956A95)) 
    prod_wide__30_carry__0_i_7
       (.I0(prod_wide__30_carry__0_i_3_n_0),
        .I1(SD_AXIS_TDATA[12]),
        .I2(SD_AXIS_TDATA[4]),
        .I3(prod_wide__30_carry__0_i_11_n_0),
        .I4(SD_AXIS_TDATA[5]),
        .I5(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry__0_i_7_n_0));
  LUT6 #(
    .INIT(64'h956A6A956A956A95)) 
    prod_wide__30_carry__0_i_8
       (.I0(prod_wide__30_carry__0_i_4_n_0),
        .I1(SD_AXIS_TDATA[12]),
        .I2(SD_AXIS_TDATA[3]),
        .I3(prod_wide__30_carry__0_i_12_n_0),
        .I4(SD_AXIS_TDATA[4]),
        .I5(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry__0_i_8_n_0));
  (* SOFT_HLUTNM = "soft_lutpair4" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__30_carry__0_i_9
       (.I0(SD_AXIS_TDATA[5]),
        .I1(SD_AXIS_TDATA[13]),
        .O(prod_wide__30_carry__0_i_9_n_0));
  CARRY4 prod_wide__30_carry__1
       (.CI(prod_wide__30_carry__0_n_0),
        .CO({NLW_prod_wide__30_carry__1_CO_UNCONNECTED[3],prod_wide__30_carry__1_n_1,NLW_prod_wide__30_carry__1_CO_UNCONNECTED[1],prod_wide__30_carry__1_n_3}),
        .CYINIT(1'b0),
        .DI({1'b0,1'b0,prod_wide__30_carry__1_i_1_n_0,prod_wide__30_carry__1_i_2_n_0}),
        .O({NLW_prod_wide__30_carry__1_O_UNCONNECTED[3:2],prod_wide__30_carry__1_n_6,prod_wide__30_carry__1_n_7}),
        .S({1'b0,1'b1,prod_wide__30_carry__1_i_3_n_0,prod_wide__30_carry__1_i_4_n_0}));
  LUT4 #(
    .INIT(16'h7000)) 
    prod_wide__30_carry__1_i_1
       (.I0(SD_AXIS_TDATA[12]),
        .I1(SD_AXIS_TDATA[7]),
        .I2(SD_AXIS_TDATA[13]),
        .I3(SD_AXIS_TDATA[6]),
        .O(prod_wide__30_carry__1_i_1_n_0));
  LUT6 #(
    .INIT(64'h8000F888F888F888)) 
    prod_wide__30_carry__1_i_2
       (.I0(SD_AXIS_TDATA[13]),
        .I1(SD_AXIS_TDATA[5]),
        .I2(SD_AXIS_TDATA[12]),
        .I3(SD_AXIS_TDATA[6]),
        .I4(SD_AXIS_TDATA[11]),
        .I5(SD_AXIS_TDATA[7]),
        .O(prod_wide__30_carry__1_i_2_n_0));
  LUT4 #(
    .INIT(16'h2F5F)) 
    prod_wide__30_carry__1_i_3
       (.I0(SD_AXIS_TDATA[6]),
        .I1(SD_AXIS_TDATA[12]),
        .I2(SD_AXIS_TDATA[13]),
        .I3(SD_AXIS_TDATA[7]),
        .O(prod_wide__30_carry__1_i_3_n_0));
  LUT6 #(
    .INIT(64'h2450F30F4BFFC3FF)) 
    prod_wide__30_carry__1_i_4
       (.I0(SD_AXIS_TDATA[11]),
        .I1(SD_AXIS_TDATA[5]),
        .I2(SD_AXIS_TDATA[6]),
        .I3(SD_AXIS_TDATA[13]),
        .I4(SD_AXIS_TDATA[7]),
        .I5(SD_AXIS_TDATA[12]),
        .O(prod_wide__30_carry__1_i_4_n_0));
  LUT6 #(
    .INIT(64'h8777788878887888)) 
    prod_wide__30_carry_i_1
       (.I0(SD_AXIS_TDATA[12]),
        .I1(SD_AXIS_TDATA[2]),
        .I2(SD_AXIS_TDATA[13]),
        .I3(SD_AXIS_TDATA[1]),
        .I4(SD_AXIS_TDATA[3]),
        .I5(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry_i_1_n_0));
  LUT4 #(
    .INIT(16'h7888)) 
    prod_wide__30_carry_i_2
       (.I0(SD_AXIS_TDATA[12]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[13]),
        .I3(SD_AXIS_TDATA[0]),
        .O(prod_wide__30_carry_i_2_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__30_carry_i_3
       (.I0(SD_AXIS_TDATA[11]),
        .I1(SD_AXIS_TDATA[1]),
        .O(prod_wide__30_carry_i_3_n_0));
  LUT6 #(
    .INIT(64'h99C369C399339933)) 
    prod_wide__30_carry_i_4
       (.I0(SD_AXIS_TDATA[2]),
        .I1(prod_wide__30_carry_i_8_n_0),
        .I2(SD_AXIS_TDATA[1]),
        .I3(SD_AXIS_TDATA[12]),
        .I4(SD_AXIS_TDATA[0]),
        .I5(SD_AXIS_TDATA[13]),
        .O(prod_wide__30_carry_i_4_n_0));
  LUT6 #(
    .INIT(64'h8777788878887888)) 
    prod_wide__30_carry_i_5
       (.I0(SD_AXIS_TDATA[0]),
        .I1(SD_AXIS_TDATA[13]),
        .I2(SD_AXIS_TDATA[1]),
        .I3(SD_AXIS_TDATA[12]),
        .I4(SD_AXIS_TDATA[11]),
        .I5(SD_AXIS_TDATA[2]),
        .O(prod_wide__30_carry_i_5_n_0));
  LUT4 #(
    .INIT(16'h7888)) 
    prod_wide__30_carry_i_6
       (.I0(SD_AXIS_TDATA[11]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[12]),
        .I3(SD_AXIS_TDATA[0]),
        .O(prod_wide__30_carry_i_6_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__30_carry_i_7
       (.I0(SD_AXIS_TDATA[0]),
        .I1(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry_i_7_n_0));
  (* SOFT_HLUTNM = "soft_lutpair5" *) 
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__30_carry_i_8
       (.I0(SD_AXIS_TDATA[3]),
        .I1(SD_AXIS_TDATA[11]),
        .O(prod_wide__30_carry_i_8_n_0));
  CARRY4 prod_wide__59_carry
       (.CI(1'b0),
        .CO({prod_wide__59_carry_n_0,prod_wide__59_carry_n_1,prod_wide__59_carry_n_2,prod_wide__59_carry_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__59_carry_i_1_n_0,prod_wide__59_carry_i_2_n_0,prod_wide__59_carry_i_3_n_0,1'b0}),
        .O({prod_wide__59_carry_n_4,prod_wide__59_carry_n_5,prod_wide__59_carry_n_6,prod_wide__59_carry_n_7}),
        .S({prod_wide__59_carry_i_4_n_0,prod_wide__59_carry_i_5_n_0,prod_wide__59_carry_i_6_n_0,prod_wide__59_carry_i_7_n_0}));
  CARRY4 prod_wide__59_carry__0
       (.CI(prod_wide__59_carry_n_0),
        .CO({prod_wide__59_carry__0_n_0,prod_wide__59_carry__0_n_1,prod_wide__59_carry__0_n_2,prod_wide__59_carry__0_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__59_carry__0_i_1_n_0,prod_wide__59_carry__0_i_2_n_0,prod_wide__59_carry__0_i_3_n_0,prod_wide__59_carry__0_i_4_n_0}),
        .O({prod_wide__59_carry__0_n_4,prod_wide__59_carry__0_n_5,prod_wide__59_carry__0_n_6,prod_wide__59_carry__0_n_7}),
        .S({prod_wide__59_carry__0_i_5_n_0,prod_wide__59_carry__0_i_6_n_0,prod_wide__59_carry__0_i_7_n_0,prod_wide__59_carry__0_i_8_n_0}));
  LUT4 #(
    .INIT(16'h7000)) 
    prod_wide__59_carry__0_i_1
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[5]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[6]),
        .O(prod_wide__59_carry__0_i_1_n_0));
  LUT4 #(
    .INIT(16'h7000)) 
    prod_wide__59_carry__0_i_2
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[4]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[5]),
        .O(prod_wide__59_carry__0_i_2_n_0));
  LUT4 #(
    .INIT(16'h7000)) 
    prod_wide__59_carry__0_i_3
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[3]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[4]),
        .O(prod_wide__59_carry__0_i_3_n_0));
  LUT4 #(
    .INIT(16'h7000)) 
    prod_wide__59_carry__0_i_4
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[2]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[3]),
        .O(prod_wide__59_carry__0_i_4_n_0));
  LUT5 #(
    .INIT(32'h738CC0C0)) 
    prod_wide__59_carry__0_i_5
       (.I0(SD_AXIS_TDATA[5]),
        .I1(SD_AXIS_TDATA[6]),
        .I2(SD_AXIS_TDATA[15]),
        .I3(SD_AXIS_TDATA[7]),
        .I4(SD_AXIS_TDATA[14]),
        .O(prod_wide__59_carry__0_i_5_n_0));
  LUT5 #(
    .INIT(32'h8C733F3F)) 
    prod_wide__59_carry__0_i_6
       (.I0(SD_AXIS_TDATA[4]),
        .I1(SD_AXIS_TDATA[5]),
        .I2(SD_AXIS_TDATA[15]),
        .I3(SD_AXIS_TDATA[6]),
        .I4(SD_AXIS_TDATA[14]),
        .O(prod_wide__59_carry__0_i_6_n_0));
  LUT5 #(
    .INIT(32'h8C733F3F)) 
    prod_wide__59_carry__0_i_7
       (.I0(SD_AXIS_TDATA[3]),
        .I1(SD_AXIS_TDATA[4]),
        .I2(SD_AXIS_TDATA[15]),
        .I3(SD_AXIS_TDATA[5]),
        .I4(SD_AXIS_TDATA[14]),
        .O(prod_wide__59_carry__0_i_7_n_0));
  LUT5 #(
    .INIT(32'h8C733F3F)) 
    prod_wide__59_carry__0_i_8
       (.I0(SD_AXIS_TDATA[2]),
        .I1(SD_AXIS_TDATA[3]),
        .I2(SD_AXIS_TDATA[15]),
        .I3(SD_AXIS_TDATA[4]),
        .I4(SD_AXIS_TDATA[14]),
        .O(prod_wide__59_carry__0_i_8_n_0));
  CARRY4 prod_wide__59_carry__1
       (.CI(prod_wide__59_carry__0_n_0),
        .CO({NLW_prod_wide__59_carry__1_CO_UNCONNECTED[3:1],prod_wide__59_carry__1_n_3}),
        .CYINIT(1'b0),
        .DI({1'b0,1'b0,1'b0,prod_wide__59_carry__1_i_1_n_0}),
        .O({NLW_prod_wide__59_carry__1_O_UNCONNECTED[3:2],prod_wide__59_carry__1_n_6,prod_wide__59_carry__1_n_7}),
        .S({1'b0,1'b0,1'b1,prod_wide__59_carry__1_i_2_n_0}));
  LUT4 #(
    .INIT(16'h0777)) 
    prod_wide__59_carry__1_i_1
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[6]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[7]),
        .O(prod_wide__59_carry__1_i_1_n_0));
  LUT4 #(
    .INIT(16'hE53F)) 
    prod_wide__59_carry__1_i_2
       (.I0(SD_AXIS_TDATA[14]),
        .I1(SD_AXIS_TDATA[6]),
        .I2(SD_AXIS_TDATA[15]),
        .I3(SD_AXIS_TDATA[7]),
        .O(prod_wide__59_carry__1_i_2_n_0));
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__59_carry_i_1
       (.I0(SD_AXIS_TDATA[1]),
        .I1(SD_AXIS_TDATA[15]),
        .O(prod_wide__59_carry_i_1_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__59_carry_i_2
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[1]),
        .O(prod_wide__59_carry_i_2_n_0));
  LUT2 #(
    .INIT(4'h7)) 
    prod_wide__59_carry_i_3
       (.I0(SD_AXIS_TDATA[0]),
        .I1(SD_AXIS_TDATA[15]),
        .O(prod_wide__59_carry_i_3_n_0));
  LUT5 #(
    .INIT(32'h9F606060)) 
    prod_wide__59_carry_i_4
       (.I0(SD_AXIS_TDATA[1]),
        .I1(SD_AXIS_TDATA[2]),
        .I2(SD_AXIS_TDATA[15]),
        .I3(SD_AXIS_TDATA[3]),
        .I4(SD_AXIS_TDATA[14]),
        .O(prod_wide__59_carry_i_4_n_0));
  LUT4 #(
    .INIT(16'h7888)) 
    prod_wide__59_carry_i_5
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[1]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[2]),
        .O(prod_wide__59_carry_i_5_n_0));
  LUT4 #(
    .INIT(16'h8777)) 
    prod_wide__59_carry_i_6
       (.I0(SD_AXIS_TDATA[15]),
        .I1(SD_AXIS_TDATA[0]),
        .I2(SD_AXIS_TDATA[14]),
        .I3(SD_AXIS_TDATA[1]),
        .O(prod_wide__59_carry_i_6_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__59_carry_i_7
       (.I0(SD_AXIS_TDATA[0]),
        .I1(SD_AXIS_TDATA[14]),
        .O(prod_wide__59_carry_i_7_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 prod_wide__86_carry
       (.CI(1'b0),
        .CO({prod_wide__86_carry_n_0,prod_wide__86_carry_n_1,prod_wide__86_carry_n_2,prod_wide__86_carry_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__86_carry_i_1_n_0,prod_wide__86_carry_i_2_n_0,prod_wide__86_carry_i_3_n_0,1'b0}),
        .O(prod_wide[6:3]),
        .S({prod_wide__86_carry_i_4_n_0,prod_wide__86_carry_i_5_n_0,prod_wide__86_carry_i_6_n_0,prod_wide__86_carry_i_7_n_0}));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 prod_wide__86_carry__0
       (.CI(prod_wide__86_carry_n_0),
        .CO({prod_wide__86_carry__0_n_0,prod_wide__86_carry__0_n_1,prod_wide__86_carry__0_n_2,prod_wide__86_carry__0_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__86_carry__0_i_1_n_0,prod_wide__86_carry__0_i_2_n_0,prod_wide__86_carry__0_i_3_n_0,prod_wide__86_carry__0_i_4_n_0}),
        .O(prod_wide[10:7]),
        .S({prod_wide__86_carry__0_i_5_n_0,prod_wide__86_carry__0_i_6_n_0,prod_wide__86_carry__0_i_7_n_0,prod_wide__86_carry__0_i_8_n_0}));
  LUT3 #(
    .INIT(8'hE8)) 
    prod_wide__86_carry__0_i_1
       (.I0(prod_wide__59_carry_n_4),
        .I1(prod_wide__30_carry__0_n_5),
        .I2(prod_wide__0_carry__1_n_6),
        .O(prod_wide__86_carry__0_i_1_n_0));
  (* HLUTNM = "lutpair2" *) 
  LUT3 #(
    .INIT(8'hE8)) 
    prod_wide__86_carry__0_i_2
       (.I0(prod_wide__59_carry_n_5),
        .I1(prod_wide__30_carry__0_n_6),
        .I2(prod_wide__0_carry__1_n_7),
        .O(prod_wide__86_carry__0_i_2_n_0));
  (* HLUTNM = "lutpair1" *) 
  LUT3 #(
    .INIT(8'hE8)) 
    prod_wide__86_carry__0_i_3
       (.I0(prod_wide__59_carry_n_6),
        .I1(prod_wide__30_carry__0_n_7),
        .I2(prod_wide__0_carry__0_n_4),
        .O(prod_wide__86_carry__0_i_3_n_0));
  (* HLUTNM = "lutpair0" *) 
  LUT3 #(
    .INIT(8'hE8)) 
    prod_wide__86_carry__0_i_4
       (.I0(prod_wide__59_carry_n_7),
        .I1(prod_wide__30_carry_n_4),
        .I2(prod_wide__0_carry__0_n_5),
        .O(prod_wide__86_carry__0_i_4_n_0));
  LUT4 #(
    .INIT(16'h6996)) 
    prod_wide__86_carry__0_i_5
       (.I0(prod_wide__86_carry__0_i_1_n_0),
        .I1(prod_wide__30_carry__0_n_4),
        .I2(prod_wide__59_carry__0_n_7),
        .I3(prod_wide__0_carry__1_n_1),
        .O(prod_wide__86_carry__0_i_5_n_0));
  LUT4 #(
    .INIT(16'h6996)) 
    prod_wide__86_carry__0_i_6
       (.I0(prod_wide__59_carry_n_4),
        .I1(prod_wide__30_carry__0_n_5),
        .I2(prod_wide__0_carry__1_n_6),
        .I3(prod_wide__86_carry__0_i_2_n_0),
        .O(prod_wide__86_carry__0_i_6_n_0));
  (* HLUTNM = "lutpair2" *) 
  LUT4 #(
    .INIT(16'h6996)) 
    prod_wide__86_carry__0_i_7
       (.I0(prod_wide__59_carry_n_5),
        .I1(prod_wide__30_carry__0_n_6),
        .I2(prod_wide__0_carry__1_n_7),
        .I3(prod_wide__86_carry__0_i_3_n_0),
        .O(prod_wide__86_carry__0_i_7_n_0));
  (* HLUTNM = "lutpair1" *) 
  LUT4 #(
    .INIT(16'h6996)) 
    prod_wide__86_carry__0_i_8
       (.I0(prod_wide__59_carry_n_6),
        .I1(prod_wide__30_carry__0_n_7),
        .I2(prod_wide__0_carry__0_n_4),
        .I3(prod_wide__86_carry__0_i_4_n_0),
        .O(prod_wide__86_carry__0_i_8_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 prod_wide__86_carry__1
       (.CI(prod_wide__86_carry__0_n_0),
        .CO({prod_wide__86_carry__1_n_0,prod_wide__86_carry__1_n_1,prod_wide__86_carry__1_n_2,prod_wide__86_carry__1_n_3}),
        .CYINIT(1'b0),
        .DI({prod_wide__59_carry__1_n_7,prod_wide__86_carry__1_i_1_n_0,prod_wide__86_carry__1_i_2_n_0,prod_wide__86_carry__1_i_3_n_0}),
        .O(prod_wide[14:11]),
        .S({prod_wide__86_carry__1_i_4_n_0,prod_wide__86_carry__1_i_5_n_0,prod_wide__86_carry__1_i_6_n_0,prod_wide__86_carry__1_i_7_n_0}));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__86_carry__1_i_1
       (.I0(prod_wide__30_carry__1_n_6),
        .I1(prod_wide__59_carry__0_n_5),
        .O(prod_wide__86_carry__1_i_1_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__86_carry__1_i_2
       (.I0(prod_wide__30_carry__1_n_7),
        .I1(prod_wide__59_carry__0_n_6),
        .O(prod_wide__86_carry__1_i_2_n_0));
  LUT3 #(
    .INIT(8'hE8)) 
    prod_wide__86_carry__1_i_3
       (.I0(prod_wide__59_carry__0_n_7),
        .I1(prod_wide__30_carry__0_n_4),
        .I2(prod_wide__0_carry__1_n_1),
        .O(prod_wide__86_carry__1_i_3_n_0));
  LUT3 #(
    .INIT(8'h78)) 
    prod_wide__86_carry__1_i_4
       (.I0(prod_wide__30_carry__1_n_1),
        .I1(prod_wide__59_carry__0_n_4),
        .I2(prod_wide__59_carry__1_n_7),
        .O(prod_wide__86_carry__1_i_4_n_0));
  LUT4 #(
    .INIT(16'h8778)) 
    prod_wide__86_carry__1_i_5
       (.I0(prod_wide__30_carry__1_n_6),
        .I1(prod_wide__59_carry__0_n_5),
        .I2(prod_wide__59_carry__0_n_4),
        .I3(prod_wide__30_carry__1_n_1),
        .O(prod_wide__86_carry__1_i_5_n_0));
  LUT4 #(
    .INIT(16'h8778)) 
    prod_wide__86_carry__1_i_6
       (.I0(prod_wide__30_carry__1_n_7),
        .I1(prod_wide__59_carry__0_n_6),
        .I2(prod_wide__59_carry__0_n_5),
        .I3(prod_wide__30_carry__1_n_6),
        .O(prod_wide__86_carry__1_i_6_n_0));
  LUT5 #(
    .INIT(32'hE81717E8)) 
    prod_wide__86_carry__1_i_7
       (.I0(prod_wide__0_carry__1_n_1),
        .I1(prod_wide__30_carry__0_n_4),
        .I2(prod_wide__59_carry__0_n_7),
        .I3(prod_wide__59_carry__0_n_6),
        .I4(prod_wide__30_carry__1_n_7),
        .O(prod_wide__86_carry__1_i_7_n_0));
  (* ADDER_THRESHOLD = "35" *) 
  CARRY4 prod_wide__86_carry__2
       (.CI(prod_wide__86_carry__1_n_0),
        .CO(NLW_prod_wide__86_carry__2_CO_UNCONNECTED[3:0]),
        .CYINIT(1'b0),
        .DI({1'b0,1'b0,1'b0,1'b0}),
        .O({NLW_prod_wide__86_carry__2_O_UNCONNECTED[3:1],prod_wide[15]}),
        .S({1'b0,1'b0,1'b0,prod_wide__59_carry__1_n_6}));
  (* HLUTNM = "lutpair3" *) 
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__86_carry_i_1
       (.I0(prod_wide__30_carry_n_5),
        .I1(prod_wide__0_carry__0_n_6),
        .O(prod_wide__86_carry_i_1_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__86_carry_i_2
       (.I0(prod_wide__0_carry__0_n_7),
        .I1(prod_wide__30_carry_n_6),
        .O(prod_wide__86_carry_i_2_n_0));
  LUT2 #(
    .INIT(4'h8)) 
    prod_wide__86_carry_i_3
       (.I0(prod_wide__0_carry_n_4),
        .I1(prod_wide__30_carry_n_7),
        .O(prod_wide__86_carry_i_3_n_0));
  (* HLUTNM = "lutpair0" *) 
  LUT4 #(
    .INIT(16'h6996)) 
    prod_wide__86_carry_i_4
       (.I0(prod_wide__59_carry_n_7),
        .I1(prod_wide__30_carry_n_4),
        .I2(prod_wide__0_carry__0_n_5),
        .I3(prod_wide__86_carry_i_1_n_0),
        .O(prod_wide__86_carry_i_4_n_0));
  (* HLUTNM = "lutpair3" *) 
  LUT4 #(
    .INIT(16'h9666)) 
    prod_wide__86_carry_i_5
       (.I0(prod_wide__30_carry_n_5),
        .I1(prod_wide__0_carry__0_n_6),
        .I2(prod_wide__0_carry__0_n_7),
        .I3(prod_wide__30_carry_n_6),
        .O(prod_wide__86_carry_i_5_n_0));
  LUT4 #(
    .INIT(16'h8778)) 
    prod_wide__86_carry_i_6
       (.I0(prod_wide__0_carry_n_4),
        .I1(prod_wide__30_carry_n_7),
        .I2(prod_wide__30_carry_n_6),
        .I3(prod_wide__0_carry__0_n_7),
        .O(prod_wide__86_carry_i_6_n_0));
  LUT2 #(
    .INIT(4'h6)) 
    prod_wide__86_carry_i_7
       (.I0(prod_wide__0_carry_n_4),
        .I1(prod_wide__30_carry_n_7),
        .O(prod_wide__86_carry_i_7_n_0));
  (* SOFT_HLUTNM = "soft_lutpair0" *) 
  LUT5 #(
    .INIT(32'h22220322)) 
    \state[0]_i_1 
       (.I0(state[0]),
        .I1(state[1]),
        .I2(SD_AXIS_TLAST),
        .I3(SD_AXIS_TVALID),
        .I4(out_valid_q_reg_0),
        .O(state_n[0]));
  LUT6 #(
    .INIT(64'h101010105F505050)) 
    \state[1]_i_1 
       (.I0(state[0]),
        .I1(MO_AXIS_TREADY),
        .I2(state[1]),
        .I3(SD_AXIS_TLAST),
        .I4(SD_AXIS_TVALID),
        .I5(out_valid_q_reg_0),
        .O(state_n[1]));
  FDRE #(
    .INIT(1'b0)) 
    \state_reg[0] 
       (.C(ACLK),
        .CE(1'b1),
        .D(state_n[0]),
        .Q(state[0]),
        .R(p_0_in));
  FDRE #(
    .INIT(1'b0)) 
    \state_reg[1] 
       (.C(ACLK),
        .CE(1'b1),
        .D(state_n[1]),
        .Q(state[1]),
        .R(p_0_in));
endmodule
`ifndef GLBL
`define GLBL
`timescale  1 ps / 1 ps

module glbl ();

    parameter ROC_WIDTH = 100000;
    parameter TOC_WIDTH = 0;
    parameter GRES_WIDTH = 10000;
    parameter GRES_START = 10000;

//--------   STARTUP Globals --------------
    wire GSR;
    wire GTS;
    wire GWE;
    wire PRLD;
    wire GRESTORE;
    tri1 p_up_tmp;
    tri (weak1, strong0) PLL_LOCKG = p_up_tmp;

    wire PROGB_GLBL;
    wire CCLKO_GLBL;
    wire FCSBO_GLBL;
    wire [3:0] DO_GLBL;
    wire [3:0] DI_GLBL;
   
    reg GSR_int;
    reg GTS_int;
    reg PRLD_int;
    reg GRESTORE_int;

//--------   JTAG Globals --------------
    wire JTAG_TDO_GLBL;
    wire JTAG_TCK_GLBL;
    wire JTAG_TDI_GLBL;
    wire JTAG_TMS_GLBL;
    wire JTAG_TRST_GLBL;

    reg JTAG_CAPTURE_GLBL;
    reg JTAG_RESET_GLBL;
    reg JTAG_SHIFT_GLBL;
    reg JTAG_UPDATE_GLBL;
    reg JTAG_RUNTEST_GLBL;

    reg JTAG_SEL1_GLBL = 0;
    reg JTAG_SEL2_GLBL = 0 ;
    reg JTAG_SEL3_GLBL = 0;
    reg JTAG_SEL4_GLBL = 0;

    reg JTAG_USER_TDO1_GLBL = 1'bz;
    reg JTAG_USER_TDO2_GLBL = 1'bz;
    reg JTAG_USER_TDO3_GLBL = 1'bz;
    reg JTAG_USER_TDO4_GLBL = 1'bz;

    assign (strong1, weak0) GSR = GSR_int;
    assign (strong1, weak0) GTS = GTS_int;
    assign (weak1, weak0) PRLD = PRLD_int;
    assign (strong1, weak0) GRESTORE = GRESTORE_int;

    initial begin
	GSR_int = 1'b1;
	PRLD_int = 1'b1;
	#(ROC_WIDTH)
	GSR_int = 1'b0;
	PRLD_int = 1'b0;
    end

    initial begin
	GTS_int = 1'b1;
	#(TOC_WIDTH)
	GTS_int = 1'b0;
    end

    initial begin 
	GRESTORE_int = 1'b0;
	#(GRES_START);
	GRESTORE_int = 1'b1;
	#(GRES_WIDTH);
	GRESTORE_int = 1'b0;
    end

endmodule
`endif
