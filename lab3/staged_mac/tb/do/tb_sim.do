# staged_mac_tb.do — Self-checking DO-file testbench for staged_mac.vhd
# Usage (in Questa/ModelSim transcript):   do staged_mac_tb.do

onerror {quit -code 1}

# ---------- Build DUT ----------
if {[file exists work]} { vdel -lib work -all }
vlib work
vmap work work

# Adjust the path to your VHDL file if needed
vcom -2008 staged_mac.vhd

# Elaborate DUT (not a TB—this DO drives the DUT directly)
vsim -t ns -voptargs=+acc work.staged_mac

# ---------- Clock & Reset ----------
# Clock (your syntax): 1 at t=0, 0 at 5ps, repeat every 10ps
force sim:/staged_mac/ACLK 1 0, 0 {5 ps} -r 10
run 20

# Active-LOW reset: low for 40ns, then high
force sim:/staged_mac/ARESETN 0 0 -cancel 40
run 40
force sim:/staged_mac/ARESETN 1 0
run 30

# Consumer ready by default (no back-pressure unless we change it)
force sim:/staged_mac/MO_AXIS_TREADY 1 0

# ---------- Helper procs ----------
# Wait until SD_AXIS_TREADY=1 so a TVALID pulse gets accepted
proc wait_ready {} {
  while { [examine sim:/staged_mac/SD_AXIS_TREADY] != 1 } { run 1 }
}

# Pack {b,a} into a 16-bit word using your 16#hhhh style (a=low byte, b=high byte)
proc pack_ab {a b} {
  set a8 [format %02X [expr {($a) & 0xFF}]]
  set b8 [format %02X [expr {($b) & 0xFF}]]
  return 16#${b8}${a8}
}

# Send ONE beat and HOLD TVALID until a handshake happens
# is_first/is_last are 0/1
proc send_beat {a b is_first is_last} {
  set data [pack_ab $a $b]
  wait_ready
  force sim:/staged_mac/SD_AXIS_TDATA  $data
  force sim:/staged_mac/SD_AXIS_TUSER  $is_first
  force sim:/staged_mac/SD_AXIS_TLAST  $is_last
  force sim:/staged_mac/SD_AXIS_TVALID 1 0
  # Cross one rising edge with TREADY=1
  run 10
  # Deassert after acceptance
  force sim:/staged_mac/SD_AXIS_TVALID 0 0
  force sim:/staged_mac/SD_AXIS_TUSER  0 0
  force sim:/staged_mac/SD_AXIS_TLAST  0 0
}

# To compare results, convert signed decimal → 32-bit two's complement hex
proc twos32_hex {val} {
  set u32 [expr {($val) & 0xFFFFFFFF}]
  return [format 0x%08X $u32]
}

# Wait for output valid and compare against expected (decimal). Exit nonzero on fail.
proc expect_result {expected_dec} {
  while { [examine sim:/staged_mac/MO_AXIS_TVALID] != 1 } { run 1 }
  set got_hex [format 0x%08X [examine -unsigned sim:/staged_mac/MO_AXIS_TDATA]]
  set exp_hex [twos32_hex $expected_dec]
  if {$got_hex ne $exp_hex} {
    echo "FAIL expected $exp_hex, got $got_hex"
    quit -code 2
  } else {
    echo "PASS got $got_hex"
  }
  # Give DUT one cycle to clear valid after consumer is ready
  run 10
}

# ---------- TESTS ----------
# T1: Single-beat frame: 1*1 = 1
send_beat 1 1 1 1
expect_result 1
run 20

# T2: Two-beat frame: (1*1)+(2*3) = 1 + 6 = 7
send_beat 1 1 1 0
send_beat 2 3 0 1
expect_result 7
run 20

# T3: Two one-beat frames back-to-back: 3*2=6, then 2*2=4
send_beat 3 2 1 1
expect_result 6
send_beat 2 2 1 1
expect_result 4
run 20

# T4: Extremes mix:
# 127*127 + (-128*-128) + (127*-128) = 16129 + 16384 - 16256 = 16257
send_beat 127 127 1 0
send_beat -128 -128 0 0
send_beat 127 -128 0 1
expect_result 16257
run 20

# T5: Multi-beat sequence: (1*1) + (1*2) + (3*2) = 1 + 2 + 6 = 9
send_beat 1 1 1 0
run 10
send_beat 1 2 0 0
run 30
send_beat 3 2 0 1
expect_result 9
run 20

# T6: Back-pressure test: hold result until consumer ready
# Send 4*2=8 while MO_AXIS_TREADY=0, then release
force sim:/staged_mac/MO_AXIS_TREADY 0 0
send_beat 4 2 1 1
# Wait a bit with result held
run 50
# Release consumer and check
force sim:/staged_mac/MO_AXIS_TREADY 1 0
expect_result 8

echo "All tests passed."
quit -code 0
