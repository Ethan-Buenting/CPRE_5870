# piped_mac_tb.tcl — Edge-case Tcl testbench for Vivado/xsim (no VHDL TB required)

# ---------- Compile & Elaborate ----------
exec xvhdl -2008 piped_mac.vhd
exec xelab work.piped_mac -debug typical -s piped_mac_dut

# ---------- Launch GUI ----------
xsim piped_mac_dut -gui

# ---------- Clock & Reset ----------
# 100 MHz clock: 1 at 0ns, 0 at 5ns, repeat 10ns
add_force /piped_mac/ACLK {1 0ns} {0 5ns} -repeat_every 10ns
# Active-low reset: low 100ns, then high
add_force /piped_mac/ARESETN 0
run 100 ns
add_force /piped_mac/ARESETN 1
run 30 ns

# Consumer ready by default
add_force /piped_mac/MO_AXIS_TREADY 1

# ---------- Waves (so you can see the chart) ----------
add_wave /piped_mac/ACLK
add_wave /piped_mac/ARESETN
add_wave /piped_mac/SD_AXIS_TVALID
add_wave /piped_mac/SD_AXIS_TREADY
add_wave /piped_mac/SD_AXIS_TDATA
add_wave /piped_mac/SD_AXIS_TLAST
add_wave /piped_mac/SD_AXIS_TUSER
add_wave /piped_mac/SD_AXIS_TID
add_wave /piped_mac/MO_AXIS_TVALID
add_wave /piped_mac/MO_AXIS_TREADY
add_wave /piped_mac/MO_AXIS_TDATA
add_wave /piped_mac/MO_AXIS_TLAST
add_wave /piped_mac/MO_AXIS_TID


# ---------- Small helpers ----------
# Poll SD_AXIS_TREADY until it's '1' (ensures handshakes happen)
proc wait_ready {} {
  while { [string trim [get_value /piped_mac/SD_AXIS_TREADY]] ne "1" } { run 1 ns }
}

# Pack {b,a} into a single 16-bit word for TDATA (a=low byte, b=high byte)
proc pack_ab {a b} {
  # two's complement to 8-bit
  set aa [expr {($a) & 0xFF}]
  set bb [expr {($b) & 0xFF}]
  # return plain 4-hex-digit string like "BBaa" (no 16# prefix)
  return [format "%02X%02X" $bb $aa]
}

# Drive ONE AXIS beat; hold TVALID until a TREADY=1 rising edge occurs
# is_first/is_last are 0/1 integers
proc send_beat {a b is_first is_last} {
  set word [pack_ab $a $b]
  wait_ready
  add_force -radix hex /piped_mac/SD_AXIS_TDATA  $word
  add_force            /piped_mac/SD_AXIS_TUSER  $is_first
  add_force            /piped_mac/SD_AXIS_TLAST  $is_last
  add_force            /piped_mac/SD_AXIS_TVALID 1
  # Give one full clock so the handshake occurs on a rising edge
  run 10 ns
  # Deassert after acceptance
  add_force /piped_mac/SD_AXIS_TVALID 0
  add_force /piped_mac/SD_AXIS_TUSER  0
  add_force /piped_mac/SD_AXIS_TLAST  0
}

# Wait for output valid and compare to expected signed decimal
proc expect_result {expected_dec} {
  # wait for MO_AXIS_TVALID
  while { [string trim [get_value /piped_mac/MO_AXIS_TVALID]] ne "1" } { run 1 ns }

  # read as hex; returns something like "FFFFFFFF" or "00000001"
  set got_hex [string trim [get_value -radix hex /piped_mac/MO_AXIS_TDATA]]
  scan $got_hex %x got_u         ;# parse to unsigned integer
  # convert unsigned -> signed (32-bit two's complement)
  if { $got_u >= 0x80000000 } {
    set got [expr {$got_u - 0x100000000}]
  } else {
    set got $got_u
  }

  if { $got != $expected_dec } {
    puts "FAIL expected $expected_dec, got $got (hex=$got_hex)"
    return -code error "Mismatch"
  } else {
    puts "PASS got $got"
  }
  run 10 ns
}

# ========= TESTS ==========

# T0: Zero case: 0*0 = 0  (one-beat frame)
send_beat 0 0 1 1
expect_result 0
run 20 ns

# T1: Sign sanity: 1*1=1, 1*(-1)=-1, (-1)*1=-1, (-1)*(-1)=1  (four one-beat frames)
send_beat 1 1 1 1
expect_result 1
send_beat 1 -1 1 1
expect_result -1
send_beat -1 1 1 1
expect_result -1
send_beat -1 -1 1 1
expect_result 1
run 20 ns

# T2: Two-beat frame: (1*2) + (3*4) = 2 + 12 = 14
send_beat 1 2 1 0
send_beat 3 4 0 1
expect_result 14
run 20 ns

# T3: Edge extremes (int8): 127*127 + (-128*-128) + (127*-128) = 16257
set expected  [expr {127*127 + (-128)*(-128) + 127*(-128)}]
send_beat 127 127 1 0
send_beat -128 -128 0 0
send_beat 127 -128 0 1
expect_result $expected
run 20 ns

# T4: Mixed signs multi-beat:
# (127*1) + (-128*1) + (1*-128) + (-1*127) = 127 -128 -128 -127 = -256
send_beat 127   1 1 0
send_beat -128  1 0 0
send_beat 1   -128 0 0
send_beat -1  127  0 1
expect_result -256
run 20 ns

# T5: Long accumulation (typical CNN dot product size), 400 terms 127*127
# Expect 16129 * 400 = 6,451,600 (fits in 32-bit)
set expected [expr {16129 * 400}]
# Start
send_beat 127 127 1 0
# Middle 398 terms (no TLAST)
for {set i 0} {$i < 398} {incr i} {
  send_beat 127 127 0 0
}
# Last term with TLAST
send_beat 127 127 0 1
expect_result $expected
run 20 ns

# T6: Back-pressure: hold result until consumer ready
# MO_AXIS_TREADY=0 -> send 4*2 (8), then release and check
add_force /piped_mac/MO_AXIS_TREADY 0
send_beat 4 2 1 1
run 100 ns
add_force /piped_mac/MO_AXIS_TREADY 1
expect_result 8
run 20 ns

# T7: Throughput test — one beat every cycle for N=16 beats
# Data: a=b=1 for 15 beats, then TLAST on the 16th (sum = 16)
# Keep TVALID asserted continuously (we still gate on TREADY inside send_beat)
set N 16
# First beat (SOF)
send_beat 1 1 1 0
# Middle beats
for {set i 2} {$i < $N} {incr i} {
  send_beat 1 1 0 0
}
# Last beat (TLAST)
send_beat 1 1 0 1
expect_result $N
run 20 ns

puts "ALL EDGE-CASE TESTS PASSED."
# Keep GUI open; comment out to auto-exit
# quit
