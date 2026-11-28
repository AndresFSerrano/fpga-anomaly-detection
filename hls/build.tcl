set root [file normalize [file join [file dirname [info script]] ..]]
set args $argv
if {[lindex $args 0] eq "-f"} {
    set args [lrange $args 2 end]
}
set top [lindex $args 0]
set tag [lindex $args 1]
set steps [lrange $args 2 end]
set encoder_dir [file join $root build hls4ml_encoder firmware]
set work [file join $root build hls $tag]
file mkdir $work
cd $work
set flags "-std=c++14 -I$encoder_dir -I[file join $root hls]"

open_project -reset ${top}_prj
set_top $top
add_files [file join $encoder_dir anomaly_encoder.cpp] -cflags $flags
if {$top eq "anomaly_trigger"} {
    add_files [file join $root hls anomaly_trigger.cpp] -cflags $flags
    add_files -tb [file join $root hls anomaly_trigger_tb.cpp] -cflags $flags
    add_files -tb [file join $root build hls vectors.txt]
    add_files -tb [file join $encoder_dir weights]
}
open_solution -reset solution1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 10 -name default
set_clock_uncertainty 27%
config_compile -name_max_length 80
config_schedule -enable_dsp_full_reg=false
config_op mul -latency 2

if {"csim" in $steps} {
    csim_design
}
if {"synth" in $steps} {
    csynth_design
}
if {"cosim" in $steps} {
    cosim_design
}
if {"export" in $steps} {
    export_design -format ip_catalog -vendor user -library hls -version 1.0 -display_name "Anomaly trigger" \
        -output [file join $root results stage3 anomaly_trigger_ip.zip]
}
exit
