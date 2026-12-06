set root [file normalize [file join [file dirname [info script]] ..]]
set tag [lindex $argv 0]
set ip_zip [file normalize [file join $root [lindex $argv 1]]]
set mhz [lindex $argv 2]
set steps [lrange $argv 3 end]
set work [file join $root build vivado $tag]
set out [file join $work out]
set reports [file join $root results stage4 reports]
set dest [file join $root overlay]
if {[string match "student_bram*" $tag]} {
    set reports [file join $root results stage6 reports]
    set dest [file join $root overlay_student_bram]
} elseif {[string match "student*" $tag]} {
    set reports [file join $root results stage5 reports]
    set dest [file join $root overlay_student]
}
set bd_name bd
set_param general.maxThreads 2

proc ps7_config {mhz} {
    return [list \
        CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {50} \
        CONFIG.PCW_APU_PERIPHERAL_FREQMHZ {650} \
        CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K256M16 RE-125} \
        CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {16 Bit} \
        CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {525} \
        CONFIG.PCW_PRESET_BANK1_VOLTAGE {LVCMOS 1.8V} \
        CONFIG.PCW_UART0_PERIPHERAL_ENABLE {1} \
        CONFIG.PCW_UART0_UART0_IO {MIO 14 .. 15} \
        CONFIG.PCW_ENET0_PERIPHERAL_ENABLE {1} \
        CONFIG.PCW_ENET0_ENET0_IO {MIO 16 .. 27} \
        CONFIG.PCW_ENET0_GRP_MDIO_ENABLE {1} \
        CONFIG.PCW_ENET0_GRP_MDIO_IO {MIO 52 .. 53} \
        CONFIG.PCW_ENET0_PERIPHERAL_FREQMHZ {1000 Mbps} \
        CONFIG.PCW_USE_M_AXI_GP0 {1} \
        CONFIG.PCW_USE_S_AXI_HP0 {1} \
        CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
        CONFIG.PCW_USE_FABRIC_INTERRUPT {1} \
        CONFIG.PCW_IRQ_F2P_INTR {1} \
        CONFIG.PCW_EN_CLK0_PORT {1} \
        CONFIG.PCW_EN_RST0_PORT {1} \
        CONFIG.PCW_FCLK0_PERIPHERAL_CLKSRC {IO PLL} \
        CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $mhz]
}

proc dma_config {} {
    return [list \
        CONFIG.c_include_sg {0} \
        CONFIG.c_sg_length_width {26} \
        CONFIG.c_addr_width {32} \
        CONFIG.c_include_mm2s {1} \
        CONFIG.c_include_s2mm {1} \
        CONFIG.c_m_axi_mm2s_data_width {64} \
        CONFIG.c_m_axis_mm2s_tdata_width {64} \
        CONFIG.c_m_axi_s2mm_data_width {64} \
        CONFIG.c_s_axis_s2mm_tdata_width {64} \
        CONFIG.c_mm2s_burst_size {16} \
        CONFIG.c_s2mm_burst_size {16}]
}

proc build_bd {root work ip_zip bd_name mhz} {
    file delete -force $work
    set repo [file join $work ip_repo]
    file mkdir $repo
    create_project -force ol $work -part xc7z020clg400-1
    set_property target_language Verilog [current_project]
    set_property ip_repo_paths $repo [current_project]
    update_ip_catalog
    update_ip_catalog -add_ip $ip_zip -repo_path $repo
    update_ip_catalog -rebuild
    add_files -fileset constrs_1 -norecurse [file join $root board overlay.xdc]
    add_files -norecurse [file join $root board axis_probe.v]
    update_compile_order -fileset sources_1

    create_bd_design $bd_name
    set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} $ps
    set_property -dict [ps7_config $mhz] $ps
    set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma axi_dma_0]
    set_property -dict [dma_config] $dma
    create_bd_cell -type ip -vlnv user:hls:anomaly_trigger:1.0 trigger
    create_bd_cell -type module -reference axis_probe probe
    set periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect ps7_axi_periph]
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {3}] $periph
    set mem [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect axi_mem_intercon]
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $mem
    set irq [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat irq_concat]
    set_property CONFIG.NUM_PORTS {3} $irq
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_ps7_fclk0

    connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins ps7_axi_periph/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
    connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M01_AXI] [get_bd_intf_pins trigger/s_axi_control]
    connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M02_AXI] [get_bd_intf_pins probe/s_axi]
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_mem_intercon/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins axi_mem_intercon/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
    connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins probe/s_axis_in]
    connect_bd_intf_net [get_bd_intf_pins probe/m_axis_in] [get_bd_intf_pins trigger/in_r]
    connect_bd_intf_net [get_bd_intf_pins trigger/out_r] [get_bd_intf_pins probe/s_axis_out]
    connect_bd_intf_net [get_bd_intf_pins probe/m_axis_out] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]

    connect_bd_net [get_bd_pins axi_dma_0/mm2s_introut] [get_bd_pins irq_concat/In0]
    connect_bd_net [get_bd_pins axi_dma_0/s2mm_introut] [get_bd_pins irq_concat/In1]
    connect_bd_net [get_bd_pins trigger/interrupt] [get_bd_pins irq_concat/In2]
    connect_bd_net [get_bd_pins irq_concat/dout] [get_bd_pins ps7/IRQ_F2P]

    set clk [get_bd_pins ps7/FCLK_CLK0]
    foreach pin {
        ps7/M_AXI_GP0_ACLK ps7/S_AXI_HP0_ACLK
        ps7_axi_periph/ACLK ps7_axi_periph/S00_ACLK ps7_axi_periph/M00_ACLK ps7_axi_periph/M01_ACLK
        ps7_axi_periph/M02_ACLK probe/aclk
        axi_mem_intercon/ACLK axi_mem_intercon/S00_ACLK axi_mem_intercon/S01_ACLK axi_mem_intercon/M00_ACLK
        axi_dma_0/s_axi_lite_aclk axi_dma_0/m_axi_mm2s_aclk axi_dma_0/m_axi_s2mm_aclk
        trigger/ap_clk rst_ps7_fclk0/slowest_sync_clk
    } {
        connect_bd_net $clk [get_bd_pins $pin]
    }
    connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst_ps7_fclk0/ext_reset_in]
    connect_bd_net [get_bd_pins rst_ps7_fclk0/interconnect_aresetn] [get_bd_pins ps7_axi_periph/ARESETN]
    connect_bd_net [get_bd_pins rst_ps7_fclk0/interconnect_aresetn] [get_bd_pins axi_mem_intercon/ARESETN]
    set aresetn [get_bd_pins rst_ps7_fclk0/peripheral_aresetn]
    foreach pin {
        ps7_axi_periph/S00_ARESETN ps7_axi_periph/M00_ARESETN ps7_axi_periph/M01_ARESETN
        ps7_axi_periph/M02_ARESETN probe/aresetn
        axi_mem_intercon/S00_ARESETN axi_mem_intercon/S01_ARESETN axi_mem_intercon/M00_ARESETN
        axi_dma_0/axi_resetn trigger/ap_rst_n
    } {
        connect_bd_net $aresetn [get_bd_pins $pin]
    }

    assign_bd_address -offset 0x43C10000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] \
        [get_bd_addr_segs probe/s_axi/*]
    assign_bd_address
    set_property offset 0x40400000 [get_bd_addr_segs {ps7/Data/SEG_axi_dma_0_Reg}]
    set_property range 64K [get_bd_addr_segs {ps7/Data/SEG_axi_dma_0_Reg}]
    set ip_seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data] -filter {NAME =~ "*trigger*"}]
    set_property offset 0x43C00000 $ip_seg
    set_property range 64K $ip_seg
    regenerate_bd_layout
    validate_bd_design
    save_bd_design

    foreach name {PCW_IOPLL_CTRL_FBDIV PCW_FCLK0_PERIPHERAL_DIVISOR0 PCW_FCLK0_PERIPHERAL_DIVISOR1
                  PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ PCW_S_AXI_HP0_DATA_WIDTH} {
        puts "PS7 $name = [get_property CONFIG.$name $ps]"
    }
    foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]] {
        puts "ADDR [get_property NAME $seg] [get_property OFFSET $seg] [get_property RANGE $seg]"
    }
    set bd_file [get_files $bd_name.bd]
    set_property synth_checkpoint_mode None $bd_file
    generate_target all $bd_file
    add_files -norecurse [make_wrapper -files $bd_file -top]
    set_property top ${bd_name}_wrapper [current_fileset]
    update_compile_order -fileset sources_1
    close_project
}

proc report_value {text pattern} {
    if {[regexp -line $pattern $text -> used pct]} {
        return [list $used $pct]
    }
    return [list "" ""]
}

proc implement {root work out reports tag bd_name steps} {
    open_project [file join $work ol.xpr]
    set impl [get_runs impl_1]
    if {"explore" in $steps} {
        set_property strategy Performance_ExplorePostRoutePhysOpt $impl
        set tag ${tag}_explore
    } else {
        set_property strategy {Vivado Implementation Defaults} $impl
    }
    set synth [get_runs synth_1]
    if {[get_property PROGRESS $synth] ne "100%" || [get_property NEEDS_REFRESH $synth]} {
        reset_run $synth
        launch_runs $synth -jobs 1
        wait_on_run $synth
    }
    puts "SYNTH [get_property STATUS $synth]"
    reset_run $impl
    launch_runs impl_1 -to_step write_bitstream -jobs 1
    wait_on_run impl_1
    puts "IMPL [get_property STATUS $impl]"
    open_run impl_1
    file mkdir $out
    file mkdir $reports
    report_timing_summary -max_paths 10 -file [file join $reports ${tag}_timing.rpt]
    report_utilization -file [file join $reports ${tag}_utilization.rpt]
    report_utilization -hierarchical -hierarchical_depth 2 -file [file join $reports ${tag}_utilization_hier.rpt]
    set util [report_utilization -return_string]
    set setup [get_timing_paths -max_paths 1 -nworst 1 -setup]
    set hold [get_timing_paths -max_paths 1 -nworst 1 -hold]
    set tns [get_property STATS.TNS $impl]
    set row [list $tag [get_property SLACK $setup] $tns [get_property SLACK $hold]]
    foreach pattern {{^\|\s*Slice LUTs\*?\s*\|\s*(\d+)\s*\|.*\|\s*([\d.]+)\s*\|$}
                     {^\|\s*Slice Registers\*?\s*\|\s*(\d+)\s*\|.*\|\s*([\d.]+)\s*\|$}
                     {^\|\s*DSPs\s*\|\s*(\d+)\s*\|.*\|\s*([\d.]+)\s*\|$}
                     {^\|\s*Block RAM Tile\s*\|\s*([\d.]+)\s*\|.*\|\s*([\d.]+)\s*\|$}} {
        set row [concat $row [report_value $util $pattern]]
    }
    set fh [open [file join $reports ${tag}_summary.csv] w]
    puts $fh "point,wns_ns,tns_ns,whs_ns,lut,lut_pct,ff,ff_pct,dsp,dsp_pct,bram_tiles,bram_pct"
    puts $fh [join $row ,]
    close $fh
    puts "SUMMARY [join $row ,]"
    set impl_dir [get_property DIRECTORY $impl]
    file copy -force [file join $impl_dir ${bd_name}_wrapper.bit] [file join $out anomaly_trigger.bit]
    file copy -force [file join $work ol.gen sources_1 bd $bd_name hw_handoff $bd_name.hwh] \
        [file join $out anomaly_trigger.hwh]
    close_project
}

cd [file dirname $work]
if {"bd" in $steps} {
    build_bd $root $work $ip_zip $bd_name $mhz
}
if {"impl" in $steps} {
    implement $root $work $out $reports $tag $bd_name $steps
}
if {"overlay" in $steps} {
    file mkdir $dest
    foreach name {anomaly_trigger.bit anomaly_trigger.hwh} {
        file copy -force [file join $out $name] [file join $dest $name]
    }
}
exit
