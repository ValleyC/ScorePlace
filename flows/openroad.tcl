# Per-design setup loads the floorplan, libraries, constraints and routing RC.
set scoreplace_run [pwd]
set detail_options {}
source [file join $::env(SCOREPLACE_DESIGN) setup.tcl]
cd $scoreplace_run
set block [ord::get_db_block]
set units [$block getDbUnitsPerMicron]
set fixed_macros {}
set fp [open locations.tsv r]
while {[gets $fp line] >= 0} {
    lassign [split $line "\t"] name x y
    set inst [$block findInst $name]
    if {$inst eq "NULL"} {error "Unknown macro $name"}
    set left [expr {round($units * $x)}]
    set bottom [expr {round($units * $y)}]
    $inst setPlacementStatus PLACED
    $inst setLocation $left $bottom
    $inst setPlacementStatus FIRM
    lappend fixed_macros [list $name $left $bottom]
}
close $fp

puts "SCOREPLACE_PLACEMENT"
if {[file exists [file join $::env(SCOREPLACE_DESIGN) route.tcl]]} {
    source [file join $::env(SCOREPLACE_DESIGN) route.tcl]
    cd $scoreplace_run
} else {
    global_placement
    detailed_placement
    clock_tree_synthesis
    detailed_placement
    set_propagated_clock [all_clocks]
    global_route -verbose -allow_congestion
}
check_placement -verbose
puts "SCOREPLACE_GRT"
if {$::env(SCOREPLACE_STAGE) eq "post_route"} {
    detailed_route -output_drc drc.rpt {*}$detail_options
    if {![design_is_routed] || [drt::detailed_route_num_drvs] != 0} {
        error "Detailed routing left unrouted nets or design-rule violations"
    }
    puts "SCOREPLACE_WIRES"
    report_wire_length -detailed_route -summary
    puts "SCOREPLACE_EXTRACTION"
    if {[info exists extraction_options]} {
        extract_parasitics {*}$extraction_options
    } else {
        define_process_corner -ext_model_index 0 X
        extract_parasitics -ext_model_file $rcx_rules
    }
    write_spef routed.spef
    if {[info exists ::env(SCOREPLACE_SAVE_DB)] && $::env(SCOREPLACE_SAVE_DB)} {
        write_db routed.odb
    }
    source [file join [file dirname [info script]] spef.tcl]
    scoreplace_annotate routed.spef
    report_design_area
    report_power
} else {
    estimate_parasitics -global_routing
    if {[llength [info commands scoreplace_clock]]} {scoreplace_clock}
    set count [sta::endpoint_violation_count max]
    report_checks -path_delay max -slack_max 0 -group_path_count [expr {max(50000, $count + 1)}] \
        -endpoint_path_count 1 -format full -fields {input_pin net} -digits 10 -no_line_splits > paths.rpt
    puts "SCOREPLACE_ENDPOINTS $count"
}

foreach item $fixed_macros {
    lassign $item name x y
    set inst [$block findInst $name]
    set rect [$inst getBBox]
    if {[$rect xMin] != $x || [$rect yMin] != $y || [$inst getPlacementStatus] ni {FIRM LOCKED}} {
        error "Macro changed during evaluation: $name"
    }
}
puts "SCOREPLACE_SETUP $::env(SCOREPLACE_STAGE)"
report_units
report_worst_slack -max -digits 8
report_tns -max -digits 8
if {$::env(SCOREPLACE_STAGE) eq "post_route"} {
    puts "SCOREPLACE_ENDPOINTS [sta::endpoint_violation_count max]"
}
puts "SCOREPLACE_DONE"
