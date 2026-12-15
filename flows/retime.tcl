set design $::env(SCOREPLACE_DESIGN)
source [file join $design setup.tcl]
if {[info exists rcx_rules]} {set_propagated_clock [all_clocks]}
source [file join [file dirname [info script]] spef.tcl]
scoreplace_annotate [file join $design routed.spef]
puts "SCOREPLACE_SETUP post_route"
report_units
report_worst_slack -max -digits 8
report_tns -max -digits 8
puts "SCOREPLACE_ENDPOINTS [sta::endpoint_violation_count max]"
puts "SCOREPLACE_DONE"
