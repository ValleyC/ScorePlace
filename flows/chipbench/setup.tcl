read_db [file join $::env(SCOREPLACE_DESIGN) floorplan.odb]
read_sdc {@SDC@}
source {@TECH@/setRC.tcl}
set_routing_layers -signal metal2-metal10 -clock metal4-metal10
set_global_routing_layer_adjustment metal2-metal3 0.5
set_global_routing_layer_adjustment metal4-metal10 0.25
set rcx_rules {@TECH@/rcx_patterns.rules}
