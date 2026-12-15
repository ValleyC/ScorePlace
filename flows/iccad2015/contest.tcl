# The released clock network already has local clock buffers.
set_routing_layers -signal metal1-metal9 -clock metal1-metal9
set tech [ord::get_db_tech]
set k 0
foreach min_width {100 100 100 100 200 200 200 400 400} {
    incr k
    set layer [$tech findLayer metal$k]
    $layer setMinWidth $min_width
    $layer setWrongWayMinWidth $min_width
    set_layer_rc -layer metal$k -resistance 0.002535 -capacitance 0.16
    if {$k < 9} {set_layer_rc -via via$k -resistance 0.000001}
}
set_wire_rc -signal -layer metal3
set_wire_rc -clock -layer metal3
set detail_options {-droute_end_iter 64 -no_pin_access}
set extraction_options {-lef_rc -version 2.0 -max_res 0}

# Idealize only the contest clock root. Local buffer and downstream wire delays propagate.
proc scoreplace_clock {} {
    set_propagated_clock [all_clocks]
    set pins [get_pins -of_objects [get_nets iccad_clk]]
    foreach p $pins {
        if {![regexp {^lcb[0-9]+/a$} [get_full_name $p]]} {
            error "Unexpected contest clock sink [get_full_name $p]"
        }
    }
    set_assigned_transition 0.0 $pins
    set port [lindex [sta::get_port_pins_error root [get_ports iccad_clk]] 0]
    set it [[lindex [$port vertices] 0] out_edge_iterator]
    array set keys {}
    set scene [sta::parse_scene keys]
    while {[$it has_next]} {
        set edge [$it next]
        foreach arc [$edge timing_arcs] {
            sta::set_arc_delay $edge $arc $scene min_max 0.0
        }
    }
    $it finish
}
