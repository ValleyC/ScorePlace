global_placement -density @DENSITY@
detailed_placement
clock_tree_synthesis
detailed_placement
set_propagated_clock [all_clocks]
global_route -verbose -allow_congestion
