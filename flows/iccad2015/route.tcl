global_placement -density 0.79 -force_center_initial_place -initial_place_max_iter 6 -overflow 0.12
detailed_placement -max_displacement {500 500}
if {$::env(SCOREPLACE_STAGE) eq "post_route"} {pin_access -verbose 1}
global_route -congestion_iterations 40 -critical_nets_percentage 0 -verbose -allow_congestion
