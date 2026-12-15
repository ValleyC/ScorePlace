read_def design.def
foreach inst [[ord::get_db_block] getInsts] {
    if {[$inst getPlacementStatus] ni {FIRM LOCKED} || [[$inst getMaster] isBlock]} {
        $inst setPlacementStatus UNPLACED
        $inst setOrient R0
    }
}
write_db floorplan.odb
