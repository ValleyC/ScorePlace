# OpenRCX can escape bus brackets even when the flat database stores bare brackets.
proc scoreplace_has_name {block name} {
    return [expr {[$block findInst $name] ne "NULL" || [$block findNet $name] ne "NULL"
                  || [$block findBTerm $name] ne "NULL"}]
}

proc scoreplace_flat_spef {path block} {
    # Edit only the header and name map of the newly extracted file. Retain the
    # original byte offsets so the RC section can stay on disk untouched.
    set mapped 0
    set divider_found 0
    set fp [open $path r+]
    try {
        fconfigure $fp -translation binary
        while {[gets $fp line] >= 0} {
            if {!$mapped} {
                if {[regexp -indices {^\*DIVIDER\s+(\S)} $line -> divider]} {
                    set next [tell $fp]
                    seek $fp [expr {$next - [string length $line] - 1 + [lindex $divider 0]}]
                    puts -nonewline $fp "|"
                    seek $fp $next
                    set divider_found 1
                }
                if {[string trim $line] eq "*NAME_MAP"} {set mapped 1}
                if {[regexp {^\*(PORTS|D_NET)\M} $line]} {break}
                continue
            }
            if {[regexp {^\*[A-Za-z]} $line]} {break}
            if {![regexp {^\*\d+\s+(\S+)} $line -> name]} {continue}
            if {[string first "|" $name] >= 0} {error "SPEF name contains the flat divider: $name"}
            if {[string first {\[} $name] < 0 && [string first {\]} $name] < 0} {continue}
            regsub -all {\\([^\\\[\]])} $name {\1} stored
            if {[scoreplace_has_name $block $stored]} {continue}
            set brackets [list {\[} {[} {\]} {]}]
            if {![scoreplace_has_name $block [string map $brackets $stored]]} {continue}
            set bare [string map $brackets $name]
            set next [tell $fp]
            seek $fp [expr {$next - [string length $line] - 1 + [string first $name $line]}]
            puts -nonewline $fp [format %-*s [string length $name] $bare]
            seek $fp $next
        }
    } finally {
        close $fp
    }
    if {!$divider_found} {error "Missing SPEF divider in $path"}
}

proc scoreplace_read_spef {path} {
    set block [ord::get_db_block]
    set previous $::hierarchy_separator
    if {![llength [$block getModInsts]]} {
        scoreplace_flat_spef $path $block
        set_hierarchy_separator |
    }
    try {
        tee -variable messages [list read_spef $path]
        if {[regexp -nocase {not found|not connected to net|no name map entry} $messages]} {
            error "SPEF names could not be matched to the routed design"
        }
    } finally {
        set_hierarchy_separator $previous
    }
}

# ChiPBench leaves unused ports and cell outputs in the netlist. These need
# no wire model. A missing annotation on a connected signal is different.
proc scoreplace_check_annotation {path block} {
    set fp [open $path r]
    try {
        if {![regexp {^Found (\d+) unannotated drivers} [gets $fp] -> total]} {
            error "Missing parasitic annotation summary in $path"
        }
        for {set i 0} {$i < $total} {incr i} {
            set pin [string trim [gets $fp]]
            set term [$block findBTerm $pin]
            if {$term eq "NULL"} {
                set split [string last / $pin]
                set inst [$block findInst [string range $pin 0 $split-1]]
                if {$inst ne "NULL"} {set term [$inst findITerm [string range $pin $split+1 end]]}
            }
            if {$term eq "NULL"} {error "Unknown unannotated driver: $pin"}
            set net [$term getNet]
            if {$net eq "NULL" || [$net getSigType] in {POWER GROUND}} {continue}
            if {[llength [$net getITerms]] + [llength [$net getBTerms]] > 1} {
                error "Missing SPEF annotation on connected driver: $pin"
            }
        }
        if {![regexp {^Found 0 partially unannotated drivers} [gets $fp]]} {
            error "Incomplete SPEF annotation in $path"
        }
        puts "SCOREPLACE_ANNOTATION unannotated $total connected 0 partial 0"
    } finally {
        close $fp
    }
}

proc scoreplace_annotate {path} {
    scoreplace_read_spef $path
    if {[llength [info commands scoreplace_clock]]} {scoreplace_clock}
    report_parasitic_annotation -report_unannotated > annotation.rpt
    if {[info exists ::rcx_rules]} {scoreplace_check_annotation annotation.rpt [ord::get_db_block]}
}
