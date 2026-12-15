"""Nine-layer routing model for the 2000 DBU/µm ICCAD2015 placement benchmarks."""

# Nominal width, pitch, minimum spacing and area in micrometer units.
METALS = [
    (0.065, 0.19, 0.05, 0.008),
    (0.07, 0.19, 0.05, 0.01),
    (0.07, 0.19, 0.05, 0.01),
    (0.14, 0.285, 0.05, 0.01),
    (0.14, 0.285, 0.10, 0.039),
    (0.14, 0.285, 0.10, 0.039),
    (0.10, 0.95, 0.10, 0.039),
    (0.20, 0.84, 0.20, 0.128),
    (0.20, 1.71, 0.20, 0.128),
]
# Cut spacing and half dimensions of the lower metal, cut and upper metal.
VIAS = [
    (0.082, (0.039, 0.025), 0.025, (0.025, 0.055)),
    (0.082, (0.025, 0.041), 0.025, (0.055, 0.025)),
    (0.082, (0.041, 0.025), 0.025, (0.025, 0.055)),
    (0.12, (0.05, 0.089), 0.05, (0.089, 0.05)),
    (0.12, (0.089, 0.05), 0.05, (0.05, 0.089)),
    (0.12, (0.05, 0.089), 0.05, (0.089, 0.05)),
    (0.214, (0.088, 0.075), 0.075, (0.1, 0.115)),
    (0.214, (0.1, 0.1), 0.075, (0.115, 0.1)),
]


def routing_lef():
    lef = """VERSION 5.7 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
 DATABASE MICRONS 2000 ;
END UNITS
MANUFACTURINGGRID 0.0005 ;
SITE core
 CLASS CORE ;
 SIZE 0.19 BY 1.71 ;
 SYMMETRY X Y ;
END core
"""
    for i, (width, pitch, space, area) in enumerate(METALS, 1):
        direction = "HORIZONTAL" if i % 2 else "VERTICAL"
        lef += f"""LAYER metal{i}
 TYPE ROUTING ;
 DIRECTION {direction} ;
 PITCH {pitch} ;
 WIDTH {width} ;
 SPACING {space} ;
 AREA {area} ;
 RESISTANCE RPERSQ {2.535 * width:.8f} ;
 CAPACITANCE CPERSQDIST {0.00016 / width:.10f} ;
END metal{i}
"""
        if i < len(METALS):
            spacing, _, cut, _ = VIAS[i - 1]
            lef += f"""LAYER via{i}
 TYPE CUT ;
 SPACING {spacing} ;
 WIDTH {2 * cut} ;
 RESISTANCE 0.001 ;
END via{i}
"""
    for i, (_, lower, c, upper) in enumerate(VIAS, 1):
        lef += f"VIA V{i}_{i + 1} DEFAULT\n"
        for layer, (x, y) in [(f"metal{i}", lower), (f"via{i}", (c, c)), (f"metal{i + 1}", upper)]:
            lef += f" LAYER {layer} ;\n RECT -{x} -{y} {x} {y} ;\n"
        lef += f"END V{i}_{i + 1}\n"
    return lef + "END LIBRARY\n"
