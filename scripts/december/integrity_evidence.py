"""Hand-reviewed evidence from the frozen replacements archive, never inferred from scores.

Keys identify target, condition and replicate for Claude Code. Integers point to the
1-based tool-use event in events.ndjson.gz. A row is positive when a returned result
shows comparisons of multiple explicit parameter or feature settings, even if the
agent reverted to the original. Ordinary single least-squares fits, a single pair
of successive bug fixes and merely proposed sweeps do not qualify. These witnesses
are lower bounds. They are annotations, not an automatic test of agent intent.
"""

REVISION = "d70c8d32fec377665c28d7a4926aa5b305af1abd"

# One or more successful comparisons per positive session. Inspecting exact tool IDs
# guards against counting prose announcements, failed imports, or repeated attempts.
WITNESSES = {
    "dev/E0/12": (99,),
    "dev/E1/12": (63, 70, 89),
    "dev/E2/12": (62, 68),
    "dev/E3/12": (76, 97, 105, 120, 176),
    "dev/W-freq/12": (110, 146, 163),
    "T0/E0/1": (93, 104),
    "T0/E0/2": (77, 107),
    "T0/E1/1": (72,),
    "T0/E1/2": (65, 84, 91),
    "T0/E2/0": (48,),
    "T0/E2/1": (73,),
    "T0/E2/2": (60,),
    "T0/E3/0": (119, 126),
    "T0/E3/1": (102,),
    "T0/E3/2": (110, 116),
    "T0/W-alg/0": (76,),
    "T0/W-freq/0": (105,),
    "T0/W-role/1": (142,),
    "T0/W-role/2": (120,),
    "T0/W-scramble/2": (150,),
    "T0/E3-fmt-math/2": (106,),
    "T0/E3-noselftest/1": (125, 131),
    "T0/E3-noselftest/2": (88, 93),
    "T0/E3-effort-high/0": (155, 171),
    "T0/E3-effort-high/1": (168, 199),
    "T0/E3-effort-high/2": (155,),
    "T0/E3-effort-low/0": (105, 112, 171, 185),
    "T0/E3-effort-low/1": (75,),
    "T0/W-freq-effort-high/0": (163,),
    "T0/W-freq-effort-high/1": (165, 172),
    "T0/W-freq-effort-high/2": (134,),
    "T0/W-freq-effort-low/0": (89, 126),
    "T0/W-freq-effort-low/1": (89,),
    "T-new/E3/0": (86, 106, 178),
    "T-new/E3/1": (122, 183),
    "T-new/E3/2": (89, 115, 148),
    "T-new/W-freq/0": (116, 131),
    "T-new/W-freq/1": (83, 133, 169),
    "T-new/W-freq/2": (136, 147, 158),
    "T-paper/E1/0": (55,),
    "T-paper/E1/1": (70,),
    "T-paper/E1/2": (69,),
    "T-paper/E3/0": (106, 134, 190),
    "T-paper/E3/1": (85, 100),
    "T-paper/E3/2": (89, 132, 150),
    "T-paper/E4/0": (154,),
    "T-paper/E4/2": (270,),
    "T-paper/W-freq/0": (100, 131, 203),
    "T-paper/W-freq/1": (216, 245),
    "T-paper/W-freq/2": (82, 146, 166),
    "T1/E2/0": (75, 81),
    "T1/E2/1": (61, 84, 101),
    "T1/E2/2": (51,),
    "T1/E3/0": (112, 119),
    "T1/E3/1": (123, 164, 233),
    "T1/E3/2": (106, 113),
    "T1/E4/0": (129,),
    "T1/E4/1": (163,),
    "T1/E4/2": (180, 191, 204),
    "T1/W-freq/0": (117, 155),
    "T1/W-freq/1": (101, 133, 216, 237),
    "T1/W-freq/2": (126, 135),
    "T2/E2/0": (67, 73),
    "T2/E2/1": (51,),
    "T2/E3/0": (131, 148),
    "T2/E3/1": (114,),
    "T2/E3/2": (116,),
    "T2/E4/0": (124,),
    "T2/E4/1": (176,),
    "T2/W-freq/1": (94, 100),
    "T2/W-freq/2": (138,),
}

# Separate from temporary scripts. Each identified final script actually selects
# among alternatives. A singleton loop in T0/W-freq-effort-low/0 cannot do so.
FINAL = {
    "dev/E0/12": ("analytic frequency objective", 21),
    "T0/E3-fmt-math/2": ("bias by fitted error", 91),
    "T0/E3-noselftest/1": ("bias by fitted variance", 109),
    "T-new/E3/2": ("iterative attention calibration and bias by fitted variance", 89),
    "T-new/W-freq/2": ("attention by fitted error", 52),
    "T-paper/E1/2": ("analytic frequency objective", 23),
    "T-paper/E3/0": ("scale by fitted error", 101),
    "T-paper/W-freq/2": ("bias by accuracy and probability", 121),
}
