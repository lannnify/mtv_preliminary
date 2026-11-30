"""Illustrative body and two 550 kg packages, checked against the current mission."""
from aerodynamics.fuselage_geometry import Box, Fuselage, FuselageStation
from aircraft_sizing.payload_layout import PayloadBay, PayloadItem, PayloadLayout
from main import baseline_sizing

body = Fuselage(
    "illustrative cargo body",
    (
        FuselageStation(0, 0, 0),
        FuselageStation(2, 4, 3),
        FuselageStation(8, 4, 3),
        FuselageStation(10, 0, 0),
    ),
    exponent=4,
)

bay = PayloadBay(
    "cargo",
    Box((5, 0, 0), (6, 2.2, 2)),
    max_payload_kg=1100,
)

layout = PayloadLayout(
    bays=(bay,),
    items=(
        PayloadItem.uniform_box(
            "forward package", 550, "cargo",
            Box((3.2, 0, 0), (2, 1.8, 1.6)),
            clearance_m=.1,
        ),
        PayloadItem.uniform_box(
            "aft package", 550, "cargo",
            Box((6.8, 0, 0), (2, 1.8, 1.6)),
            clearance_m=.1,
        ),
    ),
)

report = layout.check(body, mission=baseline_sizing().mission)

print(body.properties())
print(report)

if not report.passes:
    raise ValueError("; ".join(report.issues))