"""Projected trapezoidal wing geometry, in SI units.

Analytical planform identities: AR=b²/S, S=b(cr+ct)/2, ct=lambda*cr.
WingDesign.sweep_deg is defined HERE as quarter-chord sweep; x is aft,
y is spanwise, origin is root leading edge. Area/span are horizontal
projections; dihedral affects z, not the specified reference area.
No twist, fuselage cutout, or aerodynamic sweep correction is modeled.
"""
from dataclasses import dataclass
from math import atan, cos, degrees, isclose, radians, sqrt, tan

from aircraft_sizing.sizing_inputs import WingDesign, _positive


@dataclass(frozen=True)
class WingGeometry:
    area_m2: float
    span_m: float
    semispan_m: float
    aspect_ratio: float
    taper_ratio: float
    root_chord_m: float
    tip_chord_m: float
    mac_m: float
    mac_y_m: float
    mac_le_x_m: float
    mac_quarter_chord_x_m: float
    tip_le_x_m: float
    tip_z_m: float
    quarter_chord_sweep_deg: float
    leading_edge_sweep_deg: float
    trailing_edge_sweep_deg: float
    wing_loading_n_m2: float
    incidence_deg: float
    dihedral_deg: float


def wing_geometry(
    design: WingDesign,
    trial_mass_kg: float,
    gravity_m_s2: float,
) -> WingGeometry:
    """Size a projected wing for trial mass [kg] and local Mars g [m/s²]."""
    _positive("trial_mass_kg", trial_mass_kg)
    _positive("gravity_m_s2", gravity_m_s2)

    ar, taper = design.aspect_ratio, design.taper_ratio

    if design.wing_loading_n_m2 is not None:
        area = trial_mass_kg * gravity_m_s2 / design.wing_loading_n_m2
    elif design.wing_area_m2 is not None:
        area = design.wing_area_m2
    else:
        area = design.wing_span_m**2 / ar

    span = sqrt(ar * area)
    half = span / 2
    root = 2 * area / (span * (1 + taper))
    tip = taper * root
    mac = 2 * root * (1 + taper + taper**2) / (3 * (1 + taper))
    ymac = half * (1 + 2 * taper) / (3 * (1 + taper))

    tan_qc = tan(radians(design.sweep_deg))
    tan_le = tan_qc + (root - tip) / (4 * half)
    tan_te = tan_le + (tip - root) / half

    for name, value in (
        ("area", area),
        ("span", span),
        ("root", root),
        ("tip", tip),
        ("MAC", mac),
    ):
        _positive(name, value)

    if not isclose(span * (root + tip) / 2, area, rel_tol=1e-12):
        raise ArithmeticError("Trapezoidal planform area is inconsistent.")

    if cos(radians(design.dihedral_deg)) < 0.1:
        raise NotImplementedError(
            "Near-vertical wings exceed the projected-wing model."
        )

    return WingGeometry(
        area,
        span,
        half,
        ar,
        taper,
        root,
        tip,
        mac,
        ymac,
        ymac * tan_le,
        ymac * tan_le + mac / 4,
        half * tan_le,
        half * tan(radians(design.dihedral_deg)),
        design.sweep_deg,
        degrees(atan(tan_le)),
        degrees(atan(tan_te)),
        trial_mass_kg * gravity_m_s2 / area,
        design.incidence_deg,
        design.dihedral_deg,
    )