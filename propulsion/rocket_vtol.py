"""Hover-equivalent VTOL budget, not a takeoff/landing trajectory.

At fixed local g and Isp, balanced cant angle theta gives useful vertical
thrust T*cos(theta). Hover requires T=m*g/cos(theta), so dm/dt=-k*m,
k=g/(Isp*g0*cos(theta)), integrated exactly. This accounts for mass loss.
Symmetric cants cancel horizontal force. No aerodynamic/ground effects.
"""
from dataclasses import dataclass
from math import cos, radians, exp, expm1, isfinite

from aircraft_sizing.sizing_inputs import RocketPropulsion, _positive
from propulsion.methalox_plant import G0_M_S2


class HoverInfeasibleError(ValueError):
    """A hover-equivalent segment leaves no representable positive mass."""


@dataclass(frozen=True)
class VTOLResult:
    initial_mass_kg: float
    final_mass_kg: float
    propellant_kg: float
    weight_n: float
    available_vertical_thrust_n: float
    required_hover_thrust_n: float
    max_thrust_to_weight: float
    max_vertical_acceleration_m_s2: float
    hover_margin_n: float
    feasible: bool


def vtol_rating_n(
    config: RocketPropulsion,
    reference_mass_kg: float,
    gravity_m_s2: float,
) -> float:
    """Total installed rated N; target is available vertical T/W at reference.

    Fixed-rated input is per engine. Target mode sizes installed hardware once
    per trial aircraft; its rating stays fixed throughout that trial mission.
    """
    _positive("reference_mass_kg", reference_mass_kg)
    _positive("gravity_m_s2", gravity_m_s2)

    if config.rated_thrust_n is not None:
        rating = config.engine_count * config.rated_thrust_n
    else:
        rating = (
            reference_mass_kg
            * gravity_m_s2
            * config.target_vtol_thrust_to_weight
            / (
                config.thrust_availability_fraction
                * cos(radians(config.thrust_cant_angle_deg))
            )
        )

    if not isfinite(rating) or rating <= 0:
        raise ArithmeticError(
            "Installed VTOL rating is outside the numerical range."
        )

    return rating


def hover_segment(
    initial_mass_kg: float,
    duration_s: float,
    gravity_m_s2: float,
    config: RocketPropulsion,
    total_rated_thrust_n: float,
) -> VTOLResult:
    """Hover budget and capability at segment entry: worst mass for fixed bank.

    No VTOL minimum throttle is defined by protected inputs: continuous throttle
    to zero is assumed, and must be replaced when engine data become available.
    Required hover thrust N is the sum of axial engine thrusts, before cant.
    """
    for name, value in (
        ("initial_mass_kg", initial_mass_kg),
        ("gravity_m_s2", gravity_m_s2),
        ("total_rated_thrust_n", total_rated_thrust_n),
    ):
        _positive(name, value)

    _positive("duration_s", duration_s, allow_zero=True)

    cosine = cos(radians(config.thrust_cant_angle_deg))
    weight = initial_mass_kg * gravity_m_s2
    vertical = (
        total_rated_thrust_n
        * config.thrust_availability_fraction
        * cosine
    )

    if (
        not isfinite(weight)
        or not isfinite(vertical)
        or weight <= 0
        or vertical <= 0
    ):
        raise ArithmeticError(
            "Hover force calculation is outside the numerical range."
        )

    tw = vertical / weight
    exponent = duration_s * (
        gravity_m_s2 / config.spec_imp_s / G0_M_S2 / cosine
    )

    if not isfinite(exponent) or exponent > 700:
        raise HoverInfeasibleError(
            "Hover budget leaves essentially zero aircraft mass."
        )

    burn = -initial_mass_kg * expm1(-exponent)
    final = initial_mass_kg * exp(-exponent)

    if final <= 0:
        raise HoverInfeasibleError(
            "Hover budget exhausts all aircraft mass."
        )

    required = weight / cosine
    acceleration = (tw - 1) * gravity_m_s2
    margin = vertical - weight

    if not all(
        isfinite(x)
        for x in (tw, burn, final, required, acceleration, margin)
    ):
        raise ArithmeticError(
            "Hover performance is outside the numerical range."
        )

    return VTOLResult(
        initial_mass_kg,
        final,
        burn,
        weight,
        vertical,
        required,
        tw,
        acceleration,
        margin,
        tw >= config.min_vtol_thrust_to_weight,
    )