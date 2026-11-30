"""Explicit transition force snapshot and separate hover-equivalent budget.

The mission's single transition_hover_s is a total equivalent duration, split
equally outbound/inbound by the mission accountant. It does not define a path,
CL(t), acceleration, altitude change, vectoring limits or attitude history.
Thus that budget alone cannot establish transition feasibility.
"""
from dataclasses import dataclass
from math import pi, cos, radians, isfinite

from aircraft_sizing.sizing_inputs import (
    Aerodynamics,
    RocketCruise,
    RocketPropulsion,
    _positive,
)
from propulsion.rocket_vtol import hover_segment, VTOLResult
from propulsion.methalox_plant import evaluate_rocket


@dataclass(frozen=True)
class TransitionPoint:
    lift_n: float
    drag_n: float
    vertical_thrust_n: float
    forward_thrust_n: float
    propellant_flow_kg_s: float
    feasible: bool


def transition_point(
    mass_kg: float,
    velocity_m_s: float,
    acceleration_m_s2: float,
    cl: float,
    geometry,
    aero: Aerodynamics,
    atmosphere,
    vtol: RocketPropulsion,
    cruise: RocketCruise,
    vtol_rated_thrust_n: float,
    *,
    cruise_engine_on: bool = True,
) -> TransitionPoint:
    """Level accelerating snapshot for independent, balanced-cant banks.

    User supplies V, ax and CL; no trajectory inferred. L=q*S*CL,
    D=q*S*(CD0+CL²/(pi*AR*e)); Tz=max(0,mg-L), Tx=m*ax+D.
    Ax>=0 and CL<=CLmax; excess lift is rejected for this level model.

    cruise_engine_on is an explicit instantaneous bank state, not a validated
    shutdown/relight schedule. An ON bank must respect minimum throttle even
    at zero demand. An OFF bank supplies no forward thrust or propellant flow.
    """
    _positive("mass_kg", mass_kg)

    if not isinstance(cruise_engine_on, bool):
        raise ValueError("cruise_engine_on must be bool.")

    for name, value in (
        ("velocity_m_s", velocity_m_s),
        ("acceleration_m_s2", acceleration_m_s2),
        ("cl", cl),
    ):
        _positive(name, value, allow_zero=True)

    q_area = (
        0.5
        * atmosphere.density_kg_m3
        * velocity_m_s**2
        * geometry.area_m2
    )
    lift = q_area * cl
    weight = mass_kg * atmosphere.gravity_m_s2

    if cl > aero.cl_max_clean or lift > weight * (1 + 1e-12):
        raise ValueError(
            "CL exceeds maximum or lift exceeds level-flight weight."
        )

    drag = q_area * (
        aero.cd0_clean
        + cl**2
        / (pi * geometry.aspect_ratio * aero.oswald_efficiency)
    )
    vertical = max(0.0, weight - lift)
    forward = mass_kg * acceleration_m_s2 + drag

    if not all(
        isfinite(x) for x in (lift, drag, vertical, forward)
    ):
        raise ArithmeticError(
            "Transition forces are outside the numerical range."
        )

    vz = evaluate_rocket(
        vertical / cos(radians(vtol.thrust_cant_angle_deg)),
        vtol_rated_thrust_n,
        vtol.spec_imp_s,
        vtol.oxidizer_to_fuel_ratio,
        vtol.thrust_availability_fraction,
    )

    if cruise_engine_on:
        cx = evaluate_rocket(
            forward,
            cruise.engine_count * cruise.rated_thrust_n,
            cruise.spec_imp_s,
            cruise.oxidizer_to_fuel_ratio,
            cruise.thrust_availability_fraction,
            cruise.min_throttle_fraction,
        )
        cruise_flow = cx.propellant_flow_kg_s
        cruise_feasible = cx.feasible
    else:
        cruise_flow = 0.0
        cruise_feasible = forward == 0.0

    return TransitionPoint(
        lift,
        drag,
        vertical,
        forward,
        vz.propellant_flow_kg_s + cruise_flow,
        vz.feasible and cruise_feasible,
    )


def transition_budget(
    initial_mass_kg: float,
    equivalent_time_s: float,
    gravity_m_s2: float,
    config: RocketPropulsion,
    total_rated_thrust_n: float,
) -> VTOLResult:
    """Vertical hover-equivalent allowance only; forward impulse not predicted."""
    return hover_segment(
        initial_mass_kg,
        equivalent_time_s,
        gravity_m_s2,
        config,
        total_rated_thrust_n,
    )