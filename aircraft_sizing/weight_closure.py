"""Relaxed mass closure, separate from physical validation or global existence.

F(m)=empty(m)+payload+loaded_propellant(m) [kg];
m_next=m+alpha*(F(m)-m).

Stop on abs(F(m)-m)/m <= tolerance, not on the relaxed step.
No global convergence/uniqueness claim is made.
Failed evaluations discard partial data.
"""
from dataclasses import dataclass
from math import isfinite

from aircraft_sizing.sizing_inputs import Sizing
from aerodynamics.wing_geometry import (
    WingGeometry,
    wing_geometry,
)
from aerodynamics.aircraft_drag import (
    DragResult,
    atmosphere_at,
    aerodynamic_performance,
)
from flight_performance.mass_properties import (
    MissionResult,
    fly_mission,
    MissionNumericalError,
    MissionInfeasibleError,
)
from aircraft_sizing.component_mass import (
    ComponentAssumptions,
    EmptyMassResult,
    estimate_empty_mass,
)
from aircraft_sizing.sizing_constraints import (
    ConstraintResult,
    ConstraintStatus,
    evaluate_constraints,
)


@dataclass(frozen=True)
class IterationResult:
    iteration: int
    trial_mass_kg: float
    calculated_mass_kg: float
    residual_kg: float
    relative_residual: float


@dataclass(frozen=True)
class SizingResult:
    converged: bool
    feasible: bool | None
    status: str
    takeoff_mass_kg: float
    payload_mass_kg: float
    mission: MissionResult | None
    geometry: WingGeometry | None
    aero: DragResult | None
    empty: EmptyMassResult | None
    constraints: tuple[ConstraintResult, ...]
    history: tuple[IterationResult, ...]
    message: str
    modeled_constraints_passed: bool | None


def solve_weight_closure(
    sizing: Sizing,
    *,
    component_assumptions: ComponentAssumptions | None = None,
) -> SizingResult:
    """Invalid static inputs raise ValueError/TypeError.

    Trial failures return structured results.

    feasible=False means a closed design fails a represented check.
    None means missing evidence or no closure.
    modeled_constraints_passed reports computed checks only,
    never full physical validation.
    """
    if not isinstance(sizing, Sizing):
        raise TypeError("sizing must be Sizing.")

    if sizing.solver.tolerance >= 1:
        raise ValueError(
            "Relative mass tolerance must be less than one."
        )

    if sizing.structure.limit_load_factor < 1:
        raise ValueError(
            "Aircraft limit_load_factor must be at least one."
        )

    if (
        component_assumptions is not None
        and not isinstance(
            component_assumptions, ComponentAssumptions
        )
    ):
        raise TypeError(
            "component_assumptions must be "
            "ComponentAssumptions or None."
        )

    inputs = sizing.mission

    # Validate static domains first; later ValueErrors arise
    # during trial arithmetic.
    for altitude in (
        inputs.cruise_altitude_m,
        inputs.takeoff_altitude_m,
        inputs.landing_altitude_m,
    ):
        if altitude is not None:
            atmosphere_at(altitude)

    atm = atmosphere_at(inputs.cruise_altitude_m)
    mass = sizing.solver.initial_mass_kg

    history: list[IterationResult] = []
    geometry = aero = mission = empty = None
    checks: tuple[ConstraintResult, ...] = ()

    def failure(
        status: str,
        message: str,
    ) -> SizingResult:
        return SizingResult(
            False,
            None,
            status,
            mass,
            inputs.payload_kg,
            None,
            None,
            None,
            None,
            (),
            tuple(history),
            message,
            None,
        )

    try:
        for iteration in range(
            1, sizing.solver.max_iter + 1
        ):
            geometry = wing_geometry(
                sizing.wing,
                mass,
                atm.gravity_m_s2,
            )
            aero = aerodynamic_performance(
                mass,
                inputs.cruise_speed_m_s,
                geometry,
                sizing.aero,
                atm,
            )
            mission = fly_mission(
                mass, sizing, geometry
            )
            empty = estimate_empty_mass(
                mass,
                sizing,
                geometry,
                mission.total_propellant_kg,
                assumptions=component_assumptions,
            )

            calculated = (
                empty.empty_mass_kg
                + inputs.payload_kg
                + mission.total_propellant_kg
            )

            if not isfinite(calculated) or calculated <= 0:
                raise ArithmeticError(
                    "Nonfinite or nonpositive "
                    "required takeoff mass."
                )

            residual = calculated - mass
            relative = abs(residual) / mass

            history.append(
                IterationResult(
                    iteration,
                    mass,
                    calculated,
                    residual,
                    relative,
                )
            )
            converged = (
                relative <= sizing.solver.tolerance
            )

            checks = evaluate_constraints(
                sizing,
                mass,
                geometry,
                aero,
                mission,
                empty,
                relative,
                converged,
            )

            if converged:
                failed = any(
                    c.status is ConstraintStatus.FAIL
                    for c in checks
                )
                missing = any(
                    c.status is ConstraintStatus.UNAVAILABLE
                    for c in checks
                )

                feasible = (
                    False if failed
                    else None if missing
                    else True
                )
                status = (
                    "converged_infeasible" if failed
                    else "converged_unverified" if missing
                    else "feasible"
                )

                return SizingResult(
                    True,
                    feasible,
                    status,
                    mass,
                    inputs.payload_kg,
                    mission,
                    geometry,
                    aero,
                    empty,
                    checks,
                    tuple(history),
                    "Mass balance converged; computed checks "
                    "and missing validation are separate.",
                    not failed,
                )

            if iteration < sizing.solver.max_iter:
                next_mass = (
                    mass
                    + sizing.solver.relaxation * residual
                )

                if (
                    not isfinite(next_mass)
                    or next_mass <= 0
                ):
                    raise ArithmeticError(
                        "Iteration produced an invalid trial mass."
                    )

                mass = next_mass

    except NotImplementedError as exc:
        return failure(
            "unsupported_model", str(exc)
        )

    except MissionInfeasibleError as exc:
        return failure(
            "infeasible_trial",
            f"Trial mission exhaustion: {exc} "
            "This is not proof that every "
            "takeoff mass is infeasible.",
        )

    except (
        MissionNumericalError,
        ArithmeticError,
        ValueError,
    ) as exc:
        return failure(
            "numerical_failure",
            f"Trial calculation failed: {exc}",
        )

    return SizingResult(
        False,
        None,
        "numerical_failure",
        mass,
        inputs.payload_kg,
        mission,
        geometry,
        aero,
        empty,
        checks,
        tuple(history),
        "Maximum iterations exhausted; these are "
        "trial values, not a closed design.",
        None,
    )