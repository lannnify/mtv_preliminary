"""Separate pass/fail, unavailable evidence and inactive constraints.

Margins are nonnegative on the permitted side. Numerical allowances carry
the same units as their margins. Mass closure uses exactly the solver
criterion, without an extra epsilon. Model-domain checks do not validate data.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from aircraft_sizing.sizing_inputs import (
    Sizing,
    _number,
    _positive,
)
from aerodynamics.wing_geometry import WingGeometry
from aerodynamics.aircraft_drag import (
    DragResult,
    atmosphere_at,
    aerodynamic_performance,
)

if TYPE_CHECKING:
    from flight_performance.mass_properties import MissionResult
    from aircraft_sizing.component_mass import EmptyMassResult


class ConstraintStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class ConstraintResult:
    name: str
    status: ConstraintStatus
    margin: float | None = None
    units: str = ""
    detail: str = ""
    numerical_allowance: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.status, ConstraintStatus):
            raise TypeError(
                "status must be ConstraintStatus."
            )

        _positive(
            "numerical_allowance",
            self.numerical_allowance,
            allow_zero=True,
        )

        if self.margin is not None:
            _number("margin", self.margin)

            if self.status not in (
                ConstraintStatus.PASS,
                ConstraintStatus.FAIL,
            ):
                raise ValueError(
                    "Unavailable/inactive checks cannot carry a margin."
                )

            expected = (
                self.margin >= -self.numerical_allowance
            )

            if expected != (
                self.status is ConstraintStatus.PASS
            ):
                raise ValueError(
                    "Status contradicts numerical margin."
                )

    @property
    def passed(self) -> bool | None:
        """Inspect status to distinguish unavailable from not applicable."""
        if self.status is ConstraintStatus.PASS:
            return True
        if self.status is ConstraintStatus.FAIL:
            return False
        return None


def evaluate_constraints(
    sizing: Sizing,
    mass_kg: float,
    geometry: WingGeometry,
    aero: DragResult,
    mission: MissionResult,
    empty: EmptyMassResult,
    relative_residual: float,
    converged: bool,
) -> tuple[ConstraintResult, ...]:
    """Check represented envelopes and preserve missing physical evidence."""
    checks: list[ConstraintResult] = []

    def check(
        name,
        margin,
        units="",
        detail="",
        allowance=0.0,
    ):
        status = (
            ConstraintStatus.PASS
            if margin >= -allowance
            else ConstraintStatus.FAIL
        )
        checks.append(
            ConstraintResult(
                name,
                status,
                margin,
                units,
                detail,
                allowance,
            )
        )

    def missing(name, detail):
        checks.append(
            ConstraintResult(
                name,
                ConstraintStatus.UNAVAILABLE,
                detail=detail,
            )
        )

    def inactive(
        name,
        detail="No applicable segment or no requested limit.",
    ):
        checks.append(
            ConstraintResult(
                name,
                ConstraintStatus.NOT_APPLICABLE,
                detail=detail,
            )
        )

    wing_active = (
        sizing.mission.cruise_range_m > 0
        or sizing.mission.loiter_time_s > 0
    )
    vertical_active = (
        sizing.mission.takeoff_hover_s
        + sizing.mission.landing_hover_s
        + sizing.mission.transition_hover_s
    ) > 0

    limits = sizing.constraints

    if wing_active:
        entry = aerodynamic_performance(
            mission.cruise_initial_mass_kg,
            sizing.mission.cruise_speed_m_s,
            geometry,
            sizing.aero,
            atmosphere_at(
                sizing.mission.cruise_altitude_m
            ),
        )
        check(
            "cruise_lift",
            sizing.aero.cl_max_clean - entry.cl,
            detail=(
                "Maximum CL at entry for fixed speed, "
                "altitude and wing."
            ),
        )

        if limits.min_cruise_to_stall_ratio is not None:
            check(
                "cruise_stall_ratio",
                sizing.mission.cruise_speed_m_s
                / entry.stall_speed_m_s
                - limits.min_cruise_to_stall_ratio,
            )
        else:
            inactive("cruise_stall_ratio")

        if limits.max_cruise_mach is None:
            inactive(
                "cruise_mach",
                "No explicit mission Mach limit.",
            )
        elif entry.mach is None:
            missing(
                "cruise_mach",
                "Protected Cp model cannot provide sound speed.",
            )
        else:
            check(
                "cruise_mach",
                limits.max_cruise_mach - entry.mach,
            )

        if limits.max_q_pa is not None:
            check(
                "dynamic_pressure",
                limits.max_q_pa - entry.q_pa,
                "Pa",
            )
        else:
            inactive("dynamic_pressure")

        if entry.mach is None or entry.mach > 0.7:
            missing(
                "polar_model_domain",
                "Outside assumed M<=0.7 domain or Mach unavailable.",
            )
        else:
            check(
                "polar_model_domain",
                0.7 - entry.mach,
                detail=(
                    "Assumed domain only; does not validate "
                    "CD0, e or CLmax."
                ),
            )

        missing(
            "aerodynamic_data_validation",
            "Prescribed coefficients lack supplied "
            "Re/Mach/full-aircraft validation evidence.",
        )

        check(
            "cruise_max_thrust",
            mission.min_cruise_thrust_margin_n,
            "N",
        )
        check(
            "cruise_min_throttle",
            mission.min_cruise_throttle_margin_n,
            "N",
        )
    else:
        for name in (
            "cruise_lift",
            "cruise_stall_ratio",
            "cruise_mach",
            "dynamic_pressure",
            "polar_model_domain",
            "aerodynamic_data_validation",
            "cruise_max_thrust",
            "cruise_min_throttle",
        ):
            inactive(name, "No cruise or loiter segment.")

    if vertical_active:
        check(
            "vtol_thrust_to_weight",
            mission.min_vtol_tw
            - sizing.rocket.min_vtol_thrust_to_weight,
        )
        check(
            "hover_thrust",
            mission.min_vtol_hover_margin_n,
            "N",
        )
        missing(
            "vtol_min_throttle",
            "Protected inputs do not define VTOL throttle limits.",
        )
        missing(
            "vertical_trajectory",
            "Equivalent times do not verify ascent "
            "or landing dynamics.",
        )
    else:
        for name in (
            "vtol_thrust_to_weight",
            "hover_thrust",
            "vtol_min_throttle",
            "vertical_trajectory",
        ):
            inactive(name, "No active vertical allowance.")

    if mission.transition_supported:
        inactive(
            "transition_trajectory",
            "No modeled change between vertical "
            "and wing-supported operation.",
        )
    else:
        missing(
            "transition_trajectory",
            "Equivalent budget does not verify "
            "acceleration/deceleration or climb.",
        )

    check(
        "structural_load_factor",
        sizing.structure.limit_load_factor - 1.0,
        detail=(
            "This aircraft model requires "
            "limit load factor >=1."
        ),
    )

    if empty.wing_structure is None:
        missing(
            "wing_structure",
            "Empirical mass does not verify "
            "wing strength or stiffness.",
        )
    else:
        beam = empty.wing_structure

        check(
            "wing_spar_stress",
            beam.stress_margin,
            allowance=1e-12,
            detail=(
                "Ultimate cap stress ratio; dimensionless "
                "roundoff allowance 1e-12."
            ),
        )
        check(
            "wing_tip_deflection",
            beam.deflection_margin_m,
            "m",
            allowance=1e-12 * geometry.semispan_m,
            detail=(
                "Limit deflection; roundoff allowance "
                "is 1e-12 times semispan [m]."
            ),
        )

    missing(
        "full_aircraft_structure",
        "No complete shear/buckling/torsion/joints/"
        "fatigue/VTOL-load or yield verification.",
    )

    check(
        "mass_closure",
        sizing.solver.tolerance - relative_residual,
        detail=(
            "Exact solver criterion "
            "abs(calculated-trial)/trial <= tolerance; "
            "no extra epsilon."
        ),
    )
    check(
        "positive_mass",
        min(
            mass_kg,
            empty.empty_mass_kg,
            mission.final_mass_kg,
        ),
        "kg",
    )
    check(
        "nonnegative_propellant",
        min(
            mission.nominal_propellant_kg,
            mission.reserve_propellant_kg,
            mission.unusable_propellant_kg,
        ),
        "kg",
    )

    if converged:
        difference = mission.final_mass_kg - (
            empty.empty_mass_kg
            + sizing.mission.payload_kg
            + mission.reserve_propellant_kg
            + mission.unusable_propellant_kg
        )
        check(
            "retained_propellant",
            difference,
            "kg",
            "Landing retains dry mass, payload, reserve "
            "and unusable propellant; closure tolerance allowed.",
            allowance=mass_kg * sizing.solver.tolerance,
        )
    else:
        inactive(
            "retained_propellant",
            "Dry/payload/propellant balance has not closed.",
        )

    for name in (
        *mission.violations,
        *empty.violations,
    ):
        checks.append(
            ConstraintResult(
                name,
                ConstraintStatus.FAIL,
                detail=(
                    "Violation reported by a represented "
                    "physical model."
                ),
            )
        )

    return tuple(checks)