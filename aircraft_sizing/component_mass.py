"""Mutually exclusive empirical and explicit parametric empty-mass models.

Empirical empty mass=f_empty*m_TO includes ALL installed hardware; no
component estimate is added to it. Component mode replaces that relation:
wing beam estimate + explicitly supplied mass factors and fixed masses.
These factors are assumptions requiring calibration, not physical laws.
Propellant inputs are loaded mass, including reserve/unusable, in kg;
payload and consumables are excluded from the returned empty mass.
"""
from dataclasses import dataclass

from aircraft_sizing.sizing_inputs import Sizing, _positive
from aerodynamics.aircraft_drag import atmosphere_at
from aerodynamics.wing_geometry import WingGeometry
from structures.wing_structure import (
    WingStructureAssumptions,
    WingStructureResult,
    estimate_wing_structure,
)
from propulsion.rocket_vtol import vtol_rating_n


@dataclass(frozen=True)
class ComponentAssumptions:
    # All hardware factors must be chosen explicitly by the engineer.
    fuselage_fraction_takeoff: float
    tank_fraction_loaded_propellant: float
    feed_fraction_loaded_propellant: float
    landing_fraction_takeoff: float
    avionics_kg: float
    other_fixed_kg: float
    vtol_rated_thrust_n_per_kg: float
    cruise_rated_thrust_n_per_kg: float
    wing: WingStructureAssumptions
    shared_engines: bool = False

    def __post_init__(self) -> None:
        for name in (
            "fuselage_fraction_takeoff",
            "tank_fraction_loaded_propellant",
            "feed_fraction_loaded_propellant",
            "landing_fraction_takeoff",
            "avionics_kg",
            "other_fixed_kg",
        ):
            _positive(name, getattr(self, name), allow_zero=True)

        for name in (
            "vtol_rated_thrust_n_per_kg",
            "cruise_rated_thrust_n_per_kg",
        ):
            _positive(name, getattr(self, name))

        if not isinstance(self.wing, WingStructureAssumptions):
            raise TypeError("wing must be WingStructureAssumptions.")

        if not isinstance(self.shared_engines, bool):
            raise ValueError("shared_engines must be bool.")

        if self.shared_engines:
            raise NotImplementedError(
                "Shared engine installation needs common ratings "
                "and vectoring hardware data."
            )


@dataclass(frozen=True)
class EmptyMassResult:
    empty_mass_kg: float
    method: str
    components: tuple[tuple[str, float], ...]
    wing_structure: WingStructureResult | None
    violations: tuple[str, ...]
    limitations: tuple[str, ...]


def estimate_empty_mass(
    trial_mass_kg: float,
    sizing: Sizing,
    geometry: WingGeometry,
    propellant_kg: float,
    *,
    assumptions: ComponentAssumptions | None = None,
) -> EmptyMassResult:
    """Return one empty-mass estimate without component/empirical overlap.

    Component-mode engine mass uses installed rated N divided by explicitly
    supplied rated N/kg, NOT Mars T/W. A target VTOL T/W sizes the installed
    rating at takeoff mass/altitude, accounting for availability and cant.
    Both independent installations are included once. Component mode's
    fuselage/tank/feed/landing factors require review for cryogenic service.
    """
    _positive("trial_mass_kg", trial_mass_kg)
    _positive("propellant_kg", propellant_kg, allow_zero=True)

    if assumptions is not None and not isinstance(
        assumptions, ComponentAssumptions
    ):
        raise TypeError("assumptions must be ComponentAssumptions or None.")

    if assumptions is None:
        mass = sizing.structure.empty_mass_fraction * trial_mass_kg
        return EmptyMassResult(
            mass,
            "empirical",
            (("all_empty_hardware", mass),),
            None,
            (),
            (
                "Empirical empty fraction; structure and installation "
                "sizing unverified.",
            ),
        )

    mission = sizing.mission
    altitude = (
        mission.cruise_altitude_m
        if mission.takeoff_altitude_m is None
        else mission.takeoff_altitude_m
    )
    takeoff_gravity = atmosphere_at(altitude).gravity_m_s2
    landing_altitude = (
        mission.cruise_altitude_m
        if mission.landing_altitude_m is None
        else mission.landing_altitude_m
    )

    # Full trial mass at highest endpoint gravity is conservative across
    # represented altitudes; no lower trajectory altitude is assumed.
    structural_gravity = max(
        takeoff_gravity,
        atmosphere_at(mission.cruise_altitude_m).gravity_m_s2,
        atmosphere_at(landing_altitude).gravity_m_s2,
    )

    wing = estimate_wing_structure(
        trial_mass_kg,
        structural_gravity,
        geometry,
        sizing.structure,
        sizing.wing.thickness_chord_ratio,
        assumptions.wing,
    )

    vtol_rated = vtol_rating_n(
        sizing.rocket, trial_mass_kg, takeoff_gravity
    )
    cruise_rated = (
        sizing.rcruise.engine_count * sizing.rcruise.rated_thrust_n
    )
    a = assumptions

    components = (
        ("wing", wing.mass_kg),
        (
            "fuselage_payload_support",
            a.fuselage_fraction_takeoff * trial_mass_kg,
        ),
        (
            "vtol_engines",
            vtol_rated / a.vtol_rated_thrust_n_per_kg,
        ),
        (
            "cruise_engines",
            cruise_rated / a.cruise_rated_thrust_n_per_kg,
        ),
        (
            "propellant_tanks",
            a.tank_fraction_loaded_propellant * propellant_kg,
        ),
        (
            "plumbing_feed",
            a.feed_fraction_loaded_propellant * propellant_kg,
        ),
        (
            "landing_support",
            a.landing_fraction_takeoff * trial_mass_kg,
        ),
        ("avionics_controls", a.avionics_kg),
        ("other_fixed", a.other_fixed_kg),
    )

    mass = sum(value for _, value in components)
    _positive("empty_mass_kg", mass)

    violations = (
        () if wing.feasible else ("wing_structural_estimate",)
    )

    return EmptyMassResult(
        mass,
        "components",
        components,
        wing,
        violations,
        (
            "Parametric hardware factors require calibration.",
            "Wing beam model does not verify buckling, torsion, "
            "joints or fatigue.",
        ),
    )