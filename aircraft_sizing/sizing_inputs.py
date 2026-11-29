from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

# Input validation functions. These functions can be used for multiple applications. 


def _number(name: str, value: float) -> None:
    """Requires that the value inputted is real and finite."""

    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite, real number.")


def _positive(name: str, value: float, *, allow_zero: bool = False) -> None: 
    """Requires that a value > 0, or a value >= 0 if allow_zero is set to true."""

    _number(name, value)

    if (value < 0) if allow_zero else (value <= 0):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}")
    

def _fraction(name: str, value: float, *, allow_zero: bool = False) -> None:
    """Require that a fraction be bounded between (0, 1), or [0, 1) if allow_zero is set to true."""

    _number(name, value)
    if not ((0 <= value < 1) if allow_zero else (0 < value < 1)):
        bracket = "[0, 1)" if allow_zero else "(0, 1)"
        raise ValueError(f"{name} must be in {bracket}.")


def _efficiency(name: str, value: float) -> None: 
    """Require that a value remain bounded in (0, 1], useful for efficiency factors."""

    _number(name, value)

    if not (0 < value <= 1): 
        raise ValueError(f"{name} must be in (0, 1].")


def _positive_integer(name: str, value: int) -> None: 
    """Requires a positive integral count, excluding booleans."""

    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0: 
        raise ValueError(f"{name} must be a positive integer.")


def _nonempty_text(name: str, value: str) -> None: 
    """Require a non-blank string."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    

# Note: All internal calculations performed by the solvers use SI units.
# The functions above are applied to the inputs. 

@dataclass(frozen = True)
class MissionInputs:

    payload_kg: float
    cruise_range_m: float
    cruise_speed_m_s: float
    cruise_altitude_m: float

    takeoff_hover_s: float
    landing_hover_s: float
    transition_hover_s: float
    loiter_time_s: float

    fuel_reserve_fraction: float
    unusable_propellant_fraction: float

    takeoff_altitude_m: float | None = None
    landing_altitude_m: float | None = None

    def __post_init__(self) -> None:

        _positive("payload_kg", self.payload_kg, allow_zero = True)
        _positive("cruise_range_m", self.cruise_range_m, allow_zero = True)
        _positive("cruise_speed_m_s", self.cruise_speed_m_s)
        _number("cruise_altitude_m", self.cruise_altitude_m) # May be negative relative to the Mars areoid.

        for name in (
            "takeoff_hover_s",
            "landing_hover_s", 
            "transition_hover_s",
            "loiter_time_s", 
            "fuel_reserve_fraction"
        ):
            _positive(name, getattr(self, name), allow_zero = True)

        _fraction("unusable_propellant_fraction", self.unusable_propellant_fraction, allow_zero = True)

        for name in ("takeoff_altitude_m", "landing_altitude_m"):

            value = getattr(self, name)
            if value is not None: 
                _number(name, value)


@dataclass(frozen = True)
class WingDesign: 

    airfoil: str

    aspect_ratio: float
    taper_ratio: float
    sweep_deg: float
    dihedral_deg: float
    incidence_deg: float

    wing_span_m: float | None = None
    wing_area_m2: float | None = None
    wing_loading_n_m2: float | None = None
    thickness_chord_ratio: float | None = None

    def __post_init__(self) -> None: 

        _nonempty_text("airfoil", self.airfoil)
        _positive("aspect_ratio", self.aspect_ratio)
        _positive("taper_ratio", self.taper_ratio)

        sizing_fields = ("wing_loading_n_m2", "wing_span_m", "wing_area_m2")
        if sum(getattr(self, key) is not None for key in sizing_fields) != 1:
            raise ValueError("Specify exactly one of [Wing Loading, Wing Span, Wing Area]")

        for name in sizing_fields:
            if (value := getattr(self, name)) is not None: 
                _positive(name, value)

        if self.thickness_chord_ratio is not None: 
            _fraction("thickness_chord_ratio", self.thickness_chord_ratio)

        for name in ("sweep_deg", "dihedral_deg", "incidence_deg"):
            angle = getattr(self, name)
            _number(name, angle)

            if not -90 < angle < 90: 
                raise ValueError(f"{name} must be strictly between -90 and 90 degrees.")

        
@dataclass(frozen = True)
class RocketPropulsion:

    engine_count: int

    spec_imp_s: float
    rated_thrust_n: float | None
    methane_lhv_j_kg: float
    oxidizer_to_fuel_ratio: float
    thrust_availability_fraction: float
    target_vtol_thrust_to_weight: float | None
    min_vtol_thrust_to_weight: float 
    thrust_cant_angle_deg: float

    def __post_init__(self) -> None:

        _positive_integer("engine_count", self.engine_count)
        _positive("spec_imp_s", self.spec_imp_s)
       
        if (self.rated_thrust_n is None) == (self.target_vtol_thrust_to_weight is None):
            raise ValueError("Specify exactly one of rated thrust or target thrust, set the other to None.")

        if self.rated_thrust_n is not None:
            _positive("rated_thrust_n", self.rated_thrust_n)

        if self.target_vtol_thrust_to_weight is not None:
            _positive("target_vtol_thrust_to_weight", self.target_vtol_thrust_to_weight)

        _positive("min_vtol_thrust_to_weight", self.min_vtol_thrust_to_weight)
        if self.min_vtol_thrust_to_weight < 1:
            raise ValueError("Minimum T_W must be at least 1.")

        if (self.target_vtol_thrust_to_weight is not None
            and self.target_vtol_thrust_to_weight < self.min_vtol_thrust_to_weight):
            raise ValueError("Target VTOL T_W must be at least minimum VTOL T_W")
        
        _positive("methane_lhv_j_kg", self.methane_lhv_j_kg)
        _positive("oxidizer_to_fuel_ratio", self.oxidizer_to_fuel_ratio)
        _efficiency("thrust_availability_fraction", self.thrust_availability_fraction)
        _number("thrust_cant_angle_deg", self.thrust_cant_angle_deg)
        if not -90 < self.thrust_cant_angle_deg < 90:
            raise ValueError("thrust_cant_angle_deg must be strictly between -90 and 90 degrees.")

@dataclass(frozen=True)
class RocketCruise:

    engine_count: int
    spec_imp_s: float
    rated_thrust_n: float
    oxidizer_to_fuel_ratio: float
    thrust_availability_fraction: float
    min_throttle_fraction: float

    def __post_init__(self) -> None:

        _positive_integer("engine_count", self.engine_count)
        _positive("spec_imp_s", self.spec_imp_s)
        _positive("rated_thrust_n", self.rated_thrust_n)
        _positive("oxidizer_to_fuel_ratio", self.oxidizer_to_fuel_ratio)

        _efficiency("thrust_availability_fraction", self.thrust_availability_fraction)
        _efficiency("min_throttle_fraction", self.min_throttle_fraction)

@dataclass(frozen = True)
class Aerodynamics:

    cd0_clean: float
    cl_max_clean: float
    oswald_efficiency: float

    def __post_init__(self) -> None: 

        _positive("cd0_clean", self.cd0_clean)
        _positive("cl_max_clean", self.cl_max_clean)
        _efficiency("oswald_efficiency", self.oswald_efficiency)


@dataclass(frozen = True)
class FlightConstraints:

    min_cruise_to_stall_ratio: float | None = None
    max_cruise_mach: float | None = None
    max_q_pa: float | None = None

    def __post_init__(self) -> None: 

        if self.min_cruise_to_stall_ratio is not None: 
            _positive("min_cruise_to_stall_ratio", self.min_cruise_to_stall_ratio)

            if self.min_cruise_to_stall_ratio <= 1:
                raise ValueError("Cruise-to-stall must be greater than 1; lower than 1 means the vehicle stalls.")

        if self.max_cruise_mach is not None: 
            _positive("max_cruise_mach", self.max_cruise_mach)

        if self.max_q_pa is not None: 
            _positive("max_q_pa", self.max_q_pa)


@dataclass(frozen = True)
class StructureInputs:

    material: str
    empty_mass_fraction: float

    material_density_kg_m3: float
    allowable_stress_pa: float
    youngs_modulus_pa: float
    limit_load_factor: float
    safety_factor: float

    def __post_init__(self) -> None: 

        _nonempty_text("material", self.material)
        _fraction("empty_mass_fraction", self.empty_mass_fraction)

        for name in (
            "material_density_kg_m3", 
            "allowable_stress_pa",
            "youngs_modulus_pa",
            "limit_load_factor",
        ):
            _positive(name, getattr(self, name))

        _positive("safety_factor", self.safety_factor)

        if self.safety_factor < 1: 
            raise ValueError("Safety factor must be >= 1.")


@dataclass(frozen = True)
class SolverSettings:

    initial_mass_kg: float
    tolerance: float = 1e-6
    max_iter: int = 100
    relaxation: float = 0.6

    def __post_init__(self) -> None: 

        _positive("initial_mass_kg", self.initial_mass_kg)
        _positive("tolerance", self.tolerance)
        _positive_integer("max_iter", self.max_iter)
        _efficiency("relaxation", self.relaxation)


@dataclass(frozen = True)
class Sizing:

    mission: MissionInputs
    wing: WingDesign
    rocket: RocketPropulsion
    rcruise: RocketCruise
    aero: Aerodynamics
    constraints: FlightConstraints
    solver: SolverSettings
    structure: StructureInputs

    def __post_init__(self) -> None:

        field_types = (
            ("mission", MissionInputs),
            ("wing", WingDesign),
            ("rocket", RocketPropulsion),
            ("rcruise", RocketCruise),
            ("aero", Aerodynamics),
            ("constraints", FlightConstraints),
            ("solver", SolverSettings),
            ("structure", StructureInputs)
        )

        for name, expected_type in field_types: 

            if not isinstance(getattr(self, name), expected_type):
                raise TypeError(f"{name} must be {expected_type.__name__}.")
