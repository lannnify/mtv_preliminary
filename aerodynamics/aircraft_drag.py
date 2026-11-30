"""Mars atmosphere adapter and steady level-flight parabolic drag polar.

q=rho*V²/2 [Pa]; CL=mg/(qS); CD=CD0+CL²/(pi*AR*e);
D=q*S*CD [N], L/D=CL/CD, Vs=sqrt(2mg/(rho*S*CLmax)).
These are preliminary subsonic relationships, not transonic, interference,
Reynolds-dependent, separated-flow, or high-dihedral predictions.
Reference: NASA Glenn, 'Induced Drag Coefficient' and 'Drag Equation'.
"""
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import io
from math import isfinite, pi, sqrt
from pathlib import Path
import sys
from threading import RLock

from aircraft_sizing.sizing_inputs import Aerodynamics, _number, _positive
from aerodynamics.wing_geometry import WingGeometry

_IMPORT_LOCK = RLock()


@lru_cache(maxsize=1)
def _legacy_modules():
    """Load unchanged bare-import modules; restore preexisting module aliases.

    No sys.path change or table export is required. Temporary aliases let the
    protected files find each other. Call during single-threaded initialization
    if unrelated threads might import modules with these same generic names.
    The legacy atm_values import prints Rmix; suppress only that import output.
    """
    names = ("atm_values", "glenn_model", "heat_capacity", "gravity")
    folder = Path(__file__).resolve().parents[1] / "atmosphere"

    with _IMPORT_LOCK, redirect_stdout(io.StringIO()):
        old = {name: sys.modules.get(name) for name in names}
        loaded = {}

        try:
            for name in names:
                spec = importlib.util.spec_from_file_location(
                    name, folder / f"{name}.py"
                )
                if spec is None or spec.loader is None:
                    raise ImportError(
                        f"Cannot load protected atmosphere module {name}"
                    )

                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                loaded[name] = module
        finally:
            for name, module in old.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    return loaded


@dataclass(frozen=True)
class AtmosphereState:
    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    gravity_m_s2: float
    sound_speed_m_s: float | None

    def __post_init__(self):
        _number("altitude_m", self.altitude_m)

        for name in (
            "temperature_k",
            "pressure_pa",
            "density_kg_m3",
            "gravity_m_s2",
        ):
            _positive(name, getattr(self, name))

        if self.sound_speed_m_s is not None:
            _positive("sound_speed_m_s", self.sound_speed_m_s)


@lru_cache(maxsize=256)
def atmosphere_at(altitude_m: float) -> AtmosphereState:
    """Reuse exact Glenn/Cp/gravity functions; convert °C/kPa to K/Pa.

    Cp validity remains 200–1000 K. Outside it, sound speed is unavailable;
    no gamma extrapolation or Earth-standard replacement is introduced.
    """
    _number("altitude_m", altitude_m)
    modules = _legacy_modules()

    tc, pkpa = modules["glenn_model"].MarsAtmosphere(altitude_m)
    tk, pressure = float(tc + 273.15), float(pkpa * 1000)
    density = pressure / (modules["atm_values"].mars_R_mix * tk)

    gamma = float(
        modules["heat_capacity"].heat_cap_all(tk)["gamma_mixture"]
    )
    sound = float(modules["gravity"].speed_of_sound(gamma, tk))

    return AtmosphereState(
        altitude_m,
        tk,
        pressure,
        density,
        float(modules["gravity"].gravity_at_altitude(altitude_m)),
        sound if isfinite(sound) else None,
    )


@dataclass(frozen=True)
class DragResult:
    density_kg_m3: float
    q_pa: float
    cl: float
    cd0: float
    cdi: float
    cd: float
    parasite_drag_n: float
    induced_drag_n: float
    drag_n: float
    lift_drag_ratio: float
    required_thrust_n: float
    stall_speed_m_s: float
    mach: float | None
    lift_feasible: bool


def aerodynamic_performance(
    mass_kg: float,
    speed_m_s: float,
    geometry: WingGeometry,
    aero: Aerodynamics,
    atmosphere: AtmosphereState,
) -> DragResult:
    """Return steady level-flight requirements in SI, even if CL is infeasible.

    Callers must inspect lift_feasible and consolidated constraints before
    treating these required forces as an attainable flight condition.
    """
    _positive("mass_kg", mass_kg)
    _positive("speed_m_s", speed_m_s)

    q = atmosphere.density_kg_m3 * speed_m_s**2 / 2
    _positive("dynamic pressure", q)

    weight = mass_kg * atmosphere.gravity_m_s2
    cl = weight / (q * geometry.area_m2)
    cdi = cl**2 / (
        pi * geometry.aspect_ratio * aero.oswald_efficiency
    )
    cd = aero.cd0_clean + cdi

    parasite = q * geometry.area_m2 * aero.cd0_clean
    induced = q * geometry.area_m2 * cdi
    drag = parasite + induced

    stall = sqrt(
        2 * weight
        / (
            atmosphere.density_kg_m3
            * geometry.area_m2
            * aero.cl_max_clean
        )
    )

    for name, value in (
        ("q", q),
        ("CL", cl),
        ("CD", cd),
        ("drag", drag),
        ("stall", stall),
    ):
        _positive(name, value)

    return DragResult(
        atmosphere.density_kg_m3,
        q,
        cl,
        aero.cd0_clean,
        cdi,
        cd,
        parasite,
        induced,
        drag,
        cl / cd,
        drag,
        stall,
        (
            speed_m_s / atmosphere.sound_speed_m_s
            if atmosphere.sound_speed_m_s is not None
            else None
        ),
        cl <= aero.cl_max_clean,
    )