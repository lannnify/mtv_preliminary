"""Supplied-polar interface; an airfoil name never implies aerodynamic data.

Re = rho*V*c/mu and M = V/a use local Mars conditions and supplied dynamic
viscosity [Pa s]. No viscosity correlation or Earth atmosphere is assumed.
Polars are linearly interpolated in alpha only, never extrapolated in alpha,
Re, or Mach. Each dataset must declare its own permitted Re/Mach interval.
"""
from dataclasses import dataclass
from bisect import bisect_right

from aircraft_sizing.sizing_inputs import (
    _number,
    _positive,
    _nonempty_text,
)


@dataclass(frozen=True)
class AirfoilPolar:
    airfoil: str
    alpha_deg: tuple[float, ...]
    cl: tuple[float, ...]
    cd: tuple[float, ...]
    reynolds_bounds: tuple[float, float]
    mach_bounds: tuple[float, float]
    source: str

    def __post_init__(self) -> None:
        _nonempty_text("airfoil", self.airfoil)
        _nonempty_text("source", self.source)

        if len(self.alpha_deg) < 2 or not (
            len(self.alpha_deg) == len(self.cl) == len(self.cd)
        ):
            raise ValueError(
                "Polar needs at least two equally sized arrays."
            )

        for a, cl, cd in zip(
            self.alpha_deg, self.cl, self.cd
        ):
            _number("alpha_deg", a)
            _number("cl", cl)
            _positive("cd", cd, allow_zero=True)

        if any(
            b <= a
            for a, b in zip(
                self.alpha_deg, self.alpha_deg[1:]
            )
        ):
            raise ValueError(
                "Polar angles must be strictly increasing."
            )

        for name, bounds in (
            ("Re", self.reynolds_bounds),
            ("Mach", self.mach_bounds),
        ):
            if len(bounds) != 2:
                raise ValueError(
                    f"{name} needs lower and upper bounds."
                )

            for x in bounds:
                _positive(
                    name, x, allow_zero=(name == "Mach")
                )

            if bounds[1] < bounds[0]:
                raise ValueError(f"{name} bounds are reversed.")


@dataclass(frozen=True)
class AirfoilResult:
    reynolds: float
    mach: float
    cl: float | None
    cd: float | None
    source: str | None


def analyze_airfoil(
    airfoil: str,
    density_kg_m3: float,
    speed_m_s: float,
    chord_m: float,
    viscosity_pa_s: float,
    sound_speed_m_s: float,
    *,
    alpha_deg: float | None = None,
    polar: AirfoilPolar | None = None,
) -> AirfoilResult:
    """Return dimensionless Re/Mach and optional supplied Cl/Cd.

    A data owner's declared applicability interval is accepted, not validated
    as experimental truth. No correction to a different Reynolds number is made.
    """
    _nonempty_text("airfoil", airfoil)

    for name, x in (
        ("density", density_kg_m3),
        ("chord", chord_m),
        ("viscosity", viscosity_pa_s),
        ("sound speed", sound_speed_m_s),
    ):
        _positive(name, x)

    _positive("speed", speed_m_s, allow_zero=True)

    re = density_kg_m3 * speed_m_s * chord_m / viscosity_pa_s
    mach = speed_m_s / sound_speed_m_s

    _number("Re", re)
    _number("Mach", mach)

    if polar is None:
        if alpha_deg is not None:
            raise ValueError(
                "An angle alone does not provide a polar."
            )
        return AirfoilResult(re, mach, None, None, None)

    if polar.airfoil != airfoil:
        raise ValueError(
            "Polar airfoil identifier does not match."
        )

    if alpha_deg is None:
        raise ValueError(
            "Supply alpha_deg when querying a polar."
        )

    _number("alpha_deg", alpha_deg)

    if not (
        polar.reynolds_bounds[0]
        <= re
        <= polar.reynolds_bounds[1]
        and polar.mach_bounds[0]
        <= mach
        <= polar.mach_bounds[1]
        and polar.alpha_deg[0]
        <= alpha_deg
        <= polar.alpha_deg[-1]
    ):
        raise ValueError(
            "Requested point lies outside supplied polar validity."
        )

    i = min(
        bisect_right(polar.alpha_deg, alpha_deg) - 1,
        len(polar.alpha_deg) - 2,
    )
    f = (
        (alpha_deg - polar.alpha_deg[i])
        / (polar.alpha_deg[i + 1] - polar.alpha_deg[i])
    )

    cl = polar.cl[i] + f * (polar.cl[i + 1] - polar.cl[i])
    cd = polar.cd[i] + f * (polar.cd[i + 1] - polar.cd[i])

    return AirfoilResult(re, mach, cl, cd, polar.source)