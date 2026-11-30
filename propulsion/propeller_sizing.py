"""Optional ideal actuator disk estimate, independent of rocket sizing.

For axial incompressible flow, T=2*rho*A*vi*(V+vi), giving
vi=(-V+sqrt(V**2+2*T/(rho*A)))/2 and ideal power T*(V+vi).
Shaft power divides this lower bound by an explicitly assumed efficiency.
This is not a blade design, thrust map, or validated Mars propeller model.
"""
from dataclasses import dataclass
from math import pi, sqrt, hypot

from aircraft_sizing.sizing_inputs import (
    _positive,
    _positive_integer,
    _efficiency,
)


@dataclass(frozen=True)
class PropellerConfig:
    diameter_m: float
    revolutions_per_s: float
    count: int
    ideal_to_shaft_efficiency: float
    max_tip_mach: float

    def __post_init__(self) -> None:
        for name in (
            "diameter_m",
            "revolutions_per_s",
            "max_tip_mach",
        ):
            _positive(name, getattr(self, name))

        _positive_integer("count", self.count)
        _efficiency(
            "ideal_to_shaft_efficiency",
            self.ideal_to_shaft_efficiency,
        )


@dataclass(frozen=True)
class PropellerResult:
    total_disk_area_m2: float
    disk_loading_n_m2: float
    induced_velocity_m_s: float
    ideal_power_w: float
    shaft_power_w: float
    tip_speed_m_s: float
    tip_mach: float
    ideal_propulsive_efficiency: float
    tip_mach_feasible: bool


def size_propeller(
    thrust_n: float,
    speed_m_s: float,
    density_kg_m3: float,
    sound_speed_m_s: float,
    config: PropellerConfig,
) -> PropellerResult:
    """Total thrust/power for equal noninteracting disks in axial flight.

    Relative tip Mach = hypot(V+vi, pi*D*n)/a includes calculated axial
    induced velocity at the disk. Swirl, blade loading and installation
    effects remain absent.

    tip_mach_feasible means only this Mach screen passes, not that thrust
    is achievable or incompressible theory is valid.

    Zero-thrust ideal efficiency is defined as zero, with zero shaft power.
    """
    _positive("thrust_n", thrust_n, allow_zero=True)
    _positive("speed_m_s", speed_m_s, allow_zero=True)
    _positive("density_kg_m3", density_kg_m3)
    _positive("sound_speed_m_s", sound_speed_m_s)

    if not isinstance(config, PropellerConfig):
        raise TypeError("config must be PropellerConfig.")

    area = (
        config.count
        * pi
        * config.diameter_m**2
        / 4
    )
    _positive("total disk area", area)

    loading = thrust_n / area

    # Rationalized root avoids cancellation at small thrust/high airspeed.
    denom = (
        hypot(
            speed_m_s,
            sqrt(2 * loading / density_kg_m3),
        )
        + speed_m_s
    )
    vi = (
        (loading / density_kg_m3) / denom
        if denom
        else 0.0
    )

    power = thrust_n * (speed_m_s + vi)
    tip_speed = (
        pi
        * config.diameter_m
        * config.revolutions_per_s
    )
    mach = (
        hypot(speed_m_s + vi, tip_speed)
        / sound_speed_m_s
    )

    values = (
        area,
        loading,
        vi,
        power,
        power / config.ideal_to_shaft_efficiency,
        tip_speed,
        mach,
    )

    for x in values:
        _positive(
            "derived propeller quantity",
            x,
            allow_zero=True,
        )

    eta = (
        speed_m_s / (speed_m_s + vi)
        if thrust_n and speed_m_s + vi
        else 0.0
    )

    return PropellerResult(
        *values,
        eta,
        mach <= config.max_tip_mach,
    )