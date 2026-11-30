"""Prescribed-Isp rocket performance, SI units; no invented nozzle map.

Effective Isp includes momentum and pressure thrust at the specified operating
condition: T = mdot*ve + (pe-pa)*Ae = mdot*Isp*g0. Thus mdot=T/(Isp*g0).
Availability scales rated thrust; throttle is relative to available thrust.
All engines operate together; shutdown, pulse modulation and relight are absent.
"""
from dataclasses import dataclass

from aircraft_sizing.sizing_inputs import (
    _positive,
    _number,
    _efficiency,
)

G0_M_S2 = 9.80665


@dataclass(frozen=True)
class RocketResult:
    rated_thrust_n: float
    available_thrust_n: float
    minimum_thrust_n: float
    required_thrust_n: float
    throttle_fraction: float
    propellant_flow_kg_s: float
    methane_flow_kg_s: float
    oxygen_flow_kg_s: float
    maximum_margin_n: float
    minimum_margin_n: float
    feasible: bool


def split_propellant(
    total_kg: float,
    oxidizer_to_fuel_ratio: float,
) -> tuple[float, float]:
    """Return methane and oxygen masses (or flows if total is kg/s)."""
    _positive("total_kg", total_kg, allow_zero=True)
    _positive("oxidizer_to_fuel_ratio", oxidizer_to_fuel_ratio)

    methane = total_kg / (1 + oxidizer_to_fuel_ratio)
    return methane, total_kg - methane


def evaluate_rocket(
    required_thrust_n: float,
    total_rated_thrust_n: float,
    spec_imp_s: float,
    oxidizer_to_fuel_ratio: float,
    availability_fraction: float = 1.0,
    min_throttle_fraction: float = 0.0,
) -> RocketResult:
    """Evaluate a continuous engine bank. Infeasible demand is never clipped.

    Inputs: total bank thrust N, Isp s, O/F kg/kg, fractions dimensionless.
    Flows are demanded flows, not a claim that an infeasible bank can supply them.
    """
    _positive("required_thrust_n", required_thrust_n, allow_zero=True)
    _positive("total_rated_thrust_n", total_rated_thrust_n)
    _positive("spec_imp_s", spec_imp_s)
    _efficiency("availability_fraction", availability_fraction)
    _number("min_throttle_fraction", min_throttle_fraction)

    if not 0 <= min_throttle_fraction <= 1:
        raise ValueError("min_throttle_fraction must be in [0, 1].")

    available = total_rated_thrust_n * availability_fraction
    minimum = available * min_throttle_fraction
    flow = required_thrust_n / (spec_imp_s * G0_M_S2)

    methane, oxygen = split_propellant(
        flow, oxidizer_to_fuel_ratio
    )
    upper = available - required_thrust_n
    lower = required_thrust_n - minimum

    return RocketResult(
        total_rated_thrust_n,
        available,
        minimum,
        required_thrust_n,
        required_thrust_n / available,
        flow,
        methane,
        oxygen,
        upper,
        lower,
        upper >= 0 and lower >= 0,
    )