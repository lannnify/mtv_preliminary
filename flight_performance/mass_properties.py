"""Mission mass conservation, independent VTOL and cruise rocket banks.

Cruise/loiter use protected Breguet rocket calls with midpoint L/D in short
constant-speed, constant-altitude intervals; this converges toward
dm/dt=-D/(Isp*g0) with a fixed wing and declining CL.
VTOL uses exact variable-mass hover budgets.
Transition is a total hover-equivalent allowance, not a resolved trajectory.
No climb/descent trajectory or reverse-transition deceleration is invented.

Reserves remain onboard:
reserve=r*nominal; loaded=(nominal+reserve)/(1-u),
where u is the unusable fraction of loaded propellant, applied exactly once.
"""
from dataclasses import dataclass
from math import inf, isfinite, log, exp, isclose

from aircraft_sizing.sizing_inputs import (
    Sizing,
    _positive,
    _positive_integer,
)
from aerodynamics.aircraft_drag import (
    atmosphere_at,
    aerodynamic_performance,
)
from propulsion.methalox_plant import (
    G0_M_S2,
    evaluate_rocket,
    split_propellant,
)
from propulsion.rocket_vtol import (
    vtol_rating_n,
    hover_segment,
    HoverInfeasibleError,
)
from flight_performance.transition_flight import transition_budget
from flight_performance.breguet_solver import breguet_cruise_rocket


class MissionNumericalError(RuntimeError):
    """Discretized mission integration failed; not proof of infeasibility."""


class MissionInfeasibleError(ValueError):
    """Mission exhausted aircraft mass within this preliminary model."""


@dataclass(frozen=True)
class SegmentMass:
    name: str
    initial_mass_kg: float
    final_mass_kg: float
    propellant_kg: float
    duration_s: float
    distance_m: float = 0.0


@dataclass(frozen=True)
class MissionResult:
    nominal_propellant_kg: float
    reserve_propellant_kg: float
    unusable_propellant_kg: float
    total_propellant_kg: float
    cruise_propellant_kg: float
    vtol_propellant_kg: float
    transition_propellant_kg: float
    loiter_propellant_kg: float
    methane_kg: float
    oxygen_kg: float
    final_mass_kg: float
    history: tuple[SegmentMass, ...]
    violations: tuple[str, ...]
    limitations: tuple[str, ...]
    min_cruise_thrust_margin_n: float
    min_cruise_throttle_margin_n: float
    min_vtol_tw: float
    min_vtol_hover_margin_n: float
    transition_supported: bool
    cruise_initial_mass_kg: float
    cruise_final_mass_kg: float


def fly_mission(
    takeoff_mass_kg: float,
    sizing: Sizing,
    geometry,
    *,
    steps: int = 40,
) -> MissionResult:
    """Return mission budgets [kg], history and demanded-thrust constraints.

    Infeasible thrust demands are recorded, never clipped to produce optimism.
    Infinite margins mean the associated propulsion segment is inactive.
    Takeoff/landing altitudes default to cruise altitude when None.
    Refine steps to assess cruise and loiter integration accuracy.
    """
    _positive("takeoff_mass_kg", takeoff_mass_kg)
    _positive_integer("steps", steps)

    m = sizing.mission
    cruise_atm = atmosphere_at(m.cruise_altitude_m)
    takeoff_atm = atmosphere_at(
        m.cruise_altitude_m
        if m.takeoff_altitude_m is None
        else m.takeoff_altitude_m
    )
    landing_atm = atmosphere_at(
        m.cruise_altitude_m
        if m.landing_altitude_m is None
        else m.landing_altitude_m
    )

    rating = vtol_rating_n(
        sizing.rocket,
        takeoff_mass_kg,
        takeoff_atm.gravity_m_s2,
    )

    mass = takeoff_mass_kg
    history = []
    violations = set()
    methane_nominal = oxygen_nominal = 0.0
    thrust_margin = throttle_margin = vtol_tw = hover_margin = inf
    amounts = {
        key: 0.0
        for key in ("cruise", "vtol", "transition", "loiter")
    }

    def record(
        name,
        category,
        before,
        after,
        duration,
        mixture,
        distance=0.0,
    ):
        nonlocal methane_nominal, oxygen_nominal

        if not all(
            isfinite(x) for x in (after, duration, distance)
        ):
            raise MissionNumericalError(
                f"Nonfinite derived value in {name}."
            )

        if after <= 0 or after > before:
            raise MissionInfeasibleError(
                f"Invalid remaining mass in {name}."
            )

        burn = before - after
        amounts[category] += burn
        methane, oxygen = split_propellant(burn, mixture)
        methane_nominal += methane
        oxygen_nominal += oxygen

        history.append(
            SegmentMass(
                name, before, after, burn, duration, distance
            )
        )

    def vertical(name, category, duration, atmosphere):
        nonlocal mass, vtol_tw, hover_margin

        before = mass
        model = (
            transition_budget
            if category == "transition"
            else hover_segment
        )

        try:
            r = model(
                mass,
                duration,
                atmosphere.gravity_m_s2,
                sizing.rocket,
                rating,
            )
        except HoverInfeasibleError as exc:
            raise MissionInfeasibleError(str(exc)) from exc
        except (ArithmeticError, ValueError) as exc:
            raise MissionNumericalError(
                f"{name}: {exc}"
            ) from exc

        mass = r.final_mass_kg

        record(
            name,
            category,
            before,
            mass,
            duration,
            sizing.rocket.oxidizer_to_fuel_ratio,
        )

        if duration > 0:
            vtol_tw = min(vtol_tw, r.max_thrust_to_weight)
            hover_margin = min(hover_margin, r.hover_margin_n)

            if not r.feasible:
                violations.add(
                    "VTOL thrust-to-weight below prescribed minimum"
                )

    def cruise_aerodynamics(check_mass):
        try:
            return aerodynamic_performance(
                check_mass,
                m.cruise_speed_m_s,
                geometry,
                sizing.aero,
                cruise_atm,
            )
        except (ArithmeticError, ValueError) as exc:
            raise MissionNumericalError(
                f"Cruise aerodynamics: {exc}"
            ) from exc

    def cruise_condition(check_mass):
        nonlocal thrust_margin, throttle_margin

        a = cruise_aerodynamics(check_mass)
        c = sizing.rcruise

        try:
            r = evaluate_rocket(
                a.drag_n,
                c.engine_count * c.rated_thrust_n,
                c.spec_imp_s,
                c.oxidizer_to_fuel_ratio,
                c.thrust_availability_fraction,
                c.min_throttle_fraction,
            )
        except (ArithmeticError, ValueError) as exc:
            raise MissionNumericalError(
                f"Cruise propulsion: {exc}"
            ) from exc

        thrust_margin = min(
            thrust_margin, r.maximum_margin_n
        )
        throttle_margin = min(
            throttle_margin, r.minimum_margin_n
        )

        if r.maximum_margin_n < 0:
            violations.add("Insufficient cruise thrust")

        if r.minimum_margin_n < 0:
            violations.add(
                "Cruise demand below continuous minimum throttle"
            )

        if not a.lift_feasible:
            violations.add("Cruise CL exceeds CLmax")

        return a

    def wing_segment(name, category, distance):
        nonlocal mass

        before = mass
        speed = m.cruise_speed_m_s

        if (
            not isfinite(distance)
            or not isfinite(distance / speed)
        ):
            raise MissionNumericalError(
                f"{name}: derived distance or duration overflowed."
            )

        if distance > 0:
            # Fixed q,S gives D=A+B*m². Maximum demand/CL is at
            # entry; minimum-throttle demand is lowest at exit.
            cruise_condition(mass)

            for _ in range(steps):
                end = mass

                for iteration in range(30):
                    midpoint = 0.5 * (mass + end)
                    a = cruise_aerodynamics(midpoint)

                    try:
                        # Evaluate the protected routine's exhaustion
                        # bound in log space to avoid overflow first.
                        log_exponent = (
                            log(distance / steps)
                            + log(cruise_atm.gravity_m_s2)
                            - log(speed)
                            - log(sizing.rcruise.spec_imp_s)
                            - log(G0_M_S2)
                            - log(a.lift_drag_ratio)
                        )

                        if log_exponent > log(700.0):
                            raise MissionInfeasibleError(
                                "Cruise segment leaves essentially "
                                "zero aircraft mass."
                            )

                        b = breguet_cruise_rocket(
                            mass,
                            distance / steps,
                            speed,
                            sizing.rcruise.spec_imp_s,
                            a.lift_drag_ratio,
                            cruise_atm.gravity_m_s2,
                            G0_M_S2,
                        )

                        if not isclose(
                            b.characteristic_exponent,
                            exp(log_exponent),
                            rel_tol=1e-10,
                            abs_tol=0.0,
                        ):
                            raise MissionNumericalError(
                                "Protected Breguet arithmetic "
                                "lost numerical range."
                            )

                    except MissionInfeasibleError:
                        raise
                    except ValueError as exc:
                        if str(exc).startswith(
                            "Extreme mission propellant fraction"
                        ):
                            raise MissionInfeasibleError(
                                str(exc)
                            ) from exc
                        raise MissionNumericalError(
                            f"Breguet evaluation: {exc}"
                        ) from exc
                    except ArithmeticError as exc:
                        raise MissionNumericalError(
                            f"Breguet evaluation: {exc}"
                        ) from exc

                    update = b.final_mass

                    if not isfinite(update):
                        raise MissionNumericalError(
                            "Nonfinite remaining cruise mass."
                        )

                    if abs(update - end) <= 1e-11 * mass:
                        end = update
                        break

                    end = update
                else:
                    raise MissionNumericalError(
                        "Midpoint Breguet iteration failed; "
                        "increase steps."
                    )

                if end <= 0:
                    raise MissionInfeasibleError(
                        "Cruise exhausted aircraft mass."
                    )

                mass = end
                cruise_condition(mass)

        record(
            name,
            category,
            before,
            mass,
            distance / speed,
            sizing.rcruise.oxidizer_to_fuel_ratio,
            distance,
        )

    vertical(
        "vertical departure",
        "vtol",
        m.takeoff_hover_s,
        takeoff_atm,
    )
    vertical(
        "outbound transition allowance",
        "transition",
        m.transition_hover_s / 2,
        takeoff_atm,
    )

    cruise_initial = mass
    wing_segment("rocket cruise", "cruise", m.cruise_range_m)
    cruise_final = mass

    wing_segment(
        "level loiter at cruise speed",
        "loiter",
        m.loiter_time_s * m.cruise_speed_m_s,
    )
    vertical(
        "inbound transition allowance",
        "transition",
        m.transition_hover_s / 2,
        landing_atm,
    )
    vertical(
        "vertical landing",
        "vtol",
        m.landing_hover_s,
        landing_atm,
    )

    nominal = takeoff_mass_kg - mass
    reserve = m.fuel_reserve_fraction * nominal
    total = (
        (nominal + reserve)
        / (1 - m.unusable_propellant_fraction)
    )
    unusable = total * m.unusable_propellant_fraction

    if not all(
        isfinite(x)
        for x in (nominal, reserve, total, unusable)
    ):
        raise MissionNumericalError(
            "Propellant allowances exceed the numerical range."
        )

    if total >= takeoff_mass_kg:
        raise MissionInfeasibleError(
            "Loaded propellant leaves no positive dry aircraft mass."
        )

    scale = total / nominal if nominal > 0 else 0.0

    limitations = [
        "Independent engine banks; VTOL minimum throttle "
        "unspecified (assumed zero).",
        "No climb/descent trajectory, boiloff, or installation "
        "performance losses beyond inputs.",
        "Reserves/unusable retain nominal consumption-weighted "
        "methane/oxygen composition.",
    ]

    needs_transition = (
        (
            m.takeoff_hover_s
            + m.landing_hover_s
            + m.transition_hover_s
            > 0
        )
        and (m.cruise_range_m > 0 or m.loiter_time_s > 0)
    )

    if needs_transition:
        limitations.append(
            "Transition duration is an equivalent budget; "
            "trajectory feasibility is unverified."
        )

    return MissionResult(
        nominal,
        reserve,
        unusable,
        total,
        amounts["cruise"],
        amounts["vtol"],
        amounts["transition"],
        amounts["loiter"],
        methane_nominal * scale,
        oxygen_nominal * scale,
        mass,
        tuple(history),
        tuple(sorted(violations)),
        tuple(limitations),
        thrust_margin,
        throttle_margin,
        vtol_tw,
        hover_margin,
        not needs_transition,
        cruise_initial,
        cruise_final,
    )