"""Frozen-input Cartesian sweeps with atomic nested configuration changes.

All selected changes within each dataclass are validated together; mapping
order has no effect. Only converged masses are reported as closed takeoff
masses. Numerical failures retain separate trial masses and no verdict.
"""
from collections.abc import Mapping, Sequence
import csv
from dataclasses import (
    dataclass,
    fields,
    is_dataclass,
    replace,
)
from itertools import product
from pathlib import Path

from aircraft_sizing.sizing_inputs import (
    Sizing,
    WingDesign,
    RocketPropulsion,
)


@dataclass(frozen=True)
class TradePoint:
    parameters: tuple[tuple[str, float], ...]
    status: str
    converged: bool
    feasible: bool | None
    takeoff_mass_kg: float | None
    propellant_kg: float | None
    violations: tuple[str, ...]
    message: str
    result: object | None = None
    trial_mass_kg: float | None = None


def _replace_tree(
    obj: object,
    tree: dict,
) -> object:
    if (
        not is_dataclass(obj)
        or isinstance(obj, type)
    ):
        raise ValueError(
            "Nested parameter path must refer "
            "to a dataclass instance."
        )

    unknown = set(tree) - {
        f.name for f in fields(obj)
    }

    if unknown:
        raise ValueError(
            f"Unknown dataclass fields: {sorted(unknown)}"
        )

    changes = {
        name: (
            _replace_tree(getattr(obj, name), value)
            if isinstance(value, dict)
            else value
        )
        for name, value in tree.items()
    }

    if isinstance(obj, WingDesign):
        alternatives = {
            "wing_loading_n_m2",
            "wing_span_m",
            "wing_area_m2",
        }
    elif isinstance(obj, RocketPropulsion):
        alternatives = {
            "rated_thrust_n",
            "target_vtol_thrust_to_weight",
        }
    else:
        alternatives = set()

    selected = alternatives.intersection(changes)

    if len(selected) > 1:
        raise ValueError(
            "Change only one mutually exclusive "
            "sizing specification."
        )

    if selected:
        changes.update(
            {
                name: None
                for name in alternatives - selected
            }
        )

    return replace(obj, **changes)


def replace_parameters(
    sizing: Sizing,
    updates: Mapping[str, float],
) -> Sizing:
    """Apply all dotted-path changes before validating each frozen dataclass.

    Coupled target/minimum VTOL T/W changes are validated against the final
    pair, never against an intermediate combination of old and new inputs.
    """
    if not isinstance(sizing, Sizing):
        raise TypeError("sizing must be Sizing.")

    tree = {}

    for path, value in updates.items():
        if (
            not isinstance(path, str)
            or any(not p for p in path.split("."))
        ):
            raise ValueError(
                "Parameter paths need nonempty field names."
            )

        parts = path.split(".")
        node = tree

        for part in parts[:-1]:
            if (
                part in node
                and not isinstance(node[part], dict)
            ):
                raise ValueError(
                    f"Conflicting parameter paths at {path}."
                )

            node = node.setdefault(part, {})

        if parts[-1] in node:
            raise ValueError(
                f"Conflicting parameter paths at {path}."
            )

        node[parts[-1]] = value

    return _replace_tree(sizing, tree)


def run_trade_study(
    baseline: Sizing,
    sweeps: Mapping[str, Sequence[float]],
    *,
    component_assumptions=None,
) -> tuple[TradePoint, ...]:
    """Run a deterministic grid; preserve numerical and physical statuses.

    Solver ValueError is reserved for invalid engineer inputs.
    Trial exhaustion and numerical failure are returned as structured
    statuses, not relabeled.
    """
    from aircraft_sizing.weight_closure import solve_weight_closure

    if not isinstance(baseline, Sizing):
        raise TypeError("baseline must be Sizing.")

    if not sweeps or any(
        len(values) == 0
        for values in sweeps.values()
    ):
        raise ValueError(
            "Supply at least one nonempty parameter range."
        )

    paths = tuple(sweeps)
    alternatives = {
        "wing.wing_loading_n_m2",
        "wing.wing_span_m",
        "wing.wing_area_m2",
    }

    if len(alternatives.intersection(paths)) > 1:
        raise ValueError(
            "Sweep only one wing sizing specification."
        )

    if {
        "rocket.rated_thrust_n",
        "rocket.target_vtol_thrust_to_weight",
    }.issubset(paths):
        raise ValueError(
            "Sweep only one VTOL thrust specification."
        )

    points = []

    for combination in product(
        *(sweeps[p] for p in paths)
    ):
        params = tuple(zip(paths, combination))

        try:
            config = replace_parameters(
                baseline, dict(params)
            )
        except (ValueError, TypeError) as exc:
            points.append(
                TradePoint(
                    params,
                    "invalid_input",
                    False,
                    None,
                    None,
                    None,
                    (),
                    str(exc),
                )
            )
            continue

        try:
            result = solve_weight_closure(
                config,
                component_assumptions=component_assumptions,
            )
        except ValueError as exc:
            points.append(
                TradePoint(
                    params,
                    "invalid_input",
                    False,
                    None,
                    None,
                    None,
                    (),
                    str(exc),
                )
            )
            continue
        except NotImplementedError as exc:
            points.append(
                TradePoint(
                    params,
                    "unsupported_model",
                    False,
                    None,
                    None,
                    None,
                    (),
                    str(exc),
                )
            )
            continue

        violations = tuple(
            c.name
            for c in result.constraints
            if c.passed is False
        )
        closed = (
            result.takeoff_mass_kg
            if result.converged
            else None
        )
        propellant = (
            result.mission.total_propellant_kg
            if (
                result.converged
                and result.mission is not None
            )
            else None
        )

        points.append(
            TradePoint(
                params,
                result.status,
                result.converged,
                result.feasible,
                closed,
                propellant,
                violations,
                result.message,
                result,
                (
                    result.takeoff_mass_kg
                    if not result.converged
                    else None
                ),
            )
        )

    return tuple(points)


def write_trade_csv(
    points: Sequence[TradePoint],
    path: str | Path,
) -> None:
    """Export closed masses [kg] separately from nonconverged trial masses."""
    if not points:
        raise ValueError("No trade points to export.")

    names = tuple(
        name for name, _ in points[0].parameters
    )

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.writer(stream)

        writer.writerow(
            (
                *names,
                "status",
                "converged",
                "feasible",
                "takeoff_mass_kg",
                "propellant_kg",
                "trial_mass_kg",
                "violations",
                "message",
            )
        )

        for point in points:
            writer.writerow(
                (
                    *(
                        dict(point.parameters).get(n)
                        for n in names
                    ),
                    point.status,
                    point.converged,
                    point.feasible,
                    point.takeoff_mass_kg,
                    point.propellant_kg,
                    point.trial_mass_kg,
                    "; ".join(point.violations),
                    point.message,
                )
            )


def plot_trade(
    points: Sequence[TradePoint],
    parameter: str,
    unit: str,
):
    """Plot converged masses only; do not show/save or plot failed trials.

    Converged but infeasible balances remain distinguished by status.
    """
    closed = [
        p
        for p in points
        if p.converged and p.takeoff_mass_kg is not None
    ]

    if not closed:
        raise ValueError(
            "No converged takeoff masses to plot."
        )

    if any(
        parameter not in dict(p.parameters)
        for p in closed
    ):
        raise ValueError(
            "Requested parameter is absent "
            "from the trade points."
        )

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    for status in sorted(
        {p.status for p in closed}
    ):
        subset = [
            p for p in closed if p.status == status
        ]
        ax.scatter(
            [
                dict(p.parameters)[parameter]
                for p in subset
            ],
            [p.takeoff_mass_kg for p in subset],
            label=status,
        )

    ax.set(
        xlabel=f"{parameter} [{unit}]",
        ylabel="Converged takeoff mass [kg]",
    )
    ax.grid(True)
    ax.legend()
    fig.tight_layout()

    return fig