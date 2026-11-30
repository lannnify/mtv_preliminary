"""Physical component mass distribution; mission depletion lives elsewhere.

CG uses r_CG=sum(m*r)/sum(m). Inertia uses the parallel-axis theorem
I_CG=sum(I_local + m*((d.d)*identity - outer(d,d))).

Positions are body-axis metres. Each intrinsic tensor is about that
component's OWN CG in axes parallel to the common body axes; rotate CAD
tensors before supplying them. Inertia tensors use kg*m².

Missing data remain unavailable. An explicitly supplied zero intrinsic
tensor requests the point-mass approximation; it is never assumed.
"""
from dataclasses import dataclass

import numpy as np

from aircraft_sizing.sizing_inputs import (
    _positive,
    _nonempty_text,
)


@dataclass(frozen=True)
class MassItem:
    name: str
    mass_kg: float
    category: str  # dry, payload, or propellant
    position_m: tuple[float, float, float] | None = None
    intrinsic_inertia_kg_m2: tuple[tuple[float, ...], ...] | None = None

    def __post_init__(self) -> None:
        _nonempty_text("name", self.name)
        _positive("mass_kg", self.mass_kg, allow_zero=True)

        if self.category not in {"dry", "payload", "propellant"}:
            raise ValueError(
                "category must be dry, payload or propellant."
            )

        if self.position_m is not None:
            p = np.asarray(self.position_m, dtype=float)

            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError(
                    "position_m must contain three finite coordinates."
                )

            object.__setattr__(
                self,
                "position_m",
                tuple(float(v) for v in p),
            )

        if self.intrinsic_inertia_kg_m2 is not None:
            t = np.asarray(
                self.intrinsic_inertia_kg_m2, dtype=float
            )

            if t.shape != (3, 3) or not np.isfinite(t).all():
                raise ValueError(
                    "Intrinsic inertia must be a finite "
                    "symmetric 3x3 tensor."
                )

            tensor_scale = float(np.max(np.abs(t)))
            symmetry_tolerance = (
                32 * np.finfo(float).eps * tensor_scale
            )

            if np.max(np.abs(t - t.T)) > symmetry_tolerance:
                raise ValueError(
                    "Intrinsic inertia must be symmetric "
                    "in common body axes."
                )

            if self.mass_kg == 0 and np.any(t != 0):
                raise ValueError(
                    "A zero-mass component cannot have "
                    "nonzero intrinsic inertia."
                )

            eig = np.linalg.eigvalsh(t)
            tolerance = (
                32
                * np.finfo(float).eps
                * float(np.max(np.abs(eig)))
            )

            if (
                eig[0] < -tolerance
                or 2 * eig[-1] > sum(eig) + tolerance
            ):
                raise ValueError(
                    "Inertia principal moments must be "
                    "nonnegative and physical."
                )

            object.__setattr__(
                self,
                "intrinsic_inertia_kg_m2",
                tuple(
                    tuple(float(v) for v in row)
                    for row in t
                ),
            )


@dataclass(frozen=True)
class MassProperties:
    total_mass_kg: float
    dry_mass_kg: float
    payload_mass_kg: float
    propellant_mass_kg: float
    cg_m: tuple[float, float, float] | None
    inertia_cg_kg_m2: tuple[tuple[float, ...], ...] | None
    longitudinal_balance_pass: bool | None


def assemble_mass_properties(
    items: tuple[MassItem, ...],
    *,
    cg_x_bounds_m: tuple[float, float] | None = None,
) -> MassProperties:
    """Aggregate masses; supplied x-CG bounds enable balance checks."""
    if not all(isinstance(item, MassItem) for item in items):
        raise TypeError("Every item must be MassItem.")

    if len({item.name for item in items}) != len(items):
        raise ValueError(
            "Component names must be unique to prevent "
            "accidental duplication."
        )

    if cg_x_bounds_m is not None:
        bounds = np.asarray(cg_x_bounds_m, dtype=float)

        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or bounds[0] > bounds[1]
        ):
            raise ValueError(
                "CG bounds must be finite and ordered."
            )

    masses = {
        key: sum(
            i.mass_kg for i in items if i.category == key
        )
        for key in ("dry", "payload", "propellant")
    }
    total = sum(masses.values())

    if not np.isfinite(total):
        raise ArithmeticError("Non-finite aggregate mass.")

    _positive("total_mass_kg", total)

    active = tuple(i for i in items if i.mass_kg > 0)
    cg = inertia = balance = None

    if all(i.position_m is not None for i in active):
        # Normalize first to avoid unnecessary m*r overflow.
        with np.errstate(over="raise", invalid="raise"):
            center = sum(
                (
                    (i.mass_kg / total)
                    * np.asarray(i.position_m)
                    for i in active
                ),
                np.zeros(3),
            )

        if not np.isfinite(center).all():
            raise ArithmeticError(
                "Non-finite aircraft center of gravity."
            )

        cg = tuple(float(v) for v in center)

        if cg_x_bounds_m is not None:
            balance = (
                cg_x_bounds_m[0] <= cg[0] <= cg_x_bounds_m[1]
            )

        if all(
            i.intrinsic_inertia_kg_m2 is not None
            for i in active
        ):
            tensor = np.zeros((3, 3))

            with np.errstate(over="raise", invalid="raise"):
                for item in active:
                    d = np.asarray(item.position_m) - center
                    tensor += (
                        np.asarray(
                            item.intrinsic_inertia_kg_m2
                        )
                        + item.mass_kg
                        * (
                            np.dot(d, d) * np.eye(3)
                            - np.outer(d, d)
                        )
                    )

            if not np.isfinite(tensor).all():
                raise ArithmeticError(
                    "Non-finite aircraft inertia tensor."
                )

            inertia = tuple(
                tuple(float(v) for v in row)
                for row in tensor
            )

    return MassProperties(
        total,
        masses["dry"],
        masses["payload"],
        masses["propellant"],
        cg,
        inertia,
        balance,
    )