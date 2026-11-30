"""Station-loft outer geometry; SI units, x aft, y right, z up.

All coordinates use one vehicle datum. Sections remain parallel to yz.
Width, height and section centers vary linearly between stations. A
single superellipse exponent defines the body: 2 = ellipse, >2 = rounded
box, 1 = diamond, None = rectangle. Only end stations may be points.
Finite end sections have flat closing caps. This is geometric sizing,
not a shell, structural-mass, internal-volume or aerodynamic model.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import copysign, cos, fsum, gamma, hypot, isfinite, log, log1p, pi, sin

from aircraft_sizing.sizing_inputs import (
    _nonempty_text, _number, _positive, _positive_integer,
)

Vector3 = tuple[float, float, float]


def vector3(name: str, values) -> Vector3:
    values = tuple(values)
    if len(values) != 3:
        raise ValueError(f"{name} must have three coordinates.")
    for value in values:
        _number(name, value)
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class Box:
    """Axis-aligned envelope; size order is length, width, height."""
    center_m: Vector3
    size_m: Vector3

    def __post_init__(self):
        object.__setattr__(self, "center_m", vector3("center_m", self.center_m))
        object.__setattr__(self, "size_m", vector3("size_m", self.size_m))
        for value in self.size_m:
            _positive("box dimension", value)
        if not all(isfinite(v) for v in self.lower_m + self.upper_m):
            raise ValueError("Box bounds must be finite.")
        if any(a >= b for a, b in zip(self.lower_m, self.upper_m)):
            raise ValueError("Box dimensions are below coordinate resolution.")

    @property
    def lower_m(self) -> Vector3:
        return tuple(c - s / 2 for c, s in zip(self.center_m, self.size_m))

    @property
    def upper_m(self) -> Vector3:
        return tuple(c + s / 2 for c, s in zip(self.center_m, self.size_m))

    @property
    def volume_m3(self) -> float:
        value = self.size_m[0] * self.size_m[1] * self.size_m[2]
        _positive("box volume", value)
        return value

    def expanded(self, clearance_m: float) -> Box:
        """Reserve clearance_m on EACH side, including the x ends."""
        _positive("clearance_m", clearance_m, allow_zero=True)
        return Box(self.center_m, tuple(s + 2 * clearance_m for s in self.size_m))

    def contains(self, other: Box) -> bool:
        return all(
            a <= c and d <= b
            for a, b, c, d in zip(
                self.lower_m, self.upper_m, other.lower_m, other.upper_m
            )
        )

    def overlaps(self, other: Box) -> bool:
        """Positive-volume intersection; face/edge contact is permitted."""
        return all(
            max(a, c) < min(b, d)
            for a, b, c, d in zip(
                self.lower_m, self.upper_m, other.lower_m, other.upper_m
            )
        )


@dataclass(frozen=True)
class FuselageStation:
    x_m: float
    width_m: float
    height_m: float
    center_y_m: float = 0.0
    center_z_m: float = 0.0

    def __post_init__(self):
        for name in ("x_m", "center_y_m", "center_z_m"):
            _number(name, getattr(self, name))
        for name in ("width_m", "height_m"):
            _positive(name, getattr(self, name), allow_zero=True)
        if (self.width_m == 0) != (self.height_m == 0):
            raise ValueError("A point station needs both width and height zero.")
        for center, size in ((self.center_y_m, self.width_m),
                             (self.center_z_m, self.height_m)):
            lo, hi = center - size / 2, center + size / 2
            if not isfinite(lo) or not isfinite(hi):
                raise ValueError("Station bounds must be finite.")
            if size > 0 and lo >= hi:
                raise ValueError("Section size is below coordinate resolution.")


@dataclass(frozen=True)
class FitResult:
    status: str  # inside, outside, unresolved
    reason: str


@dataclass(frozen=True)
class FuselageProperties:
    length_m: float
    max_width_m: float
    max_height_m: float
    volume_m3: float
    volume_centroid_m: Vector3
    max_section_area_m2: float
    lateral_area_m2: float
    closed_area_m2: float
    bounds_m: tuple[Vector3, Vector3]


@dataclass(frozen=True)
class Fuselage:
    name: str
    stations: tuple[FuselageStation, ...]
    exponent: float | None = 2.0

    def __post_init__(self):
        _nonempty_text("name", self.name)
        object.__setattr__(self, "stations", tuple(self.stations))
        if len(self.stations) < 2 or not all(
            isinstance(s, FuselageStation) for s in self.stations
        ):
            raise ValueError("Supply at least two FuselageStation objects.")
        if self.exponent is not None:
            _positive("exponent", self.exponent)
            if self.exponent < 1:
                raise ValueError("Exponent must be at least one (convex section).")
        for a, b in zip(self.stations, self.stations[1:]):
            _positive("station spacing", b.x_m - a.x_m)
        if any(s.width_m == 0 for s in self.stations[1:-1]):
            raise ValueError("Only the first and last stations may be points.")
        if not any(s.width_m > 0 for s in self.stations):
            raise ValueError("The body must enclose positive volume.")

    def section(self, x_m: float) -> FuselageStation:
        _number("x_m", x_m)
        if not self.stations[0].x_m <= x_m <= self.stations[-1].x_m:
            raise ValueError("Requested section is outside the body.")
        for a, b in zip(self.stations, self.stations[1:]):
            if x_m <= b.x_m:
                t = (x_m - a.x_m) / (b.x_m - a.x_m)
                # Weighted interpolation avoids overflowing b - a for offsets.
                return FuselageStation(x_m, *(
                    (1 - t) * getattr(a, name) + t * getattr(b, name)
                    for name in (
                        "width_m", "height_m", "center_y_m", "center_z_m"
                    )
                ))
        raise RuntimeError("No section interval found.")

    def section_area(self, s: FuselageStation) -> float:
        coefficient = 1.0 if self.exponent is None else (
            gamma(1 + 1 / self.exponent) ** 2 / gamma(1 + 2 / self.exponent)
        )
        area = coefficient * s.width_m * s.height_m
        _positive("section area", area, allow_zero=True)
        return area

    def resized(self, length_m: float, width_m: float, height_m: float) -> Fuselage:
        """Scale about first center to requested length/max section sizes.

        Existing bay and payload objects do not move; rerun layout checks.
        """
        for value in (length_m, width_m, height_m):
            _positive("requested body dimension", value)
        first = self.stations[0]
        sx = length_m / (self.stations[-1].x_m - first.x_m)
        sy = width_m / max(s.width_m for s in self.stations)
        sz = height_m / max(s.height_m for s in self.stations)
        return Fuselage(self.name, tuple(
            FuselageStation(
                first.x_m + (s.x_m - first.x_m) * sx,
                s.width_m * sy, s.height_m * sz,
                first.center_y_m + (s.center_y_m - first.center_y_m) * sy,
                first.center_z_m + (s.center_z_m - first.center_z_m) * sz,
            ) for s in self.stations
        ), self.exponent)

    def check_box(self, box: Box, *, max_depth: int = 12) -> FitResult:
        """Certify the WHOLE envelope, not just selected x samples.

        On a linear station interval, each normalized corner coordinate
        is a maximum of fractional-linear functions with positive
        denominators; its maximum is at an endpoint. Combining the two
        endpoint maxima gives a conservative section-norm upper bound.
        Subdivision tightens that bound. An unresolved interval FAILS
        certification. A 1e-12 normalized roundoff allowance is used.
        """
        if not isinstance(box, Box):
            raise TypeError("box must be Box.")
        _positive_integer("max_depth", max_depth)
        if max_depth > 20:
            raise ValueError("max_depth must not exceed 20.")
        low, high = box.lower_m[0], box.upper_m[0]
        if low < self.stations[0].x_m or high > self.stations[-1].x_m:
            return FitResult("outside", "Envelope exceeds body x limits.")

        def ratios(x):
            s = self.section(x)
            if s.width_m == 0:
                return (float("inf"), float("inf"))
            return (
                (abs(box.center_m[1] - s.center_y_m) + box.size_m[1] / 2)
                / (s.width_m / 2),
                (abs(box.center_m[2] - s.center_z_m) + box.size_m[2] / 2)
                / (s.height_m / 2),
            )

        def fits(q):
            if max(q) > 1 + 1e-12:
                return False
            if self.exponent is None:
                return True
            if max(q) > 1 and self.exponent * log(max(q)) > log1p(1e-12):
                return False  # Avoid overflow for very large exponents.
            return fsum(v ** self.exponent for v in q) <= 1 + 1e-12

        cuts = [low] + [s.x_m for s in self.stations if low < s.x_m < high] + [high]
        pending = [(a, b, 0) for a, b in zip(cuts, cuts[1:])]
        unresolved = False
        while pending:
            a, b, depth = pending.pop()
            qa, qb = ratios(a), ratios(b)
            if not fits(qa) or not fits(qb):
                return FitResult("outside", f"Section near x={a:g}..{b:g} m fails.")
            if fits(tuple(max(u, v) for u, v in zip(qa, qb))):
                continue
            if depth == max_depth:
                unresolved = True
            else:
                mid = a + (b - a) / 2
                pending.extend(((a, mid, depth + 1), (mid, b, depth + 1)))
        if unresolved:
            return FitResult("unresolved", "Containment could not be certified.")
        return FitResult("inside", "Entire envelope lies within the outer loft.")

    def properties(
        self, *, perimeter_panels: int = 128, axial_panels_per_segment: int = 4
    ) -> FuselageProperties:
        """Exact polynomial volume/centroid; tessellated lateral area.

        Refine BOTH panel counts for a surface-area convergence check.
        Volume centroid describes uniform enclosed volume, not shell CG.
        Maximum section area is not generally the projected frontal area.
        """
        _positive_integer("perimeter_panels", perimeter_panels)
        _positive_integer("axial_panels_per_segment", axial_panels_per_segment)
        if perimeter_panels < 8 or perimeter_panels % 4:
            raise ValueError("perimeter_panels must be a multiple of four >= 8.")
        samples, areas = [], []
        for a, b in zip(self.stations, self.stations[1:]):
            dx = b.x_m - a.x_m
            mid = self.section(a.x_m + dx / 2)
            for s, weight in ((a, 1), (mid, 4), (b, 1)):
                samples.append((self.section_area(s) * (dx / 6) * weight, s))
            areas.extend((self.section_area(a), self.section_area(b)))
            dw, dh = b.width_m - a.width_m, b.height_m - a.height_m
            quadratic = dw * dh
            if quadratic < 0:
                t = -(a.width_m * dh + a.height_m * dw) / (2 * quadratic)
                if 0 < t < 1:
                    areas.append(self.section_area(self.section(a.x_m + t * dx)))
        volume = fsum(w for w, _ in samples)
        _positive("enclosed volume", volume)
        centroid = tuple(fsum(
            (w / volume) * getattr(s, key) for w, s in samples
        ) for key in ("x_m", "center_y_m", "center_z_m"))

        if self.exponent is None:
            outline = ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))
        else:
            outline = []
            axes = ((1., 0.), (0., 1.), (-1., 0.), (0., -1.))
            for j in range(perimeter_panels):
                if j % (perimeter_panels // 4) == 0:
                    outline.append(axes[j // (perimeter_panels // 4)])
                else:
                    t = 2 * pi * j / perimeter_panels
                    outline.append(tuple(
                        copysign(abs(v) ** (2 / self.exponent), v)
                        for v in (cos(t), sin(t))
                    ))

        def ring(s):
            return tuple((s.x_m, s.center_y_m + s.width_m * u / 2,
                          s.center_z_m + s.height_m * v / 2) for u, v in outline)

        def triangle(p, q, r):
            u = tuple(b - a for a, b in zip(p, q))
            v = tuple(b - a for a, b in zip(p, r))
            return hypot(u[1] * v[2] - u[2] * v[1],
                         u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]) / 2

        facets = []
        for a, b in zip(self.stations, self.stations[1:]):
            previous = ring(a)
            for k in range(1, axial_panels_per_segment + 1):
                x = a.x_m + (b.x_m - a.x_m) * (k / axial_panels_per_segment)
                current = ring(b if k == axial_panels_per_segment else self.section(x))
                for j in range(len(outline)):
                    n = (j + 1) % len(outline)
                    facets.extend((triangle(previous[j], current[j], current[n]),
                                   triangle(previous[j], current[n], previous[n])))
                previous = current
        lateral = fsum(facets)
        closed = lateral + self.section_area(self.stations[0]) + self.section_area(self.stations[-1])
        lower = (self.stations[0].x_m,
                 min(s.center_y_m - s.width_m / 2 for s in self.stations),
                 min(s.center_z_m - s.height_m / 2 for s in self.stations))
        upper = (self.stations[-1].x_m,
                 max(s.center_y_m + s.width_m / 2 for s in self.stations),
                 max(s.center_z_m + s.height_m / 2 for s in self.stations))
        if not all(isfinite(v) for v in centroid + lower + upper + (lateral, closed, max(areas))):
            raise ArithmeticError("Non-finite derived body geometry.")
        return FuselageProperties(
            upper[0] - lower[0], max(s.width_m for s in self.stations),
            max(s.height_m for s in self.stations), volume, centroid,
            max(areas), lateral, closed, (lower, upper),
        )