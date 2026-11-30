"""Payload envelopes, usable rectangular bays and payload mass properties.

SI units in the fuselage's common vehicle frame: x aft, y right, z up.
Usable bays are explicitly prescribed free space, not inferred from the
outer skin. The user reserves structure, tanks, insulation and access
space by selecting these bays. All boxes are axis-aligned; loading paths,
floor strength, restraint loads and aircraft trim are outside this model.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum

from aerodynamics.fuselage_geometry import Box, Fuselage, Vector3, vector3
from aircraft_sizing.sizing_inputs import (
    MissionInputs, _nonempty_text, _positive, _positive_integer,
)
from structures.mass_properties import (
    MassItem, MassProperties, assemble_mass_properties,
)

Tensor3 = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class PayloadBay:
    name: str
    envelope: Box
    max_payload_kg: float | None = None

    def __post_init__(self):
        _nonempty_text("bay name", self.name)
        if not isinstance(self.envelope, Box):
            raise TypeError("Bay envelope must be Box.")
        if self.max_payload_kg is not None:
            _positive("max_payload_kg", self.max_payload_kg, allow_zero=True)


@dataclass(frozen=True)
class PayloadItem:
    name: str
    mass_kg: float
    bay_name: str
    envelope: Box
    cg_m: Vector3 | None = None
    intrinsic_inertia_kg_m2: Tensor3 | None = None
    clearance_m: float = 0.0

    def __post_init__(self):
        _nonempty_text("bay_name", self.bay_name)
        if not isinstance(self.envelope, Box):
            raise TypeError("Payload envelope must be Box.")
        _positive("clearance_m", self.clearance_m, allow_zero=True)
        if self.cg_m is not None:
            object.__setattr__(self, "cg_m", vector3("cg_m", self.cg_m))
        # Reuse the current physical tensor and mass validation.
        item = self.as_mass_item()
        object.__setattr__(self, "cg_m", item.position_m)
        object.__setattr__(self, "intrinsic_inertia_kg_m2", item.intrinsic_inertia_kg_m2)
        if self.cg_m is not None and not all(
            a <= c <= b for a, c, b in zip(
                self.envelope.lower_m, self.cg_m, self.envelope.upper_m
            )
        ):
            raise ValueError("Payload CG must lie in its physical envelope.")
        _ = self.reserved_envelope  # Also validate expanded coordinates.

    @property
    def reserved_envelope(self) -> Box:
        """Each item's clearance shell is exclusive, so shells may not overlap."""
        return self.envelope.expanded(self.clearance_m)

    def as_mass_item(self) -> MassItem:
        """Intrinsic tensor is about own CG in axes parallel to vehicle axes."""
        return MassItem(self.name, self.mass_kg, "payload", self.cg_m,
                        self.intrinsic_inertia_kg_m2)

    @classmethod
    def uniform_box(
        cls, name: str, mass_kg: float, bay_name: str, envelope: Box,
        *, clearance_m: float = 0.0,
    ) -> PayloadItem:
        """Explicitly request a UNIFORM solid-box mass distribution.

        General PayloadItem construction leaves missing CG/inertia unknown.
        The envelope's orientation is already the vehicle orientation.
        """
        if not isinstance(envelope, Box):
            raise TypeError("envelope must be Box.")
        _positive("mass_kg", mass_kg, allow_zero=True)
        length, width, height = envelope.size_m
        moments = tuple(mass_kg / 12 * v for v in (
            width ** 2 + height ** 2,
            length ** 2 + height ** 2,
            length ** 2 + width ** 2,
        ))
        tensor = tuple(tuple(moments[i] if i == j else 0.0 for j in range(3))
                       for i in range(3))
        return cls(name, mass_kg, bay_name, envelope, envelope.center_m,
                   tensor, clearance_m)


@dataclass(frozen=True)
class PayloadLayoutReport:
    passes: bool
    issues: tuple[str, ...]
    payload_mass_kg: float
    physical_envelope_volume_m3: float
    usable_bay_volume_m3: float
    mass_properties: MassProperties | None


@dataclass(frozen=True)
class PayloadLayout:
    bays: tuple[PayloadBay, ...]
    items: tuple[PayloadItem, ...]

    def __post_init__(self):
        object.__setattr__(self, "bays", tuple(self.bays))
        object.__setattr__(self, "items", tuple(self.items))
        if not all(isinstance(b, PayloadBay) for b in self.bays):
            raise TypeError("Every bay must be PayloadBay.")
        if not all(isinstance(i, PayloadItem) for i in self.items):
            raise TypeError("Every payload must be PayloadItem.")
        for label, objects in (("bay", self.bays), ("payload", self.items)):
            if len({o.name for o in objects}) != len(objects):
                raise ValueError(f"Duplicate {label} names are not allowed.")
        names = {b.name for b in self.bays}
        if any(i.bay_name not in names for i in self.items):
            raise ValueError("Every payload must reference an existing bay.")
        _positive("total payload mass", self.total_mass_kg, allow_zero=True)

    @property
    def total_mass_kg(self) -> float:
        return fsum(item.mass_kg for item in self.items)

    def as_mass_items(self) -> tuple[MassItem, ...]:
        """Use instead of an aggregate payload item, avoiding double count."""
        return tuple(item.as_mass_item() for item in self.items)

    def check(
        self, fuselage: Fuselage, *, mission: MissionInputs | None = None,
        mass_tolerance_kg: float = 1e-6, fit_max_depth: int = 12,
    ) -> PayloadLayoutReport:
        """Check packaging and declared mass limits; do not modify inputs.

        'passes' concerns these checks only; unknown bay load ratings are
        not inferred. Invalid/unresolved packaging still reports mass
        properties for diagnosis. An empty/zero-mass payload has no CG.
        """
        if not isinstance(fuselage, Fuselage):
            raise TypeError("fuselage must be Fuselage.")
        if mission is not None and not isinstance(mission, MissionInputs):
            raise TypeError("mission must be MissionInputs or None.")
        _positive("mass_tolerance_kg", mass_tolerance_kg, allow_zero=True)
        _positive_integer("fit_max_depth", fit_max_depth)
        if fit_max_depth > 20:
            raise ValueError("fit_max_depth must not exceed 20.")
        issues = []
        by_name = {bay.name: bay for bay in self.bays}
        for j, bay in enumerate(self.bays):
            result = fuselage.check_box(bay.envelope, max_depth=fit_max_depth)
            if result.status != "inside":
                issues.append(f"Bay {bay.name}: {result.status}: {result.reason}")
            for other in self.bays[j + 1:]:
                if bay.envelope.overlaps(other.envelope):
                    issues.append(f"Bays {bay.name} and {other.name} overlap.")
            loaded = fsum(i.mass_kg for i in self.items if i.bay_name == bay.name)
            if bay.max_payload_kg is not None and loaded > bay.max_payload_kg:
                issues.append(f"Bay {bay.name}: declared payload limit exceeded.")
        for j, item in enumerate(self.items):
            if not by_name[item.bay_name].envelope.contains(item.reserved_envelope):
                issues.append(f"Payload {item.name}: envelope/clearance exceeds its bay.")
            for other in self.items[j + 1:]:
                if item.reserved_envelope.overlaps(other.reserved_envelope):
                    issues.append(f"Payloads {item.name} and {other.name}: reserved envelopes overlap.")
        if mission is not None and abs(self.total_mass_kg - mission.payload_kg) > mass_tolerance_kg:
            issues.append(
                f"Payload total {self.total_mass_kg:g} kg differs from "
                f"MissionInputs.payload_kg={mission.payload_kg:g} kg."
            )
        properties = (assemble_mass_properties(self.as_mass_items())
                      if self.total_mass_kg > 0 else None)
        return PayloadLayoutReport(
            not issues, tuple(issues), self.total_mass_kg,
            fsum(i.envelope.volume_m3 for i in self.items),
            fsum(b.envelope.volume_m3 for b in self.bays), properties,
        )