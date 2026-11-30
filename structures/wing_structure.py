"""Uniform cantilever spar-cap estimate; SI throughout, not an FEA model.

All aircraft limit lift n*m*g is distributed uniformly over projected span b.
Each half-wing has length l=b/2, load w=n*m*g/b and root moment w*l²/2.
Ultimate loads are SF times limit loads. Two constant-area caps separated
by h carry bending: stress=M/(A*h), I=A*h²/2. Euler-Bernoulli tip deflection
at LIMIT load is w*l⁴/(8*E*I). Mass is four caps plus explicit secondary
structure areal allowance.

No shear, buckling, torsion, joints or fatigue verification is implied.
Geometry and loading assumptions require review.
"""
from dataclasses import dataclass
from math import isfinite, ulp

from aircraft_sizing.sizing_inputs import (
    StructureInputs,
    _positive,
    _fraction,
)
from aerodynamics.wing_geometry import WingGeometry


@dataclass(frozen=True)
class WingStructureAssumptions:
    # Illustrative engineering allowances, not material correlations.
    beam_depth_fraction: float = 0.8
    minimum_cap_area_m2: float = 1e-5
    secondary_mass_kg_m2: float = 3.0
    max_tip_deflection_semispan: float = 0.1

    def __post_init__(self) -> None:
        _fraction(
            "beam_depth_fraction", self.beam_depth_fraction
        )

        for name in (
            "minimum_cap_area_m2",
            "max_tip_deflection_semispan",
        ):
            _positive(name, getattr(self, name))

        _positive(
            "secondary_mass_kg_m2",
            self.secondary_mass_kg_m2,
            allow_zero=True,
        )


@dataclass(frozen=True)
class WingStructureResult:
    mass_kg: float
    limit_load_n: float
    ultimate_load_n: float
    root_limit_moment_nm: float
    root_ultimate_moment_nm: float
    cap_area_m2: float
    beam_depth_m: float
    second_moment_m4: float
    ultimate_stress_pa: float
    stress_margin: float
    limit_tip_deflection_m: float
    deflection_margin_m: float
    feasible: bool
    stress_required_cap_area_m2: float
    stiffness_required_cap_area_m2: float


def estimate_wing_structure(
    mass_kg: float,
    gravity_m_s2: float,
    geometry: WingGeometry,
    structure: StructureInputs,
    thickness_chord_ratio: float | None,
    assumptions: WingStructureAssumptions | None = None,
) -> WingStructureResult:
    """Return wing mass, load/stress/deflection estimates and margins.

    Beam depth uses the smallest chord times t/c times depth fraction.
    This constant-depth idealization has no sweep/dihedral correction and
    neglects wing self-weight relief; uniform lift is not universally
    conservative.

    Allowable stress is interpreted as an ultimate material allowable;
    safety factor is applied to load once. Both stress and limit-load tip
    deflection size the caps. Positive margins pass represented checks only.
    """
    _positive("mass_kg", mass_kg)
    _positive("gravity_m_s2", gravity_m_s2)

    if structure.limit_load_factor < 1:
        raise ValueError(
            "limit_load_factor must be at least 1 "
            "for wing-supported flight."
        )

    if thickness_chord_ratio is None:
        raise NotImplementedError(
            "Wing spar estimate requires thickness_chord_ratio."
        )

    _fraction("thickness_chord_ratio", thickness_chord_ratio)

    if assumptions is not None and not isinstance(
        assumptions, WingStructureAssumptions
    ):
        raise TypeError(
            "assumptions must be WingStructureAssumptions or None."
        )

    a = assumptions or WingStructureAssumptions()
    length = geometry.semispan_m
    depth = (
        min(geometry.root_chord_m, geometry.tip_chord_m)
        * thickness_chord_ratio
        * a.beam_depth_fraction
    )
    _positive("beam_depth_m", depth)

    limit_load = (
        mass_kg * gravity_m_s2 * structure.limit_load_factor
    )
    line_load = limit_load / geometry.span_m
    moment_limit = line_load * length**2 / 2
    moment_ultimate = moment_limit * structure.safety_factor

    deflection_allowable = (
        a.max_tip_deflection_semispan * length
    )
    stress_area = (
        moment_ultimate
        / (structure.allowable_stress_pa * depth)
    )

    # Substitute I=A*h²/2 into delta=w*l⁴/(8*E*I), then solve for A.
    stiffness_area = (
        line_load
        * length**4
        / (
            4
            * structure.youngs_modulus_pa
            * depth**2
            * deflection_allowable
        )
    )

    # Relative arithmetic padding avoids negative boundary margins caused
    # by roundoff. This is not an engineering safety factor.
    cap_area = max(
        a.minimum_cap_area_m2,
        stress_area,
        stiffness_area,
    ) * (1 + 16 * ulp(1.0))

    inertia = cap_area * depth**2 / 2
    stress = moment_ultimate / (cap_area * depth)

    deflection = (
        line_load
        * length**4
        / (8 * structure.youngs_modulus_pa * inertia)
    )
    mass = (
        4
        * length
        * cap_area
        * structure.material_density_kg_m3
        + a.secondary_mass_kg_m2 * geometry.area_m2
    )

    stress_margin = structure.allowable_stress_pa / stress - 1
    deflection_margin = deflection_allowable - deflection

    if not all(
        isfinite(x) and x > 0
        for x in (
            mass,
            stress,
            deflection,
            inertia,
            cap_area,
            stress_area,
            stiffness_area,
        )
    ):
        raise ArithmeticError(
            "Non-finite wing structural estimate."
        )

    return WingStructureResult(
        mass,
        limit_load,
        limit_load * structure.safety_factor,
        moment_limit,
        moment_ultimate,
        cap_area,
        depth,
        inertia,
        stress,
        stress_margin,
        deflection,
        deflection_margin,
        stress_margin >= 0 and deflection_margin >= 0,
        stress_area,
        stiffness_area,
    )