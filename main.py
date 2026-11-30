"""Run the assumed rocket-only MTV baseline after manual integration.

python main.py [--no-gui] [--trade] [--plot] [--trade-csv PATH]

NumPy/pandas are required by protected modules. Matplotlib is optional.
A Tkinter results window opens by default; --no-gui keeps console-only runs.
No computation, window, or file export occurs on import.
Body dimensions and cargo positions are configured in baseline_vehicle().
"""
import argparse
from dataclasses import dataclass
import math
import sys
import textwrap

from aircraft_sizing.sizing_inputs import (
    MissionInputs,
    WingDesign,
    RocketPropulsion,
    RocketCruise,
    Aerodynamics,
    FlightConstraints,
    StructureInputs,
    SolverSettings,
    Sizing,
)
from aircraft_sizing.weight_closure import (
    SizingResult,
    solve_weight_closure,
)
from aerodynamics.fuselage_geometry import (
    Box,
    Fuselage,
    FuselageProperties,
    FuselageStation,
)
from aircraft_sizing.payload_layout import (
    PayloadBay,
    PayloadItem,
    PayloadLayout,
    PayloadLayoutReport,
)


@dataclass(frozen=True)
class VehicleResults:
    """One evaluated geometry/layout snapshot shared by all presentations."""

    fuselage: Fuselage
    payload_layout: PayloadLayout
    fuselage_properties: FuselageProperties
    payload_report: PayloadLayoutReport


def baseline_vehicle() -> tuple[Fuselage, PayloadLayout]:
    """Illustrative 10 m cargo body and two 550 kg uniform packages.

    Dimensions, usable space, clearance and bay mass rating are assumptions.
    All coordinates use one vehicle datum: x aft, y right, z up, in metres.
    Edit these stations, bays and items to configure another arrangement.
    """
    fuselage = Fuselage(
        "illustrative cargo body",
        (
            FuselageStation(0, 0, 0),
            FuselageStation(2, 4, 3),
            FuselageStation(8, 4, 3),
            FuselageStation(10, 0, 0),
        ),
        exponent=4,
    )

    bay = PayloadBay(
        "cargo",
        Box((5, 0, 0), (6, 2.2, 2)),
        max_payload_kg=1100,
    )

    layout = PayloadLayout(
        bays=(bay,),
        items=(
            PayloadItem.uniform_box(
                "forward package",
                550,
                "cargo",
                Box((3.2, 0, 0), (2, 1.8, 1.6)),
                clearance_m=0.1,
            ),
            PayloadItem.uniform_box(
                "aft package",
                550,
                "cargo",
                Box((6.8, 0, 0), (2, 1.8, 1.6)),
                clearance_m=0.1,
            ),
        ),
    )
    return fuselage, layout


def evaluate_vehicle(
    sizing: Sizing,
    fuselage: Fuselage,
    layout: PayloadLayout,
) -> VehicleResults:
    """Evaluate packaging against the prescribed mission, without mutation.

    A mass mismatch is reported as a failed check. Weight closure continues
    to use MissionInputs.payload_kg, with no extra payload mass added.
    """
    return VehicleResults(
        fuselage,
        layout,
        fuselage.properties(),
        layout.check(fuselage, mission=sizing.mission),
    )


def baseline_sizing() -> Sizing:
    """1100 kg/300 km/150 m/s requirements; other values are assumptions.

    In particular: Isp350 s, CD0=.035, e=.8, CLmax1.2, empty fraction.45,
    wing loading80 N/m², independent engines and equivalent hover times.
    Material values are illustrative; default empirical mass does not use them.
    """
    return Sizing(
        mission=MissionInputs(
            1100,
            300_000,
            150,
            1000,
            30,
            30,
            30,
            0,
            0.10,
            0.02,
            takeoff_altitude_m=0,
            landing_altitude_m=0,
        ),
        wing=WingDesign(
            "unspecified; prescribed coefficients",
            12,
            0.5,
            0,
            3,
            0,
            wing_loading_n_m2=80,
            thickness_chord_ratio=0.12,
        ),
        rocket=RocketPropulsion(
            4,
            350,
            None,
            50e6,
            3.5,
            0.95,
            1.5,
            1.2,
            0,
        ),
        rcruise=RocketCruise(
            2,
            350,
            2000,
            3.5,
            0.95,
            0.1,
        ),
        aero=Aerodynamics(0.035, 1.2, 0.8),
        constraints=FlightConstraints(1.3, 0.7, 300),
        solver=SolverSettings(
            5000,
            tolerance=1e-7,
            max_iter=250,
            relaxation=0.6,
        ),
        structure=StructureInputs(
            "illustrative aluminum-like material",
            0.45,
            2700,
            150e6,
            70e9,
            2.5,
            1.5,
        ),
    )


@dataclass(frozen=True)
class ReportSection:
    """Presentation data shared by the console and desktop viewer."""

    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.headers or any(
            len(row) != len(self.headers) for row in self.rows
        ):
            raise ValueError("Every report row must match its column headings.")


def _number_text(value: float | None, places: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "Unavailable"
    return f"{value:,.{places}f}"


def _margin_text(value: float | None) -> str:
    return "--" if value is None else f"{value:.12g}"


def _verdict(value: bool | None) -> str:
    return "Yes" if value is True else "No" if value is False else "Undetermined"


def _vector_text(values, places: int = 3) -> str:
    if values is None:
        return "Unavailable"
    return "(" + ", ".join(_number_text(v, places) for v in values) + ")"


def _vehicle_sections(
    vehicle: VehicleResults,
    sizing: Sizing | None,
    start: int,
) -> tuple[ReportSection, ...]:
    """Present the evaluated snapshot; all calculations use raw inputs."""
    sections = []

    def add(title, headers, rows, notes=()):
        sections.append(
            ReportSection(
                f"{start + len(sections)}. {title}",
                tuple(headers),
                tuple(tuple(str(cell) for cell in row) for row in rows),
                tuple(notes),
            )
        )

    body = vehicle.fuselage
    geometry = vehicle.fuselage_properties
    layout = vehicle.payload_layout
    payload = vehicle.payload_report

    shape = (
        "rectangle"
        if body.exponent is None
        else f"superellipse, exponent {body.exponent:g}"
    )

    add(
        "Fuselage geometry",
        ("Quantity", "Value", "Units"),
        [
            ("Body", body.name, ""),
            ("Section shape", shape, ""),
            ("Length", _number_text(geometry.length_m), "m"),
            ("Maximum section width", _number_text(geometry.max_width_m), "m"),
            ("Maximum section height", _number_text(geometry.max_height_m), "m"),
            ("Enclosed outer volume", _number_text(geometry.volume_m3), "m^3"),
            ("Maximum section area", _number_text(geometry.max_section_area_m2), "m^2"),
            ("Lateral surface area", _number_text(geometry.lateral_area_m2), "m^2"),
            ("Closed surface area", _number_text(geometry.closed_area_m2), "m^2"),
            ("Volume centroid x/y/z", _vector_text(geometry.volume_centroid_m), "m"),
            ("Bounding minimum x/y/z", _vector_text(geometry.bounds_m[0]), "m"),
            ("Bounding maximum x/y/z", _vector_text(geometry.bounds_m[1]), "m"),
        ],
        (
            "Common vehicle frame: x aft, y right, z up; all locations use the same datum.",
            "Width, height and section centers vary linearly. Sections remain parallel to yz.",
            "Surface area uses 128 perimeter panels and 4 axial panels per station interval; "
            "refine both for convergence. Finite end sections have flat caps.",
            "Enclosed volume includes space occupied by structure and systems. "
            "Volume centroid is a geometric centroid, not aircraft or shell CG.",
        ),
    )

    add(
        "Fuselage stations",
        (
            "Station",
            "x [m]",
            "Width [m]",
            "Height [m]",
            "Center y [m]",
            "Center z [m]",
        ),
        [
            (
                i,
                *(
                    _number_text(v)
                    for v in (
                        s.x_m,
                        s.width_m,
                        s.height_m,
                        s.center_y_m,
                        s.center_z_m,
                    )
                ),
            )
            for i, s in enumerate(body.stations, 1)
        ],
    )

    add(
        "Payload bays",
        (
            "Bay",
            "Size L/W/H [m]",
            "Center x/y/z [m]",
            "Usable volume [m^3]",
            "Loaded mass [kg]",
            "Declared limit [kg]",
        ),
        [
            (
                b.name,
                _vector_text(b.envelope.size_m),
                _vector_text(b.envelope.center_m),
                _number_text(b.envelope.volume_m3),
                _number_text(
                    math.fsum(
                        i.mass_kg for i in layout.items if i.bay_name == b.name
                    )
                ),
                _number_text(b.max_payload_kg),
            )
            for b in layout.bays
        ],
        (
            "Bays are explicitly reserved usable space. Select their dimensions to allow "
            "for structure, tanks, insulation and access. Declared limits are inputs, "
            "not calculated floor or restraint strengths.",
        ),
    )

    add(
        "Payload items",
        (
            "Item",
            "Bay",
            "Mass [kg]",
            "Size L/W/H [m]",
            "Center x/y/z [m]",
            "Clearance [m]",
            "CG x/y/z [m]",
            "Intrinsic inertia",
        ),
        [
            (
                i.name,
                i.bay_name,
                _number_text(i.mass_kg),
                _vector_text(i.envelope.size_m),
                _vector_text(i.envelope.center_m),
                _number_text(i.clearance_m),
                _vector_text(i.cg_m),
                "Provided" if i.intrinsic_inertia_kg_m2 is not None else "Unavailable",
            )
            for i in layout.items
        ],
        (
            "Clearance is reserved on every side of each item. Reserved envelopes may touch "
            "but may not overlap. Positions and orientations are prescribed; boxes are axis-aligned.",
            "The baseline explicitly uses uniform solid-box mass distributions. "
            "General PayloadItem construction preserves unknown CG and inertia.",
        ),
    )

    checks = [
        (
            "Packaging and declared mass limits",
            "PASS" if payload.passes else "FAIL",
            "All represented layout checks passed." if payload.passes else "See failures below.",
        )
    ]

    if sizing is not None:
        difference = payload.payload_mass_kg - sizing.mission.payload_kg
        checks.append(
            (
                "Mission payload consistency",
                "PASS" if abs(difference) <= 1e-6 else "FAIL",
                f"Layout minus mission payload = {difference:.9g} kg; tolerance 1e-6 kg.",
            )
        )

    checks.extend(
        (f"Layout issue {i}", "FAIL", text)
        for i, text in enumerate(payload.issues, 1)
    )

    add(
        "Payload layout checks",
        ("Check", "Status", "Details"),
        checks,
        (
            "Containment is checked over the entire bay length. Unresolved containment "
            "does not pass. These checks do not establish loading-path access, "
            "structural capacity or aircraft trim.",
        ),
    )

    properties = payload.mass_properties
    rows = [
        ("Total payload mass", _number_text(payload.payload_mass_kg), "kg"),
        (
            "Sum of physical envelope volumes",
            _number_text(payload.physical_envelope_volume_m3),
            "m^3",
        ),
        ("Sum of usable bay volumes", _number_text(payload.usable_bay_volume_m3), "m^3"),
        (
            "Payload CG x/y/z",
            _vector_text(properties.cg_m if properties else None, 6),
            "m",
        ),
    ]

    tensor = properties.inertia_cg_kg_m2 if properties else None

    for index, axis in enumerate("xyz"):
        rows.append(
            (
                f"Payload inertia row {axis} (x/y/z)",
                _vector_text(tensor[index] if tensor is not None else None, 6),
                "kg*m^2",
            )
        )

    add(
        "Payload mass properties",
        ("Quantity", "Value", "Units"),
        rows,
        (
            "CG and inertia describe the payload only. Intrinsic tensors are about item CGs "
            "in axes parallel to vehicle axes; aggregation uses the parallel-axis theorem.",
            "The mission carries the prescribed payload once. Detailed payload items "
            "describe that distribution; they are not added again to weight closure.",
        ),
    )
    return tuple(sections)


def build_report_sections(
    result: SizingResult,
    sizing: Sizing | None = None,
    trade_points=(),
    *,
    vehicle: VehicleResults | None = None,
) -> tuple[ReportSection, ...]:
    """Organize existing results without changing any sizing calculations."""
    sections: list[ReportSection] = []

    def add(title, headers, rows, notes=()):
        sections.append(
            ReportSection(
                title,
                tuple(headers),
                tuple(tuple(str(cell) for cell in row) for row in rows),
                tuple(notes),
            )
        )

    # 1. Overall run status.
    run_notes = [
        result.message,
        "Computed passes do not establish physical validation. "
        "Displayed values are rounded.",
    ]

    if not result.converged:
        run_notes.append(
            "This run has no closed design. "
            "Available mass budgets describe a trial only."
        )

    run_rows = [
        ("Solver status", result.status),
        ("Numerical convergence", _verdict(result.converged)),
        (
            "Solver constraints passed" if vehicle is not None else "Computed constraints passed",
            _verdict(result.modeled_constraints_passed),
        ),
        (
            "Solver physical feasibility" if vehicle is not None else "Physical feasibility",
            _verdict(result.feasible),
        ),
    ]

    if vehicle is not None:
        payload_pass = vehicle.payload_report.passes
        checks = (result.modeled_constraints_passed, payload_pass)
        combined = (
            False
            if False in checks
            else None
            if not result.converged or None in checks
            else True
        )

        run_rows.extend(
            (
                ("Payload configuration checks", _verdict(payload_pass)),
                ("Combined computed checks", _verdict(combined)),
            )
        )

        if not payload_pass:
            run_notes.append(
                "Payload configuration failed. The solver mass uses the prescribed mission "
                "payload; a closed numerical solution does not resolve the layout failures."
            )

    add("1. Run status", ("Item", "Result"), run_rows, run_notes)

    # 2. Numerical convergence.
    convergence = [("Completed iterations", str(len(result.history)), "")]

    if result.history:
        last = result.history[-1]
        convergence.extend(
            (
                ("Last completed iteration", str(last.iteration), ""),
                ("Last evaluated trial mass", _number_text(last.trial_mass_kg, 6), "kg"),
                ("Calculated required mass", _number_text(last.calculated_mass_kg, 6), "kg"),
                ("Residual: calculated - trial", _number_text(last.residual_kg, 9), "kg"),
                ("Relative residual", f"{last.relative_residual:.9g}", "dimensionless"),
            )
        )

    if sizing is not None:
        convergence.append(
            (
                "Relative residual tolerance",
                f"{sizing.solver.tolerance:.9g}",
                "dimensionless",
            )
        )

    add(
        "2. Convergence details",
        ("Quantity", "Value", "Units"),
        convergence,
        () if result.history else ("No complete mass-closure iteration was returned.",),
    )

    # 3. Aircraft mass budget.
    mass_rows = [("Prescribed payload", _number_text(result.payload_mass_kg))]

    if result.empty is not None:
        mass_rows.insert(0, ("Empty aircraft", _number_text(result.empty.empty_mass_kg)))

    if result.mission is not None:
        mass_rows.append(
            ("Total loaded propellant", _number_text(result.mission.total_propellant_kg))
        )

    mass_rows.append(
        (
            "Closed takeoff mass" if result.converged else "Trial takeoff mass",
            _number_text(result.takeoff_mass_kg),
        )
    )

    mass_notes = [
        "Payload is the prescribed input; "
        "it is never inferred from an unclosed balance."
    ]

    if result.empty is not None:
        mass_notes.append(f"Empty-mass method: {result.empty.method}.")
        mass_notes.extend(
            f"Empty component [{name}]: {_number_text(mass)} kg."
            for name, mass in result.empty.components
        )

    if result.mission is None or result.empty is None:
        mass_notes.append(
            "No complete component/mission snapshot is available for the failed trial."
        )

    add(
        "3. Aircraft mass budget",
        ("Mass category", "Mass [kg]"),
        mass_rows,
        mass_notes,
    )

    # 4. Mission consumption, retained allowances and species.
    propellant_rows = []
    mission_rows = []
    m = result.mission

    if m is not None:
        propellant_rows = [
            (label, _number_text(value), detail)
            for label, value, detail in (
                ("Cruise consumption", m.cruise_propellant_kg, "Part of nominal consumption"),
                ("VTOL consumption", m.vtol_propellant_kg, "Departure and landing"),
                (
                    "Transition allowance",
                    m.transition_propellant_kg,
                    "Total outbound and inbound allowance",
                ),
                ("Loiter consumption", m.loiter_propellant_kg, "Part of nominal consumption"),
                (
                    "Total nominal consumption",
                    m.nominal_propellant_kg,
                    "Sum of the mission consumption categories above",
                ),
                ("Reserve retained", m.reserve_propellant_kg, "Remains after the nominal mission"),
                ("Unusable retained", m.unusable_propellant_kg, "Remains after the nominal mission"),
                (
                    "Total loaded propellant",
                    m.total_propellant_kg,
                    "Nominal consumption + reserve + unusable",
                ),
                ("Loaded methane", m.methane_kg, "Species share of total loaded propellant"),
                ("Loaded oxygen", m.oxygen_kg, "Species share of total loaded propellant"),
            )
        ]

        mission_rows = [
            (
                s.name,
                _number_text(s.initial_mass_kg),
                _number_text(s.final_mass_kg),
                _number_text(s.propellant_kg),
            )
            for s in m.history
        ]

    unavailable = ("No complete mission budget is available for this trial.",)

    add(
        "4. Propellant budget",
        ("Category", "Mass [kg]", "Details"),
        propellant_rows,
        (
            "The nominal subtotal and species shares are not additional consumption.",
        ) if m else unavailable,
    )

    # 5. Wing geometry and actual cruise-entry performance.
    wing_rows = []
    wing_notes = []
    g = result.geometry

    if g is not None:
        wing_rows.extend(
            (
                ("Wing area", _number_text(g.area_m2), "m^2"),
                ("Wingspan", _number_text(g.span_m), "m"),
                ("Mean aerodynamic chord", _number_text(g.mac_m), "m"),
                ("Aspect ratio", _number_text(g.aspect_ratio), "dimensionless"),
            )
        )

    active_cruise = sizing is None or (
        sizing.mission.cruise_range_m > 0 or sizing.mission.loiter_time_s > 0
    )
    a = None

    if m is not None and g is not None and active_cruise:
        wing_rows.extend(
            (
                ("Cruise-entry mass", _number_text(m.cruise_initial_mass_kg), "kg"),
                ("Cruise-exit mass", _number_text(m.cruise_final_mass_kg), "kg"),
            )
        )

        if sizing is not None:
            from aerodynamics.aircraft_drag import (
                atmosphere_at,
                aerodynamic_performance,
            )

            a = aerodynamic_performance(
                m.cruise_initial_mass_kg,
                sizing.mission.cruise_speed_m_s,
                g,
                sizing.aero,
                atmosphere_at(sizing.mission.cruise_altitude_m),
            )
            wing_notes.append(
                "Aerodynamic values describe the actual "
                "cruise-entry mass after departure allowances."
            )
        else:
            a = result.aero
            wing_notes.append(
                "Sizing inputs were not supplied: aerodynamic "
                "values are the trial-takeoff-mass diagnostic, "
                "not actual cruise entry."
            )

        if a is not None:
            wing_rows.extend(
                (
                    ("Required lift coefficient CL", _number_text(a.cl, 6), "dimensionless"),
                    (
                        "Lift-to-drag ratio L/D",
                        _number_text(a.lift_drag_ratio, 6),
                        "dimensionless",
                    ),
                    ("Required cruise thrust", _number_text(a.required_thrust_n), "N"),
                    ("Cruise Mach", _number_text(a.mach, 9), "dimensionless"),
                    (
                        "Maximum-thrust margin (minimum)",
                        _number_text(m.min_cruise_thrust_margin_n),
                        "N",
                    ),
                    (
                        "Minimum-throttle margin",
                        _number_text(m.min_cruise_throttle_margin_n),
                        "N",
                    ),
                )
            )

    elif not active_cruise:
        wing_notes.append(
            "Cruise performance is not applicable: no cruise or loiter segment."
        )

    if not wing_rows:
        wing_notes.append("No complete geometry/performance snapshot is available.")

    add(
        "5. Wing and cruise performance",
        ("Quantity", "Value", "Units"),
        wing_rows,
        wing_notes,
    )

    # 6. Segment-by-segment mass history.
    add(
        "6. Mission mass history",
        (
            "Mission segment",
            "Entry mass [kg]",
            "Exit mass [kg]",
            "Consumption [kg]",
        ),
        mission_rows,
        (
            "Nominal landing mass retains reserve and unusable propellant.",
        ) if m else unavailable,
    )

    # 7. Constraint results, with failures and missing evidence first.
    status_order = {
        "fail": 0,
        "unavailable": 1,
        "pass": 2,
        "not_applicable": 3,
    }
    checks = sorted(
        result.constraints,
        key=lambda c: status_order.get(c.status.value, 4),
    )

    check_rows = [
        (
            c.name,
            c.status.value.upper(),
            _margin_text(c.margin),
            c.units or "--",
            _margin_text(c.numerical_allowance),
            c.detail,
        )
        for c in checks
    ]

    add(
        "7. Constraint checks",
        ("Check", "Status", "Margin", "Units", "Allowance", "Details"),
        check_rows,
        (
            "PASS = computed check passed; FAIL = represented constraint violated.",
            "UNAVAILABLE = missing verification evidence; "
            "NOT_APPLICABLE = inactive or unrequested check.",
            "Numerical allowances use the margin's units. "
            "A model-domain pass does not validate aerodynamic data.",
        ) if checks else (
            "No constraint snapshot was returned for this failed evaluation.",
        ),
    )

    if vehicle is not None:
        sections.extend(_vehicle_sections(vehicle, sizing, len(sections) + 1))

    # Explicit model limitations.
    limitations = []

    if m is not None:
        limitations.extend(m.limitations)

    if result.empty is not None:
        limitations.extend(result.empty.limitations)

    if vehicle is not None:
        limitations.extend(
            (
                "Fuselage dimensions, cargo locations, usable bays, clearance and bay mass "
                "rating are illustrative configuration inputs.",
                "Fuselage geometry supplies packaging and geometric properties. CD0 and the "
                "existing empty-mass model remain prescribed; geometric changes are not yet "
                "converted into fuselage drag or structural mass.",
                "Whole-aircraft CG/inertia, propulsion/tank installation, loading paths, "
                "floor/restraint loads and trim require additional component data and analysis.",
                "Wing geometry uses a root-leading-edge origin. A wing installation offset "
                "is required before combining wing and fuselage coordinates.",
            )
        )

    if sizing is not None and any(
        h is not None and h >= 7000
        for h in (
            sizing.mission.cruise_altitude_m,
            sizing.mission.takeoff_altitude_m,
            sizing.mission.landing_altitude_m,
        )
    ):
        limitations.append(
            "Protected upper-zone atmosphere uses pressure "
            "coefficient 0.699 kPa; NASA's published upper-zone "
            "equation uses 0.669 kPa. "
            "The protected model is preserved."
        )

    limitations = list(dict.fromkeys(limitations))

    add(
        f"{len(sections) + 1}. Assumptions and limitations",
        ("Item", "Description"),
        [(str(i), text) for i, text in enumerate(limitations, 1)],
        (
            "No model limitations were returned; "
            "this is not evidence of physical validation.",
        ) if not limitations else (),
    )

    # Optional trade-study results.
    if trade_points:
        add(
            f"{len(sections) + 1}. Trade study",
            (
                "Parameters",
                "Status",
                "Closed mass [kg]",
                "Trial mass [kg]",
                "Propellant [kg]",
                "Details",
            ),
            [
                (
                    "; ".join(f"{name}={value}" for name, value in p.parameters),
                    p.status,
                    _number_text(p.takeoff_mass_kg),
                    _number_text(p.trial_mass_kg),
                    _number_text(p.propellant_kg),
                    "; ".join(p.violations) or p.message,
                )
                for p in trade_points
            ],
            (
                "Only converged results have closed masses; "
                "a failed trial is not a closed design.",
            ),
        )

    return tuple(sections)


def format_report(sections: tuple[ReportSection, ...]) -> str:
    """Produce portable ASCII tables, wrapping long notes without truncation."""
    output = ["MTV PRELIMINARY SIZING RESULTS", "=" * 30]

    caps = {
        "Value": 48,
        "Details": 52,
        "Description": 90,
        "Result": 48,
        "Quantity": 36,
        "Item": 32,
        "Mass category": 32,
        "Category": 30,
        "Check": 30,
        "Mission segment": 32,
        "Parameters": 42,
    }

    def wrapped_row(cells, widths):
        wrapped = []

        for cell, width in zip(cells, widths):
            lines = [
                line
                for part in str(cell).splitlines() or [""]
                for line in (
                    textwrap.wrap(part, width, break_on_hyphens=False) or [""]
                )
            ]
            wrapped.append(lines)

        return [
            " | ".join(
                (column[i] if i < len(column) else "").ljust(width)
                for column, width in zip(wrapped, widths)
            ).rstrip()
            for i in range(max(map(len, wrapped)))
        ]

    for section in sections:
        output.extend(("", section.title.upper(), "-" * len(section.title)))

        if section.rows:
            widths = [
                min(
                    caps.get(header, 24),
                    max(
                        len(header),
                        *(
                            len(line)
                            for row in section.rows
                            for line in (row[i].splitlines() or [""])
                        ),
                    ),
                )
                for i, header in enumerate(section.headers)
            ]

            output.extend(wrapped_row(section.headers, widths))
            output.append("-+-".join("-" * width for width in widths))

            for row in section.rows:
                output.extend(wrapped_row(row, widths))

        for note in section.notes:
            output.extend(
                textwrap.wrap(
                    note,
                    112,
                    initial_indent="* ",
                    subsequent_indent="  ",
                )
            )

    return "\n".join(output) + "\n"


def report(
    result: SizingResult,
    sizing: Sizing | None = None,
    *,
    vehicle: VehicleResults | None = None,
) -> None:
    """Print the sectioned report; importing this module opens no window."""
    print(
        format_report(build_report_sections(result, sizing, vehicle=vehicle)),
        end="",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--trade",
        action="store_true",
        help="Run a wing-loading grid.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show trade plot; requires --trade and Matplotlib.",
    )
    parser.add_argument(
        "--trade-csv",
        help="Explicit destination for trade CSV; requires --trade.",
    )

    gui = parser.add_mutually_exclusive_group()
    gui.add_argument(
        "--gui",
        dest="gui",
        action="store_true",
        help="Open the results window (default).",
    )
    gui.add_argument(
        "--no-gui",
        dest="gui",
        action="store_false",
        help="Print the report without opening a window.",
    )
    parser.set_defaults(gui=True)

    args = parser.parse_args()

    if (args.plot or args.trade_csv) and not args.trade:
        parser.error("--plot and --trade-csv require --trade")

    sizing = baseline_sizing()
    fuselage, payload_layout = baseline_vehicle()
    vehicle = evaluate_vehicle(sizing, fuselage, payload_layout)
    result = solve_weight_closure(sizing)
    points = ()

    if args.trade:
        from aircraft_sizing.trade_study import (
            run_trade_study,
            write_trade_csv,
        )

        points = run_trade_study(
            sizing,
            {"wing.wing_loading_n_m2": [50, 80, 110]},
        )

        if args.trade_csv:
            write_trade_csv(points, args.trade_csv)

    sections = build_report_sections(
        result,
        sizing,
        points,
        vehicle=vehicle,
    )
    report_text = format_report(sections)
    print(report_text, end="")

    if args.gui:
        from results_viewer import (
            ViewerUnavailableError,
            show_results,
        )

        try:
            show_results(
                sections,
                report_text=report_text,
                result=result,
                solver_tolerance=sizing.solver.tolerance,
                vehicle=vehicle,
            )
        except ViewerUnavailableError as exc:
            print(
                f"Results window unavailable: {exc}\n"
                "The complete report is shown above.",
                file=sys.stderr,
            )

    if args.plot:
        from aircraft_sizing.trade_study import plot_trade

        plot_trade(points, "wing.wing_loading_n_m2", "N/m^2")

        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()