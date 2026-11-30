"""Tkinter plots from unrounded solver results.

Only the standard library is used. No windows open on import.

Aircraft mass bars sum to calculated required mass. Mission segment bars
represent nominal consumption, excluding retained reserve and unusable
propellant. Zero residuals are never replaced with fabricated small values
on the logarithmic convergence axis.
"""
from dataclasses import dataclass
from math import ceil, floor, isfinite, log10
from numbers import Integral, Real


def _finite(name: str, value, *, positive: bool = False) -> None:
    invalid = (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or (value <= 0 if positive else value < 0)
    )
    if invalid:
        bound = "positive" if positive else "nonnegative"
        raise ValueError(
            f"{name} must be finite and {bound}."
        )


@dataclass(frozen=True)
class PlotData:
    status: str
    converged: bool
    takeoff_mass_kg: float | None
    mass_items: tuple[tuple[str, float], ...]
    segment_burns: tuple[tuple[str, float], ...]
    iterations: tuple[int, ...]
    trial_masses_kg: tuple[float, ...]
    calculated_masses_kg: tuple[float, ...]
    relative_residuals: tuple[float, ...]
    solver_tolerance: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, str) or not self.status:
            raise ValueError(
                "Plot status must be nonempty text."
            )

        if not isinstance(self.converged, bool):
            raise TypeError("converged must be bool.")

        if self.takeoff_mass_kg is not None:
            _finite(
                "takeoff_mass_kg",
                self.takeoff_mass_kg,
                positive=True,
            )

        for field in ("mass_items", "segment_burns"):
            rows = tuple(
                (name, value)
                for name, value in getattr(self, field)
            )
            for name, value in rows:
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        "Plot categories need nonempty names."
                    )
                _finite(name, value)

            object.__setattr__(self, field, rows)

        if self.mass_items:
            _finite(
                "calculated required mass",
                sum(v for _, v in self.mass_items),
                positive=True,
            )

        if self.segment_burns:
            _finite(
                "nominal consumption",
                sum(v for _, v in self.segment_burns),
            )

        histories = (
            "iterations",
            "trial_masses_kg",
            "calculated_masses_kg",
            "relative_residuals",
        )

        for field in histories:
            object.__setattr__(
                self,
                field,
                tuple(getattr(self, field)),
            )

        if len(
            {
                len(getattr(self, field))
                for field in histories
            }
        ) != 1:
            raise ValueError(
                "Convergence arrays must have equal lengths."
            )

        if any(
            isinstance(i, bool)
            or not isinstance(i, Integral)
            or i <= 0
            for i in self.iterations
        ):
            raise ValueError(
                "Iteration numbers must be positive integers."
            )

        if any(
            b <= a
            for a, b in zip(
                self.iterations,
                self.iterations[1:],
            )
        ):
            raise ValueError(
                "Iteration numbers must increase strictly."
            )

        for field in histories[1:]:
            for value in getattr(self, field):
                _finite(
                    field,
                    value,
                    positive=field != "relative_residuals",
                )

        if self.solver_tolerance is not None:
            _finite(
                "solver_tolerance",
                self.solver_tolerance,
                positive=True,
            )
            if self.solver_tolerance >= 1:
                raise ValueError(
                    "Relative tolerance must be less than one."
                )


def build_plot_data(
    result,
    solver_tolerance: float | None = None,
) -> PlotData:
    """Copy raw numeric outputs, never rounded report-table strings."""
    if result is None:
        return PlotData(
            "unavailable",
            False,
            None,
            (),
            (),
            (),
            (),
            (),
            (),
            solver_tolerance,
        )

    mission = result.mission
    empty = result.empty

    mass_items = (
        ()
        if mission is None or empty is None
        else (
            ("Empty aircraft", empty.empty_mass_kg),
            ("Payload", result.payload_mass_kg),
            (
                "Loaded propellant",
                mission.total_propellant_kg,
            ),
        )
    )

    return PlotData(
        result.status,
        result.converged,
        result.takeoff_mass_kg,
        mass_items,
        (
            tuple(
                (segment.name, segment.propellant_kg)
                for segment in mission.history
            )
            if mission
            else ()
        ),
        tuple(
            step.iteration
            for step in result.history
        ),
        tuple(
            step.trial_mass_kg
            for step in result.history
        ),
        tuple(
            step.calculated_mass_kg
            for step in result.history
        ),
        tuple(
            step.relative_residual
            for step in result.history
        ),
        solver_tolerance,
    )


_INK = "#243449"
_GRID = "#dce3eb"
_BLUE = "#426d9e"
_AMBER = "#c18a32"
_COLORS = (
    "#426d9e",
    "#39888d",
    "#c18a32",
    "#8570a5",
    "#658a62",
    "#a87465",
)
_FONT = ("Segoe UI", 10)


def _text(canvas, x, y, text, **options):
    options.setdefault("fill", _INK)
    options.setdefault("font", _FONT)
    return canvas.create_text(
        x, y, text=text, **options
    )


def _size(canvas):
    return (
        max(640, canvas.winfo_width()),
        max(520, canvas.winfo_height()),
    )


def _empty(canvas, title: str, message: str):
    width, height = _size(canvas)
    _text(
        canvas,
        width / 2,
        28,
        title,
        font=("Segoe UI", 13, "bold"),
    )
    _text(
        canvas,
        width / 2,
        height / 2,
        message,
        width=width - 70,
        justify="center",
    )


def _tick(value: float) -> str:
    if abs(value) >= 1e6 or 0 < abs(value) < 0.001:
        return f"{value:.3g}"
    return (
        f"{value:,.0f}"
        if abs(value) >= 100
        else f"{value:.3g}"
    )


def _bars(
    canvas,
    title,
    subtitle,
    rows,
    footer,
):
    canvas.delete("all")

    if not rows:
        _empty(
            canvas,
            title,
            "No complete numeric snapshot "
            "is available for this plot.",
        )
        return

    width, height = _size(canvas)
    left = min(220, width * 0.31)
    right = width - 105
    top = 118
    bottom = height - 74

    maximum = max(value for _, value in rows)
    limit = maximum * 1.12 if maximum > 0 else 1.0

    if not isfinite(limit):
        limit = maximum

    _text(
        canvas,
        width / 2,
        25,
        title,
        font=("Segoe UI", 13, "bold"),
    )
    _text(
        canvas,
        width / 2,
        52,
        subtitle,
        width=width - 40,
        anchor="n",
        justify="center",
    )

    for i in range(5):
        value = limit * i / 4
        x = left + (right - left) * i / 4

        canvas.create_line(
            x, top - 8, x, bottom,
            fill=_GRID,
        )
        _text(
            canvas,
            x,
            bottom + 18,
            _tick(value),
        )

    canvas.create_line(
        left, bottom, right, bottom,
        fill=_INK,
    )

    step = (bottom - top) / len(rows)
    bar_height = min(34, step * 0.55)

    for i, (label, value) in enumerate(rows):
        y = top + step * (i + 0.5)
        x = left + value / limit * (right - left)

        _text(
            canvas,
            left - 12,
            y,
            label,
            width=left - 24,
            anchor="e",
            justify="right",
        )

        if value > 0:
            canvas.create_rectangle(
                left,
                y - bar_height / 2,
                x,
                y + bar_height / 2,
                fill=_COLORS[i % len(_COLORS)],
                outline="",
            )

        label_value = (
            f"{value:.6g}"
            if value >= 1e6
            else f"{value:,.3f}"
        )
        _text(
            canvas,
            x + 8,
            y,
            label_value,
            anchor="w",
        )

    _text(
        canvas,
        (left + right) / 2,
        bottom + 42,
        "Mass [kg]",
    )
    _text(
        canvas,
        width / 2,
        height - 12,
        footer,
        width=width - 24,
        justify="center",
        font=("Segoe UI", 9),
    )


def _draw_mass(canvas, data: PlotData):
    state = (
        "closed balance"
        if data.converged
        else "unclosed trial"
    )

    if data.mass_items:
        required = sum(
            value for _, value in data.mass_items
        )
        subtitle = (
            f"Calculated required mass: "
            f"{required:,.6f} kg"
        )

        if data.takeoff_mass_kg is not None:
            subtitle += (
                "\nTrial takeoff mass: "
                f"{data.takeoff_mass_kg:,.6f} kg; "
                "calculated - trial: "
                f"{required - data.takeoff_mass_kg:+.6f} kg"
            )
    else:
        subtitle = (
            "Complete empty/payload/propellant "
            "data unavailable."
        )

    _bars(
        canvas,
        f"Aircraft mass breakdown ({state})",
        subtitle,
        data.mass_items,
        "Loaded propellant includes nominal burn, "
        "retained reserve and unusable propellant.",
    )


def _draw_consumption(canvas, data: PlotData):
    total = sum(
        value for _, value in data.segment_burns
    )
    state = (
        "closed design budget"
        if data.converged
        else "trial mission budget"
    )
    subtitle = (
        f"Nominal consumption: {total:,.3f} kg | {state}"
    )

    if data.segment_burns and total == 0:
        subtitle += (
            "\nAll represented segments "
            "have zero consumption."
        )

    _bars(
        canvas,
        "Propellant consumption by mission segment",
        subtitle,
        data.segment_burns,
        "Reserve and unusable propellant remain onboard "
        "and are not plotted as consumption.",
    )


def _axes(
    canvas,
    rectangle,
    x_ticks,
    y_ticks,
    x_map,
    y_map,
):
    left, top, right, bottom = rectangle

    for value, label in y_ticks:
        y = y_map(value)
        canvas.create_line(
            left, y, right, y,
            fill=_GRID,
        )
        _text(
            canvas,
            left - 9,
            y,
            label,
            anchor="e",
            font=("Segoe UI", 9),
        )

    for value in x_ticks:
        x = x_map(value)
        canvas.create_line(
            x, top, x, bottom,
            fill=_GRID,
        )
        _text(
            canvas,
            x,
            bottom + 16,
            str(value),
            font=("Segoe UI", 9),
        )

    canvas.create_line(
        left, top,
        left, bottom,
        right, bottom,
        fill=_INK,
    )


def _curve(
    canvas,
    xs,
    ys,
    x_map,
    y_map,
    color,
):
    """None breaks a curve across omitted zero logarithmic values."""
    chunk = []

    def draw(points):
        if len(points) > 1:
            coordinates = [
                coordinate
                for point in points
                for coordinate in point
            ]
            canvas.create_line(
                *coordinates,
                fill=color,
                width=2,
            )

        markers = (
            points
            if len(xs) <= 25
            else points[:1] + points[-1:]
        )

        for x, y in markers:
            canvas.create_oval(
                x - 3, y - 3,
                x + 3, y + 3,
                fill=color,
                outline=color,
            )

    for x, y in zip(xs, ys):
        if y is None:
            draw(chunk)
            chunk = []
        else:
            chunk.append(
                (x_map(x), y_map(y))
            )

    draw(chunk)


def _draw_convergence(canvas, data: PlotData):
    canvas.delete("all")

    if not data.iterations:
        _empty(
            canvas,
            "Weight-closure convergence",
            "No completed iterations were returned.",
        )
        return

    width, height = _size(canvas)
    left, right = 92, width - 30
    top, middle = 112, height * 0.45
    lower_top, bottom = height * 0.59, height - 65

    first = data.iterations[0]
    last = data.iterations[-1]

    xmin, xmax = (
        (first - 0.5, last + 0.5)
        if first == last
        else (first, last)
    )

    def x_map(x):
        return (
            left
            + (x - xmin)
            / (xmax - xmin)
            * (right - left)
        )

    ticks = sorted(
        {
            round(
                first + (last - first) * i / 4
            )
            for i in range(5)
        }
    )

    all_mass = (
        data.trial_masses_kg
        + data.calculated_masses_kg
    )
    low, high = min(all_mass), max(all_mass)

    pad = max(
        (high - low) * 0.08,
        abs(high) * 0.01,
        1e-9,
    )
    low = max(0.0, low - pad)
    high += pad

    def y_map(y):
        return (
            middle
            - (y - low)
            / (high - low)
            * (middle - top)
        )

    _text(
        canvas,
        width / 2,
        24,
        "Weight-closure convergence",
        font=("Segoe UI", 13, "bold"),
    )
    _text(
        canvas,
        width / 2,
        51,
        f"Status: {data.status} | "
        f"{len(data.iterations)} completed iterations",
        width=width - 30,
    )
    _text(
        canvas,
        left,
        78,
        "Blue: trial mass    "
        "Amber: calculated required mass",
        anchor="w",
        font=("Segoe UI", 9),
    )
    _text(
        canvas,
        left,
        100,
        "Aircraft mass [kg]",
        anchor="w",
        font=("Segoe UI", 9),
    )

    y_ticks = [
        (
            low + (high - low) * i / 4,
            _tick(low + (high - low) * i / 4),
        )
        for i in range(5)
    ]

    _axes(
        canvas,
        (left, top, right, middle),
        ticks,
        y_ticks,
        x_map,
        y_map,
    )
    _curve(
        canvas,
        data.iterations,
        data.trial_masses_kg,
        x_map,
        y_map,
        _BLUE,
    )
    _curve(
        canvas,
        data.iterations,
        data.calculated_masses_kg,
        x_map,
        y_map,
        _AMBER,
    )

    positives = [
        value
        for value in data.relative_residuals
        if value > 0
    ]
    zero_count = (
        len(data.relative_residuals)
        - len(positives)
    )

    _text(
        canvas,
        left,
        lower_top - 25,
        "Relative mass residual "
        "[dimensionless, log scale]",
        anchor="w",
        font=("Segoe UI", 9),
    )

    if not positives:
        _text(
            canvas,
            (left + right) / 2,
            (lower_top + bottom) / 2,
            "All reported residuals are exactly zero.\n"
            "Zero cannot be drawn on a logarithmic axis.",
            width=right - left,
            justify="center",
        )

        if data.solver_tolerance is not None:
            _text(
                canvas,
                (left + right) / 2,
                bottom,
                "Solver tolerance: "
                f"{data.solver_tolerance:.3g}",
            )
    else:
        logs = [
            log10(value)
            for value in positives
        ]

        if data.solver_tolerance is not None:
            logs.append(
                log10(data.solver_tolerance)
            )

        loglow = floor(min(logs))
        loghigh = ceil(max(logs))

        if loglow == loghigh:
            loglow -= 1
            loghigh += 1

        def log_map(y):
            return (
                bottom
                - (y - loglow)
                / (loghigh - loglow)
                * (bottom - lower_top)
            )

        tick_step = max(
            1,
            ceil((loghigh - loglow) / 4),
        )
        log_ticks = [
            (value, f"1e{value}")
            for value in range(
                loglow,
                loghigh + 1,
                tick_step,
            )
        ]

        _axes(
            canvas,
            (left, lower_top, right, bottom),
            ticks,
            log_ticks,
            x_map,
            log_map,
        )

        if data.solver_tolerance is not None:
            y = log_map(
                log10(data.solver_tolerance)
            )
            canvas.create_line(
                left, y, right, y,
                dash=(6, 4),
                fill=_AMBER,
                width=2,
            )
            _text(
                canvas,
                right,
                lower_top - 9,
                "Dashed: tolerance "
                f"{data.solver_tolerance:.3g}",
                anchor="e",
                font=("Segoe UI", 9),
            )

        values = tuple(
            log10(value) if value > 0 else None
            for value in data.relative_residuals
        )

        _curve(
            canvas,
            data.iterations,
            values,
            x_map,
            log_map,
            _BLUE,
        )

    _text(
        canvas,
        (left + right) / 2,
        height - 25,
        "Iteration",
    )

    if zero_count and positives:
        _text(
            canvas,
            width / 2,
            height - 8,
            f"{zero_count} exact zero residual(s) "
            "omitted from log plot; "
            "no epsilon substituted.",
            font=("Segoe UI", 8),
        )


def create_plot_panel(parent, data: PlotData):
    """Build three resizable plot tabs without creating another Tk root."""
    if not isinstance(data, PlotData):
        raise TypeError("data must be PlotData.")

    import tkinter as tk
    from tkinter import ttk

    frame = ttk.Frame(parent)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(1, weight=1)

    ttk.Label(
        frame,
        text=(
            "Sizing plots - computed results "
            "do not establish physical validation."
        ),
        wraplength=650,
    ).grid(
        row=0,
        column=0,
        sticky="w",
        pady=(0, 8),
    )

    notebook = ttk.Notebook(frame)
    notebook.grid(
        row=1,
        column=0,
        sticky="nsew",
    )

    canvases = {}

    for key, title, draw in (
        ("mass", "Aircraft mass", _draw_mass),
        (
            "consumption",
            "Mission consumption",
            _draw_consumption,
        ),
        (
            "convergence",
            "Convergence",
            _draw_convergence,
        ),
    ):
        tab = ttk.Frame(notebook)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)

        canvas = tk.Canvas(
            tab,
            width=800,
            height=560,
            background="white",
            highlightthickness=0,
        )
        canvas.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        vertical = ttk.Scrollbar(
            tab,
            orient="vertical",
            command=canvas.yview,
        )
        vertical.grid(
            row=0,
            column=1,
            sticky="ns",
        )

        horizontal = ttk.Scrollbar(
            tab,
            orient="horizontal",
            command=canvas.xview,
        )
        horizontal.grid(
            row=1,
            column=0,
            sticky="ew",
        )

        canvas.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )

        def redraw(
            event=None,
            c=canvas,
            d=draw,
        ):
            d(c, data)
            width, height = _size(c)
            c.configure(
                scrollregion=(
                    0, 0, width, height
                )
            )

        canvas.bind(
            "<Configure>",
            redraw,
        )
        notebook.add(tab, text=title)
        canvases[key] = canvas
        redraw()

    frame._mtv_plot_canvases = canvases
    frame._mtv_plot_notebook = notebook

    return frame