"""Read-only Tkinter report and plot viewer.

No windows open on import. Plots use raw solver results through
results_plots.py, not rounded console values. Reports are written only
after the user selects Save.
Optional vehicle results add orthographic fuselage/payload envelope views.
"""
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class ReportSection(Protocol):
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...]


class ViewerUnavailableError(RuntimeError):
    """Tkinter or a desktop display could not be initialized."""


def _validate_sections(
    sections: Sequence[ReportSection],
) -> tuple[ReportSection, ...]:
    sections = tuple(sections)

    if not sections:
        raise ValueError("At least one report section is required.")

    for section in sections:
        if not section.title or not section.headers:
            raise ValueError("Each section needs a title and column headings.")

        if any(len(row) != len(section.headers) for row in section.rows):
            raise ValueError(
                f"Row width does not match headings in {section.title}."
            )

    return sections


def _plain_report(sections: Sequence[ReportSection]) -> str:
    lines = []

    for section in sections:
        lines.extend((section.title, "=" * len(section.title)))
        lines.append(" | ".join(section.headers))
        lines.extend(" | ".join(row) for row in section.rows)
        lines.extend(section.notes)
        lines.append("")

    return "\n".join(lines)


def _draw_vehicle(canvas, vehicle, axis: int) -> None:
    """Draw exact loft silhouettes and projected boxes with equal metre scales.

    axis=1 displays x/y; axis=2 displays x/z. Projection overlap alone is
    not a 3D interference check; the payload report supplies those checks.
    Extents include failing/outside envelopes so they remain visible.
    """
    canvas.delete("all")
    width = max(canvas.winfo_width(), 760)
    height = max(canvas.winfo_height(), 480)
    canvas.configure(scrollregion=(0, 0, width, height))

    body = vehicle.fuselage
    layout = vehicle.payload_layout
    geometry = vehicle.fuselage_properties

    boxes = [b.envelope for b in layout.bays]
    boxes.extend(i.reserved_envelope for i in layout.items)

    xmin = min(
        [geometry.bounds_m[0][0]] + [b.lower_m[0] for b in boxes]
    )
    xmax = max(
        [geometry.bounds_m[1][0]] + [b.upper_m[0] for b in boxes]
    )
    vmin = min(
        [geometry.bounds_m[0][axis]] + [b.lower_m[axis] for b in boxes]
    )
    vmax = max(
        [geometry.bounds_m[1][axis]] + [b.upper_m[axis] for b in boxes]
    )

    dx, dv = xmax - xmin, vmax - vmin
    xmin, xmax = xmin - .06 * dx, xmax + .06 * dx
    vmin, vmax = vmin - .12 * dv, vmax + .12 * dv
    dx, dv = xmax - xmin, vmax - vmin

    scale = min((width - 110) / dx, (height - 145) / dv)
    left = (width - scale * dx) / 2
    bottom = 65 + (height - 145 + scale * dv) / 2

    def point(x, v):
        return (
            left + (x - xmin) * scale,
            bottom - (v - vmin) * scale,
        )

    axis_name = "y" if axis == 1 else "z"
    title = "Top view (x, y)" if axis == 1 else "Side view (x, z)"

    canvas.create_text(
        width / 2,
        22,
        text=title,
        font=("Segoe UI", 14, "bold"),
        fill="#172b45",
    )

    status = "PASS" if vehicle.payload_report.passes else "FAIL"
    canvas.create_text(
        width / 2,
        44,
        text=f"Payload configuration checks: {status}",
        font=("Segoe UI", 10),
        fill="#243449",
    )

    for k in range(5):
        x = xmin + dx * k / 4
        px, py = point(x, vmin)
        canvas.create_line(px, py, px, py + 5, fill="#64748b")
        canvas.create_text(
            px, py + 18, text=f"{x:.2f}", font=("Segoe UI", 9)
        )

        v = vmin + dv * k / 4
        px, py = point(xmin, v)
        canvas.create_line(px - 5, py, px, py, fill="#64748b")
        canvas.create_text(
            px - 10,
            py,
            text=f"{v:.2f}",
            anchor="e",
            font=("Segoe UI", 9),
        )

    canvas.create_line(
        *point(xmin, vmin), *point(xmax, vmin), fill="#64748b"
    )
    canvas.create_line(
        *point(xmin, vmin), *point(xmin, vmax), fill="#64748b"
    )
    canvas.create_text(
        width / 2,
        bottom + 43,
        text="x aft [m]",
        font=("Segoe UI", 10),
    )
    canvas.create_text(
        left - 43,
        (point(xmin, vmax)[1] + bottom) / 2,
        text=f"{axis_name} [m]",
        angle=90,
        font=("Segoe UI", 10),
    )

    def station_edge(station, sign):
        center = (
            station.center_y_m if axis == 1 else station.center_z_m
        )
        size = station.width_m if axis == 1 else station.height_m
        return station.x_m, center + sign * size / 2

    outline = [
        point(*station_edge(s, 1)) for s in body.stations
    ]
    outline.extend(
        point(*station_edge(s, -1)) for s in reversed(body.stations)
    )

    canvas.create_polygon(
        *(value for p in outline for value in p),
        fill="#e2e8f0",
        outline="#334155",
        width=2,
        tags=("body",),
    )

    for s in body.stations:
        canvas.create_line(
            *point(*station_edge(s, -1)),
            *point(*station_edge(s, 1)),
            fill="#94a3b8",
            dash=(2, 4),
            tags=("station",),
        )

    def rectangle(box, **options):
        return canvas.create_rectangle(
            *point(box.lower_m[0], box.upper_m[axis]),
            *point(box.upper_m[0], box.lower_m[axis]),
            **options,
        )

    for bay in layout.bays:
        rectangle(
            bay.envelope,
            outline="#2563eb",
            width=2,
            dash=(7, 3),
            tags=("bay",),
        )

    for item in layout.items:
        rectangle(
            item.envelope,
            fill="#bbdfcb",
            outline="#28674a",
            width=2,
            tags=("payload",),
        )

        if item.clearance_m > 0:
            rectangle(
                item.reserved_envelope,
                outline="#c06c12",
                width=2,
                dash=(4, 3),
                tags=("clearance",),
            )

        canvas.create_text(
            *point(
                item.envelope.center_m[0],
                item.envelope.center_m[axis],
            ),
            text=item.name,
            width=max(60, item.envelope.size_m[0] * scale - 8),
            font=("Segoe UI", 9),
            fill="#173c2a",
            tags=("payload_label",),
        )

    properties = vehicle.payload_report.mass_properties
    cg = properties.cg_m if properties is not None else None

    if cg is not None:
        x, y = point(cg[0], cg[axis])
        canvas.create_line(
            x - 8, y, x + 8, y,
            fill="#b42318",
            width=3,
            tags=("payload_cg",),
        )
        canvas.create_line(
            x, y - 8, x, y + 8,
            fill="#b42318",
            width=3,
            tags=("payload_cg",),
        )
        canvas.create_text(
            x + 11,
            y - 13,
            text="Payload CG",
            anchor="w",
            fill="#b42318",
            font=("Segoe UI", 9),
        )
    else:
        canvas.create_text(
            width / 2,
            height - 17,
            text="Payload CG unavailable",
            fill="#64748b",
            font=("Segoe UI", 9),
        )


def create_vehicle_panel(parent, vehicle):
    """Build scrollable side/top projections from evaluate_vehicle() results."""
    import tkinter as tk
    from tkinter import ttk

    frame = ttk.Frame(parent)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(1, weight=1)

    ttk.Label(
        frame,
        text=(
            "Fuselage and payload projections. Body: gray; usable bay: blue dashed; "
            "payload: green; clearance: orange dashed; payload CG: red. "
            "Equal metre scales. See Payload layout checks for 3D containment."
        ),
        wraplength=650,
    ).grid(row=0, column=0, sticky="w", pady=(0, 8))

    notebook = ttk.Notebook(frame)
    notebook.grid(row=1, column=0, sticky="nsew")

    canvases = {}

    for axis, title in ((2, "Side view"), (1, "Top view")):
        tab = ttk.Frame(notebook)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)

        canvas = tk.Canvas(
            tab,
            width=800,
            height=520,
            background="white",
            highlightthickness=0,
        )
        canvas.grid(row=0, column=0, sticky="nsew")

        vertical = ttk.Scrollbar(
            tab, orient="vertical", command=canvas.yview
        )
        vertical.grid(row=0, column=1, sticky="ns")

        horizontal = ttk.Scrollbar(
            tab, orient="horizontal", command=canvas.xview
        )
        horizontal.grid(row=1, column=0, sticky="ew")

        canvas.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )

        def redraw(_event=None, c=canvas, a=axis):
            _draw_vehicle(c, vehicle, a)

        canvas.bind("<Configure>", redraw)
        notebook.add(tab, text=title)
        canvases[axis] = canvas
        redraw()

    frame._mtv_layout_canvases = canvases
    frame._mtv_layout_notebook = notebook
    return frame


def create_results_window(
    sections: Sequence[ReportSection],
    *,
    title: str = "MTV Preliminary Sizing Results",
    report_text: str | None = None,
    result: object | None = None,
    solver_tolerance: float | None = None,
    vehicle: object | None = None,
):
    """Build a withdrawn Tk root; caller owns its event loop.

    Supplying result enables plots using its unrounded numeric data.
    Existing callers supplying sections only remain supported.
    Supplying evaluate_vehicle() results adds side/top envelope views.
    """
    sections = _validate_sections(sections)

    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
    except ImportError as exc:
        raise ViewerUnavailableError(
            "Tkinter is not installed for this Python interpreter."
        ) from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ViewerUnavailableError(
            f"The results window could not initialize: {exc}"
        ) from exc

    root.withdraw()

    try:
        root.title(title)
        root.geometry("1180x780")
        root.minsize(820, 580)
        root.configure(background="#f3f5f8")

        style = ttk.Style(root)

        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("Report.TFrame", background="#f3f5f8")
        style.configure(
            "Report.TLabel",
            background="#f3f5f8",
            foreground="#243449",
        )
        style.configure(
            "Title.TLabel",
            background="#f3f5f8",
            foreground="#172b45",
            font=("Segoe UI", 18, "bold"),
        )
        style.configure(
            "Section.TLabel",
            background="#f3f5f8",
            foreground="#172b45",
            font=("Segoe UI", 13, "bold"),
        )
        style.configure(
            "Treeview",
            rowheight=28,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
        )

        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        header = ttk.Frame(
            root,
            style="Report.TFrame",
            padding=(20, 16, 20, 10),
        )
        header.grid(row=0, column=0, sticky="ew")

        ttk.Label(
            header, text=title, style="Title.TLabel"
        ).pack(anchor="w")

        ttk.Label(
            header,
            text=(
                "Computed results and unavailable "
                "validation are reported separately."
            ),
            style="Report.TLabel",
        ).pack(anchor="w", pady=(5, 0))

        body = ttk.Frame(
            root,
            style="Report.TFrame",
            padding=(20, 0, 20, 8),
        )
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        nav_frame = ttk.Frame(body)
        nav_frame.grid(
            row=0, column=0, sticky="ns", padx=(0, 16)
        )
        nav_frame.columnconfigure(0, weight=1)
        nav_frame.rowconfigure(0, weight=1)

        nav = ttk.Treeview(
            nav_frame,
            show="tree",
            selectmode="browse",
            height=12,
        )
        nav.column(
            "#0",
            width=222,
            minwidth=180,
            stretch=False,
        )
        nav.grid(row=0, column=0, sticky="ns")

        nav_scroll = ttk.Scrollbar(
            nav_frame,
            orient="vertical",
            command=nav.yview,
        )
        nav_scroll.grid(row=0, column=1, sticky="ns")
        nav.configure(yscrollcommand=nav_scroll.set)

        content = ttk.Frame(body, style="Report.TFrame")
        content.grid(row=0, column=1, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(1, weight=1)

        # Plotting is optional for callers supplying report sections only.
        plots = None
        panels = {}

        if result is not None:
            from results_plots import (
                build_plot_data,
                create_plot_panel,
            )

            plot_data = build_plot_data(result, solver_tolerance)
            plots = create_plot_panel(body, plot_data)
            plots.grid(row=0, column=1, sticky="nsew")
            plots.grid_remove()
            panels["plots"] = plots

        if vehicle is not None:
            panel = create_vehicle_panel(body, vehicle)
            panel.grid(row=0, column=1, sticky="nsew")
            panel.grid_remove()
            panels["vehicle"] = panel

        heading = ttk.Label(
            content,
            style="Section.TLabel",
        )
        heading.grid(
            row=0,
            column=0,
            sticky="w",
            pady=(0, 10),
        )

        table_frame = ttk.Frame(content)
        table_frame.grid(row=1, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        table = ttk.Treeview(
            table_frame,
            show="headings",
            selectmode="browse",
        )
        table.grid(row=0, column=0, sticky="nsew")

        vertical = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=table.yview,
        )
        vertical.grid(row=0, column=1, sticky="ns")

        horizontal = ttk.Scrollbar(
            table_frame,
            orient="horizontal",
            command=table.xview,
        )
        horizontal.grid(row=1, column=0, sticky="ew")

        table.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )

        for tag, color in (
            ("pass", "#e9f4ed"),
            ("fail", "#fbe9e7"),
            ("unavailable", "#fff4d9"),
            ("not_applicable", "#eef0f3"),
        ):
            table.tag_configure(tag, background=color)

        ttk.Label(
            content,
            text="Selected row details",
            style="Report.TLabel",
        ).grid(
            row=2,
            column=0,
            sticky="w",
            pady=(10, 4),
        )

        details = tk.Text(
            content,
            height=5,
            wrap="word",
            state="disabled",
            relief="flat",
            background="white",
            foreground="#243449",
            font=("Segoe UI", 10),
            padx=10,
            pady=7,
            takefocus=True,
        )
        details.grid(row=3, column=0, sticky="ew")

        detail_scroll = ttk.Scrollbar(
            content,
            orient="vertical",
            command=details.yview,
        )
        detail_scroll.grid(row=3, column=1, sticky="ns")
        details.configure(yscrollcommand=detail_scroll.set)

        ttk.Label(
            content,
            text="Section notes",
            style="Report.TLabel",
        ).grid(
            row=4,
            column=0,
            sticky="w",
            pady=(10, 4),
        )

        notes = tk.Text(
            content,
            height=4,
            wrap="word",
            state="disabled",
            relief="flat",
            background="#f3f5f8",
            foreground="#526175",
            font=("Segoe UI", 10),
            takefocus=True,
        )
        notes.grid(row=5, column=0, sticky="ew")

        note_scroll = ttk.Scrollbar(
            content,
            orient="vertical",
            command=notes.yview,
        )
        note_scroll.grid(row=5, column=1, sticky="ns")
        notes.configure(yscrollcommand=note_scroll.set)

        footer = ttk.Frame(
            root,
            style="Report.TFrame",
            padding=(20, 4, 20, 16),
        )
        footer.grid(row=2, column=0, sticky="ew")

        feedback = ttk.Label(
            footer,
            style="Report.TLabel",
            text="Read-only report",
        )
        feedback.pack(side="left")

        text = (
            report_text
            if report_text is not None
            else _plain_report(sections)
        )

        def set_text(widget, value):
            widget.configure(state="normal")
            widget.delete("1.0", "end")
            widget.insert("1.0", value)
            widget.configure(state="disabled")

        def selected_row(_event=None):
            navigation = nav.selection()

            if not navigation or navigation[0] in panels:
                return

            selection = table.selection()
            values = (
                table.item(selection[0], "values")
                if selection
                else ()
            )

            set_text(
                details,
                "\n".join(
                    f"{name}: {value}"
                    for name, value in zip(
                        sections[int(navigation[0])].headers,
                        values,
                    )
                ),
            )

        def selected_section(_event=None):
            selection = nav.selection()

            if not selection:
                return

            for panel in panels.values():
                panel.grid_remove()

            if selection[0] in panels:
                content.grid_remove()
                panels[selection[0]].grid()
                return

            content.grid()

            section = sections[int(selection[0])]
            heading.configure(text=section.title)
            table.delete(*table.get_children())

            columns = tuple(
                f"c{i}" for i in range(len(section.headers))
            )
            table.configure(columns=columns)

            status_column = next(
                (
                    i
                    for i, header in enumerate(section.headers)
                    if header.lower() == "status"
                ),
                None,
            )

            for i, (column, label) in enumerate(
                zip(columns, section.headers)
            ):
                width = 280 if i == 0 else 150

                if label == "Value" or "/" in label:
                    width = 340

                if any(
                    term in label.lower()
                    for term in ("detail", "reason", "description")
                ):
                    width = 540

                table.heading(column, text=label)
                table.column(
                    column,
                    width=width,
                    minwidth=100,
                    stretch=True,
                    anchor="w",
                )

            for index, row in enumerate(section.rows):
                tag = (
                    row[status_column].lower().replace(" ", "_")
                    if status_column is not None
                    else ""
                )

                table.insert(
                    "",
                    "end",
                    iid=str(index),
                    values=row,
                    tags=(tag,),
                )

            set_text(
                notes,
                "\n\n".join(section.notes) or "No additional notes.",
            )
            set_text(
                details,
                "Select a row to read all its values here.",
            )

            table.xview_moveto(0)
            table.yview_moveto(0)

        def copy_report():
            try:
                root.clipboard_clear()
                root.clipboard_append(text)
                feedback.configure(text="Report copied to clipboard")
            except tk.TclError as exc:
                messagebox.showerror(
                    "Copy failed",
                    str(exc),
                    parent=root,
                )

        def save_report():
            path = filedialog.asksaveasfilename(
                parent=root,
                title="Save sizing report",
                defaultextension=".txt",
                initialfile="mtv_sizing_report.txt",
                filetypes=(
                    ("Text report", "*.txt"),
                    ("All files", "*.*"),
                ),
            )

            if path:
                try:
                    Path(path).write_text(text, encoding="utf-8")
                    feedback.configure(
                        text=f"Saved {Path(path).name}"
                    )
                except OSError as exc:
                    messagebox.showerror(
                        "Save failed",
                        str(exc),
                        parent=root,
                    )

        ttk.Button(
            footer,
            text="Close",
            command=root.destroy,
        ).pack(side="right")

        ttk.Button(
            footer,
            text="Save report...",
            command=save_report,
        ).pack(side="right", padx=8)

        ttk.Button(
            footer,
            text="Copy report",
            command=copy_report,
        ).pack(side="right")

        for index, section in enumerate(sections):
            nav.insert(
                "",
                "end",
                iid=str(index),
                text=section.title,
            )

        if plots is not None:
            nav.insert(
                "",
                "end",
                iid="plots",
                text="Plots",
            )

        if "vehicle" in panels:
            nav.insert(
                "",
                "end",
                iid="vehicle",
                text="Vehicle layout",
            )

        nav.bind("<<TreeviewSelect>>", selected_section)
        table.bind("<<TreeviewSelect>>", selected_row)
        root.bind("<Escape>", lambda _event: root.destroy())

        nav.selection_set("0")
        selected_section()
        nav.focus_set()

        root._mtv_widgets = {
            "navigation": nav,
            "table": table,
            "notes": notes,
            "details": details,
            "feedback": feedback,
        }

        if plots is not None:
            root._mtv_widgets["plots"] = plots

        if "vehicle" in panels:
            root._mtv_widgets["vehicle"] = panels["vehicle"]

        return root

    except Exception:
        root.destroy()
        raise


def show_results(
    sections: Sequence[ReportSection],
    *,
    title: str = "MTV Preliminary Sizing Results",
    report_text: str | None = None,
    result: object | None = None,
    solver_tolerance: float | None = None,
    vehicle: object | None = None,
) -> None:
    """Open the results window and wait until the user closes it."""
    root = create_results_window(
        sections,
        title=title,
        report_text=report_text,
        result=result,
        solver_tolerance=solver_tolerance,
        vehicle=vehicle,
    )
    root.deiconify()
    root.mainloop()