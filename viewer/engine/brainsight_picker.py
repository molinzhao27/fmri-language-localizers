"""Local linked MRI slices for reviewing draft coordinates. Does not control Brainsight."""

from datetime import datetime
from functools import partial

import numpy as np
from brainsight_plan import LABELS, LANDMARKS, NAMES, export, grid_samples, overlay_keys, require
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

# Horizontal, vertical, fixed axes. Neurological view, patient's left at left.
VIEWS = (
    ("Axial", 0, 1, 2, "L", "R", "A", "P"),
    ("Coronal", 0, 2, 1, "L", "R", "S", "I"),
    ("Sagittal", 1, 2, 0, "P", "A", "S", "I"),
)


# Fit a slice into the canvas, centred on the crosshair when zoomed.
def view_box(shape, point, view, width, height, zoom=1):
    _, x, y, *_ = view
    w, h = shape[x], shape[y]
    scale = min(width / w, height / h) * zoom
    left = round(width / 2 - (w / 2 if zoom == 1 else point[x] + 0.5) * scale)
    top = round(height / 2 - (h / 2 if zoom == 1 else h - point[y] - 0.5) * scale)
    return left, top, round(scale * w), round(scale * h)


# Map a canvas click back to 3D voxel indices, flipping image y to volume coordinates.
def from_pixel(shape, point, view, box, u, v):
    left, top, w, h = box
    if not (left <= u < left + w and top <= v < top + h):
        return None
    _, x, y, *_ = view
    p = list(point)
    p[x] = int((u - left) * shape[x] / w)
    p[y] = shape[y] - 1 - int((v - top) * shape[y] / h)
    return p


# Draw one neurological-orientation MRI slice with thresholded overlay, parcel outline, and crosshair.
def render(study, point, view, width, height, region=None, threshold=3.1, zoom=1):
    name, x, y, z, l, r, t, b = view
    bg = "#08101a"
    box = view_box(study.ref.shape, point, view, width, height, zoom)
    left, top, w, h = box

    def cut(a):
        index = [slice(None)] * 3
        index[z] = point[z]
        return a[tuple(index)].T[::-1]

    if not hasattr(study, "window") or study.window <= 0:
        study.window = float(np.percentile(study.t1[study.brain], 99.8) * 1.1)
        if study.window <= 0:
            study.window = max(float(study.t1.max()), 1.0)
    gray = np.clip(cut(study.t1) * 255 / study.window, 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    if region:
        high = cut(study.z) >= np.float64(threshold)
        rgb[high] = 0.35 * rgb[high] + 0.65 * np.array([235, 84, 42])
        if region in LABELS:
            selected = cut(study.labels) == LABELS[region]
            rgb[high & selected] = [255, 201, 56]
            rgb[selected & ~binary_erosion(selected) & ~high] = [64, 211, 226]
    image = Image.new("RGB", (width, height), bg)
    image.paste(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR), (left, top))
    pen = ImageDraw.Draw(image)
    u = left + int((point[x] + 0.5) * w / gray.shape[1])
    v = top + int((gray.shape[0] - point[y] - 0.5) * h / gray.shape[0])
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        pen.line((u + dx * 5, v + dy * 5, u + dx * 26, v + dy * 26), fill="#91fcff", width=1)
    font = ImageFont.load_default(size=14)
    for a, xx, yy, anchor in [
        (l, 9, height / 2, "lm"),
        (r, width - 9, height / 2, "rm"),
        (t, width / 2, 9, "mt"),
        (b, width / 2, height - 8, "mb"),
        (name, 9, 9, "lt"),
    ]:
        pen.text((xx, yy), a, font=font, anchor=anchor, fill="white", stroke_width=2, stroke_fill=bg)
    return image, box


# Save a three-plane QC strip for a single drafted target.
def review_png(study, item, out):
    point = study.voxel(item["ras"])
    panel = Image.new("RGB", (1200, 472), "#08101a")
    pen = ImageDraw.Draw(panel)
    title = f"sub-{study.subject}   /   {item['region']}   /   {item['key']}   /   DRAFT"
    pen.text((14, 10), title, font=ImageFont.load_default(size=19), fill="white")
    for i, v in enumerate(VIEWS):
        panel.paste(
            render(study, point, v, 400, 396, item["region"], item["threshold"])[0], (400 * i, 40)
        )
    unit = item["unit"]
    label = "Scanner RAS (mm)   " + "   ".join(f"{a:.2f}" for a in item["ras"])
    pen.text(
        (14, 442),
        f"{label}    {unit} = {item['value']:.3f}    voxel {unit} = {item['volume_value']:.3f}    "
        f"Gold = parcel at {unit} >= {item['threshold']:g}    Cyan = parcel edge",
        font=ImageFont.load_default(size=16),
        fill="#e1edf9",
    )
    panel.save(out)


# Launch the Tk three-plane slice picker for interactive target and landmark drafting.
def run(study, args, marks):
    import tkinter as tk
    from tkinter import messagebox, ttk

    from PIL import ImageTk

    root = tk.Tk()
    root.title(f"Speech mapping   /   sub-{study.subject}   /   Brainsight 2.6b research draft")
    root.minsize(1000, 680)
    root.geometry(
        f"{min(1370, root.winfo_screenwidth() - 40)}x{min(885, root.winfo_screenheight() - 80)}"
    )
    root.columnconfigure(0, weight=1)
    root.rowconfigure(3, weight=1)

    def line(row):
        f = ttk.Frame(root, padding=(14, 5))
        f.grid(row=row, column=0, sticky="ew")
        return f

    def guarded(fn):
        def call(*a):
            try:
                return fn(*a)
            except (ValueError, RuntimeError, OSError, ImportError, KeyError) as e:
                messagebox.showerror("Check draft", str(e), parent=root)

        return call

    def button(f, title, action, side="left"):
        ttk.Button(f, text=title, command=guarded(action)).pack(side=side, padx=3)

    def choose(f, values, default, width, onchange=None):
        c = ttk.Combobox(f, values=list(values), width=width, state="readonly")
        c.set(default)
        c.pack(side="left", padx=3)
        if onchange:
            c.bind("<<ComboboxSelected>>", guarded(onchange))
        return c

    def field(f, name, value, width=5):
        ttk.Label(f, text=name).pack(side="left", padx=(10, 3))
        e = ttk.Entry(f, width=width)
        e.insert(0, str(value))
        e.pack(side="left")
        return e

    point = [d // 2 for d in study.ref.shape]
    items = []
    images = [None] * 3
    boxes = [None] * 3
    component_index = 0
    mode = tk.BooleanVar(value=False)
    status = tk.StringVar()
    detail = tk.StringVar()
    info = tk.StringVar()
    head = line(0)
    ttk.Label(
        head, text=f"sub-{study.subject}    /    Speech mapping", font=("Helvetica", 19, "bold")
    ).pack(side="left")
    ttk.Label(head, text="RESEARCH DRAFT     •     Native T1     •     No coil poses").pack(side="right")
    options = line(1)
    choices = overlay_keys(study)
    key = choose(options, choices, study.key, 43, lambda e: jump())
    parcel = choose(
        options,
        study.parcels,
        "L-precentral" if "L-precentral" in study.parcels else study.parcels[0],
        26,
        lambda e: jump(),
    )
    unit_label = tk.StringVar(value=study.map_info["unit"] + " ≥")
    ttk.Label(options, textvariable=unit_label).pack(side="left", padx=(10, 3))
    threshold = ttk.Entry(options, width=5)
    threshold.insert(0, str(args.threshold))
    threshold.pack(side="left")
    button(options, "Find cluster", lambda: jump())
    button(options, "Next", lambda: jump(1))
    nav = line(2)
    ttk.Label(nav, textvariable=info).pack(side="left")
    zoom = choose(nav, [1, 2, 3], 1, 3, lambda e: draw())
    ttk.Label(nav, text="×    Click to position, scroll to change slice.").pack(side="left")
    views = ttk.Frame(root)
    views.grid(row=3, column=0, sticky="nsew")
    views.rowconfigure(0, weight=1)
    canvases = []

    def draw(*_):
        v = tuple(point)
        for i, c in enumerate(canvases):
            width, height = c.winfo_width(), c.winfo_height()
            if min(width, height) < 30:
                continue
            im, boxes[i] = render(
                study,
                v,
                VIEWS[i],
                width,
                height,
                None if mode.get() else parcel.get(),
                float(threshold.get()),
                int(zoom.get()),
            )
            images[i] = ImageTk.PhotoImage(im)
            c.delete("all")
            c.create_image(0, 0, anchor="nw", image=images[i])
        name = NAMES.get(study.labels[v], "Outside labelled cortex")
        ras = ", ".join(f"{a:.2f}" for a in study.ras(v))
        scores = "   ".join("n/a" if z is None else f"{z:.2f}" for z in study.evidence(v).values()) or "no per-run maps"
        status.set(
            f"{name}     •     Scanner RAS (mm)   {ras}     •     {study.map_info['unit']}   {study.z[v]:.2f}     •     Runs   {scores}"
        )
        detail.set(
            "Image landmarks    "
            + (
                "   /   ".join(marks)
                or "None recorded. Complete on the navigator or place all four here."
            )
        )

    def click(i, e):
        if boxes[i]:
            p = from_pixel(study.ref.shape, point, VIEWS[i], boxes[i], e.x, e.y)
            if p:
                point[:] = p
                draw()

    def scroll(i, e):
        z = VIEWS[i][3]
        point[z] = int(np.clip(point[z] + np.sign(e.delta), 0, study.ref.shape[z] - 1))
        draw()

    for i in range(3):
        views.columnconfigure(i, weight=1, uniform="slice")
        c = tk.Canvas(views, background="#08101a", highlightthickness=0, width=310, height=315)
        c.grid(row=0, column=i, sticky="nsew", padx=1)
        c.bind("<Button-1>", guarded(partial(click, i)))
        c.bind("<MouseWheel>", guarded(partial(scroll, i)))
        canvases.append(c)

    def jump(step=0):
        nonlocal component_index
        mode.set(False)
        previous = study.map_info["unit"]
        study.select(key.get())
        unit = study.map_info["unit"]
        if previous != unit:
            unit_label.set(unit + " ≥")
            threshold.delete(0, "end")
            threshold.insert(0, "0.3" if unit == "r" else "3.1")
        comps = study.components(parcel.get(), float(threshold.get()))
        if comps:
            component_index = (component_index + step) % len(comps) if step else 0
            count, point[:] = comps[component_index]
            info.set(
                f"Cluster {component_index + 1} of {len(comps)}    •    {count} mm³    •    Gold is the functional ROI.    "
            )
        else:
            info.set("No cluster here at this threshold.    ")
        draw()

    ttk.Label(line(4), textvariable=status, font=("Helvetica", 13, "bold")).pack(side="left")
    edit = line(5)
    ttk.Label(edit, text="Grid width").pack(side="left")
    dimension = choose(edit, [1, 3, 5], args.size, 3)
    spacing = field(edit, "Spacing (mm)", args.spacing)

    def add():
        require(not mode.get(), "Return to the activation view first")
        require(study.key == key.get(), "Reload the selected map")
        item = study.draft(
            parcel.get(), float(threshold.get()), point, float(spacing.get()), int(dimension.get())
        )
        require(
            not any(it["ras"] == item["ras"] and it["key"] == item["key"] for it in items),
            "Already in draft",
        )
        n = (
            sum(sample["in_roi"] for sample in grid_samples(study, item))
            if item["size"] > 1
            else 1
        )
        entries.insert(
            "end",
            f"{item['region']}    /    {study.key}    /    {item['unit']} {item['value']:.2f}    /    {n} of {item['size'] ** 2} grid points in ROI",
        )
        items.append(item)

    def remove():
        if entries.curselection():
            i = entries.curselection()[0]
            items.pop(i)
            entries.delete(i)

    button(edit, "Add at crosshairs", add)
    button(edit, "Remove selected", remove)
    ttk.Label(edit, text="Width 1 adds a marker only. Grids are flat previews.").pack(side="right")
    entries = tk.Listbox(root, height=3, exportselection=False)
    entries.grid(row=6, column=0, padx=16, sticky="ew")
    controls = line(7)
    ttk.Checkbutton(controls, text="Anatomy only", variable=mode, command=guarded(draw)).pack(side="left")
    landmark = choose(controls, LANDMARKS, LANDMARKS[0], 26)

    def mark():
        require(mode.get(), "Select Anatomy only and locate the landmark on the full-head MRI")
        require(not study.brain[tuple(point)], "Point inside brain mask")
        marks[landmark.get()] = {"ras": study.ras(point), "source": "manual", "detector_version": None}
        landmark.current((landmark.current() + 1) % 4)
        draw()

    def recall():
        require(landmark.get() in marks, "This landmark has not been placed")
        mode.set(True)
        entry = marks[landmark.get()]
        point[:] = study.voxel(entry["ras"] if isinstance(entry, dict) else entry)
        draw()

    button(controls, "Record", mark)
    button(controls, "Show", recall)
    button(controls, "Clear landmarks", lambda: (marks.clear(), draw()))
    ttk.Label(line(8), textvariable=detail).pack(side="left")
    foot = line(9)

    def save():
        out = args.out or study.deriv / "brainsight" / (
            "sub-" + study.subject
        ) / datetime.now().strftime("%Y%m%d-%H%M%S")
        current = study.key
        try:
            if marks and not messagebox.askyesno("Verify landmarks",
                    "Have you checked all four points against the individual full-head MRI?", parent=root):
                return
            confirmed = [
                {
                    "name": k,
                    "ras": v["ras"],
                    "verified": True,
                    "source": v.get("source", "manual"),
                    **({"detector_version": v["detector_version"]} if v.get("detector_version") is not None else {}),
                }
                if isinstance(v, dict)
                else {"name": k, "ras": v, "verified": True, "source": "manual"}
                for k, v in marks.items()
            ]
            export(study, items, confirmed, out, not args.images_only)
        finally:
            study.select(current)
            draw()
        messagebox.showinfo(
            "Saved research draft",
            f"Review the files in {out}\n\nTransfer the entire ZIP on an approved system.\n{out}.zip",
            parent=root,
        )

    button(foot, "Save image bundle" if args.images_only else "Build research draft", save, "right")
    ttk.Label(
        foot, text="Uncorrected display thresholds    /    Verify registration and every location independently."
    ).pack(side="left")
    jump()

    def resized(_):
        try:
            draw()
        except ValueError:
            pass

    for c in canvases:
        c.bind("<Configure>", resized)
    root.mainloop()


def grid_png(study, item, out, samples):
    """One unprojected cut per proposed point, in grid order, positive grid y first."""
    side = item["size"]
    panel = Image.new("RGB", (side * 250, side * 260 + 70), "#08101a")
    pen = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=15)
    geometry = "curved" if item.get("curved") else "planar"
    pen.text(
        (12, 9),
        f"{item['region']}    /    {item['spacing']:g} mm {geometry} grid    /    DRAFT",
        font=font,
        fill="white",
    )
    pen.text(
        (12, 32),
        "Gold labels are in the functional ROI. Each slice is at the nearest T1 voxel.",
        font=font,
        fill="#e1edf9",
    )
    view = next(v for v in VIEWS if v[3] == np.argmax(np.abs(item["axes"][2])))
    for sample in samples:
        i, j = sample["i"], sample["j"]
        p = study.voxel(sample["ras"])
        x = (i + side // 2) * 250
        y = (-j + side // 2) * 260 + 62
        im, _ = render(study, p, view, 248, 216, item["region"], item["threshold"], 3)
        panel.paste(im, (x, y))
        label = NAMES.get(study.labels[p], "Outside cortical atlas")
        z = sample["value"]
        color = "#ffce53" if sample["in_roi"] else "#b7c7d9"
        pen.text((x + 6, y + 218), f"({i:+d}, {j:+d})   {sample['unit']} {z:.3f}", font=font, fill=color)
        pen.text((x + 6, y + 236), label, font=font, fill=color)
    panel.save(out)


def landmark_png(study, entry, out):
    """Three MRI cuts and a local orthographic skin view, all in scanner RAS."""
    p = study.voxel(entry["ras"])
    panel = Image.new("RGB", (1440, 435), "#08101a")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=17)
    draw.text((10, 8), entry["name"] + "    /    Review on the individual MRI", fill="white", font=font)
    for i, view in enumerate(VIEWS):
        panel.paste(render(study, p, view, 360, 360, zoom=2)[0], (i * 360, 40))
    mesh = study.head.mesh
    normal = np.asarray(entry["normal"], dtype=float)
    up = np.array([0., 0., 1.])
    if abs(normal @ up) > .95:
        up = np.array([0., 1., 0.])
    right = np.cross(up, normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal, right)
    local = (mesh.verts - entry["ras"]) @ np.array([right, up, normal]).T
    active = np.all(np.abs(local[:, :2]) < 45, axis=1) & (np.abs(local[:, 2]) < 35)
    shade = np.clip(mesh.normals @ (normal + .35 * up - .2 * right), .05, 1.)
    # Rasterize the local triangles from back to front to show the skin under the pin.
    faces = mesh.faces[active[mesh.faces].all(axis=1)]
    for face in faces[np.argsort(local[faces, 2].mean(axis=1))]:
        v = local[face, :2] * [4., -4.] + [1260., 220.]
        brightness = int(45 + 195 * shade[face].mean())
        draw.polygon([tuple(q) for q in v], fill=(brightness, int(.83 * brightness), int(.7 * brightness)))
    draw.ellipse((1254, 214, 1266, 226), outline="#7ceeff", width=2)
    draw.text((10, 404), "Scanner RAS (mm)   " + "   ".join(f"{v:.2f}" for v in entry["ras"]),
              fill="white", font=font)
    panel.save(out)
