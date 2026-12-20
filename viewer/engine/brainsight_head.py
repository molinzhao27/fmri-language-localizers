"""Conservative, deterministic research proposals on an individual's full-head T1.

Coordinates, distances and thresholds use scanner RAS millimetres. No missing
landmark is extrapolated, mirrored from the other ear or automatically verified.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import ndimage as ndi, optimize
from scipy.spatial import ConvexHull, QhullError

from brainsight_plan import LANDMARKS, as_ras, require
from brainsight_skin import B6, ball, bounds, head_mask, surface_nets, unpitched_axes

DETECTOR_VERSION = "1.1"
# Geometry gates in mm: FOV margin, brain clearance, and midline symmetry limits.
MIN_FOV = 10.
MIN_BRAIN = 8.
MAX_MSP_RMS = 4.
MAX_MIDLINE_OFFSET = 6.
PROFILE_SAMPLES_PER_MM = 20


@dataclass
class Frame:
    origin: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    rms: float

    def json(self):
        return {"origin": self.origin.tolist(), "x": self.x.tolist(), "y": self.y.tolist(),
                "z": self.z.tolist(), "msp_rms_mm": self.rms}


# Center of mass of a 3D binary mask in voxel coordinates.
def _center(mask):
    return np.array([np.average(np.arange(mask.shape[k]), weights=mask.sum(axis=tuple(
        j for j in range(3) if j != k))) for k in range(3)])


def _fit_symmetry_mask(mask, affine, *, sample_selector=None, anchor_mask=None):
    """Fit a mid-sagittal symmetry plane on a 3D binary mask in scanner RAS."""
    box = bounds(mask, 12)
    lo = np.array([sl.start for sl in box])
    b = mask[box]
    boundary = b & ~ndi.binary_erosion(b, B6)
    linear = np.asarray(affine[:3, :3], dtype=float)
    voxel_sizes = np.linalg.norm(linear, axis=0)
    inv_voxel_sizes = 1. / voxel_sizes
    if sample_selector is not None:
        selected = boundary & sample_selector(box)
        points = np.argwhere(selected).astype(float)
        require(len(points) >= 100, "Insufficient boundary for a symmetry plane")
        center = points.mean(axis=0)
    else:
        points = np.argwhere(boundary).astype(float)
        require(len(points) >= 100, "Insufficient brain boundary for a symmetry plane")
        center = _center(b)
    pv = (points[::7] - center) * voxel_sizes

    def normal(theta, phi):
        t, f = np.deg2rad([theta, phi])
        return np.array([np.cos(t) * np.cos(f), np.sin(t) * np.cos(f), np.sin(f)])

    def cost(params):
        theta, phi, offset = params
        if max(abs(theta), abs(phi)) > 30 or abs(offset) > 12:
            return 64.
        n = normal(theta, phi)
        # Reflect boundary points across candidate plane in physical mm and measure distance to the opposite side.
        q = (pv - 2 * (pv @ n - offset)[:, None] * n) * inv_voxel_sizes + center
        d = ndi.map_coordinates(dist, q.T, order=1, mode="constant", cval=8.)
        return float(np.mean(np.minimum(d, 8.)**2))

    ortho_x = (abs(linear[:, 0] @ linear[:, 1]) <= 1e-4 * voxel_sizes[0] * voxel_sizes[1]
               and abs(linear[:, 0] @ linear[:, 2]) <= 1e-4 * voxel_sizes[0] * voxel_sizes[2])
    if (sample_selector is None and ortho_x and np.array_equal(b, b[::-1])
            and abs(center[0] * 2 - b.shape[0] + 1) < 1e-6):
        n_scaled, offset, rms = normal(0., 0.), 0., 0.
    else:
        # Coarse grid search over yaw/roll followed by Powell refinement.
        dist = ndi.distance_transform_edt(~boundary, sampling=voxel_sizes).astype(np.float32)
        angles = range(-20, 21, 4)
        _, t, f = min((cost((t, f, 0.)), t, f) for t in angles for f in angles)
        result = optimize.minimize(cost, [t, f, 0.], method="Powell",
                                   options={"xtol": 1e-4, "ftol": 1e-5, "maxiter": 20})
        n_scaled = normal(*result.x[:2])
        offset, rms = result.x[2], float(np.sqrt(result.fun))

    origin = linear @ (center + lo + offset * n_scaled * inv_voxel_sizes) + affine[:3, 3]
    # Transport the voxel-space plane normal covector via inv(A).T.
    x = np.linalg.inv(linear).T @ (n_scaled * voxel_sizes)
    x /= np.linalg.norm(x)
    if x[0] < 0.:
        x = -x
    y, z = unpitched_axes(x)

    if anchor_mask is not None:
        a_box = bounds(anchor_mask, 1)
        a_lo = np.array([sl.start for sl in a_box])
        a_b = anchor_mask[a_box]
        a_center = _center(a_b)
        anchor_ras = linear @ (a_center + a_lo) + affine[:3, 3]
        # Keep A-P and S-I anchored to the brain while locking lateral origin onto the fitted plane.
        origin = anchor_ras - ((anchor_ras - origin) @ x) * x
        a_boundary = a_b & ~ndi.binary_erosion(a_b, B6)
        a_points = np.argwhere(a_boundary).astype(float)
        pitch_vecs = ((a_points - a_center) @ linear.T if len(a_points) >= 100
                      else (points - center) @ linear.T)
    else:
        pitch_vecs = (points - center) @ linear.T

    # Only use a distinguishable in-plane long axis. A circular section has no pitch information.
    coords = pitch_vecs @ np.stack([y, z], axis=1)
    eigen, directions = np.linalg.eigh(coords.T @ coords)
    if eigen[1] > 1.12 * eigen[0]:
        axis = directions[:, 1]
        if axis[0] < 0:
            axis = -axis
        pitch = np.arctan2(axis[1], axis[0])
        if abs(pitch) <= np.deg2rad(30):
            y = np.cos(pitch) * y + np.sin(pitch) * z
            z = np.cross(x, y)
    return Frame(origin, x, y, z, rms)


def _fit_superior_scalp_symmetry(scalp_mask, anchor_mask, affine):
    """Fit mid-sagittal symmetry on the superior cranial vault above the brain centroid."""
    a_box = bounds(anchor_mask, 0)
    a_lo = np.array([sl.start for sl in a_box])
    a_center = _center(anchor_mask[a_box])
    z_cut = float(affine[2, :3] @ (a_center + a_lo) + affine[2, 3])

    def superior_selector(box):
        i, j, k = np.ogrid[box]
        ras_z = affine[2, 0] * i + affine[2, 1] * j + affine[2, 2] * k + affine[2, 3]
        return ras_z >= z_cut

    return _fit_symmetry_mask(scalp_mask, affine, sample_selector=superior_selector, anchor_mask=anchor_mask)


# Fit the mid-sagittal symmetry plane and head frame (X right, Y anterior, Z superior) from the brain boundary.
def symmetry_frame(brain, affine, *, lesion_mask=None, scalp_mask=None):
    lesion_bool = None
    if lesion_mask is not None:
        cand_mask = np.asarray(lesion_mask) > 0
        if cand_mask.shape == brain.shape and np.any(cand_mask & ~brain):
            lesion_bool = cand_mask
    best = None
    anchor = brain
    try:
        best = _fit_symmetry_mask(brain, affine)
    except ValueError:
        if lesion_bool is None:
            raise
    if lesion_bool is not None:
        combined = brain | lesion_bool
        try:
            cand = _fit_symmetry_mask(combined, affine)
        except ValueError:
            cand = None
        if cand is not None and (best is None or cand.rms < best.rms):
            best = cand
            anchor = combined
    if best is None:
        raise ValueError("Insufficient brain boundary for a symmetry plane")
    if best.rms > MAX_MSP_RMS and scalp_mask is not None:
        try:
            cand = _fit_superior_scalp_symmetry(scalp_mask, anchor, affine)
        except ValueError:
            cand = None
        if cand is not None and cand.rms < MAX_MSP_RMS and cand.rms < best.rms:
            best = cand
    return best


def _outer_radii(head, directions, max_radius=180.):
    """Outermost interpolated 0.5 crossings of the head envelope along given unit directions."""
    f = head.frame
    field, lo = head.envelope.field
    radii = np.arange(30., max_radius, .25)
    inv = head.study.inv_affine
    o = inv[:3, :3] @ f.origin + inv[:3, 3]
    rays = directions @ inv[:3, :3].T
    coords = o - lo + radii[None, :, None] * rays[:, None, :]
    sampled = ndi.map_coordinates(field, np.moveaxis(coords, 2, 0), order=1)
    active = sampled >= .5
    k = len(radii) - 1 - active[:, ::-1].argmax(axis=1)
    good = active.any(axis=1) & (k < len(radii) - 1)
    k = np.minimum(k, len(radii) - 2)
    i = np.arange(len(k))
    a, b = sampled[i, k], sampled[i, k + 1]
    r = radii[k] + .25 * np.clip((a - .5) / np.maximum(a - b, 1e-6), 0., 1.)
    return r, good, o, rays


def _profile(head):
    """Outermost interpolated 0.5 crossings in the mid-sagittal plane."""
    f = head.frame
    theta = np.deg2rad(np.arange(-110, 110.01, .5))
    directions = np.cos(theta)[:, None] * f.y + np.sin(theta)[:, None] * f.z
    r, good, o, rays = _outer_radii(head, directions)
    vox = o + rays * r[:, None]
    clipped = (np.minimum(vox, np.array(head.study.ref.shape) - 1 - vox) < 2).any(axis=1)
    for dim, side, edge in head.envelope.cuts:
        clipped |= side * (vox[:, dim] - edge) > -3
    if head.study.resampled:
        clipped |= head.study.source_margin_mm(f.origin + r[:, None] * directions, padding=True) < 2.
    if not good.any():
        raise ValueError("no_facial_profile")
    i = np.arange(len(r))
    r = np.interp(i, i[good], r[good])
    return theta, directions, r, clipped | ~good


# Distance of each 2D profile point inward from its convex hull (measures concavity).
def _hull_depth(chain):
    if len(chain) < 3:
        raise ValueError("incomplete_profile")
    hull = ConvexHull(np.vstack([chain, [[0., 0.]]]))
    return np.min(-(chain @ hull.equations[:, :2].T + hull.equations[:, 2]), axis=1)


def _zero_air(head, points, directions, *, with_count=False):
    """Fraction of exact-zero samples in the 15 mm of air immediately beyond a profile."""
    inv = head.study.inv_affine
    q = points[:, None] + np.arange(3., 15.1)[:, None] * directions[:, None]
    vox = q.reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]
    air = ndi.map_coordinates(head.study.t1, vox.T, order=0, cval=np.nan)
    finite = air[np.isfinite(air)]
    frac = float(np.mean(finite == 0)) if len(finite) else 0.
    return (frac, int(len(finite))) if with_count else frac


# Locate nasion and nose tip on the mid-sagittal profile, rejecting clipped or defaced scans.
def facial_points(head):
    f = head.frame
    qc = {}
    try:
        th, dirs, r, clipped = _profile(head)
        deg = np.rad2deg(th)
        win = (deg >= -65) & (deg <= 20)
        # A padded or truncated face can produce a sharp false peak on the cut plane.
        if np.any(clipped & (deg >= -42) & (deg <= 20)):
            return None, "fov_clipped", qc
        # Top-hat opening isolates the narrow nose prominence above the broader facial curve.
        top = r - ndi.grey_opening(r, size=81)
        tip = int(np.argmax(np.where(win & ~clipped, top, -np.inf)))
        qc["tip_prominence_mm"] = float(top[tip])
        if top[tip] < 5.:
            return None, "no_nose_peak", qc
        uv = np.column_stack([r * np.cos(th), r * np.sin(th)])
        above = np.flatnonzero((deg >= deg[tip]) & (deg <= deg[tip] + 75))
        chain = uv[above]
        # Nasion is the deepest concavity above the nose tip along the upper profile.
        depth = _hull_depth(chain)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
        saddle = int(np.argmax(np.where((arc >= 20) & (arc <= 75), depth, -1)))
        # A nearly level saddle can have its largest hull depth at the inferior
        # edge. Center the recessed part of the local anterior profile.
        window = np.flatnonzero((np.abs(arc - arc[saddle]) < 6.) & (depth >= depth[saddle] - 3.))
        if len(window):
            bottom = window[chain[window, 0] <= chain[window, 0].min() + .6]
            saddle = int(np.rint(np.mean(bottom)))
        nasion = above[saddle]
        qc.update(saddle_depth_mm=float(depth[saddle]), tip_to_nasion_arc_mm=float(arc[saddle]))
        if clipped[max(0, tip - 10):nasion + 6].any():
            return None, "fov_clipped", qc
        if depth[saddle] < 3. or not 30. <= arc[saddle] <= 70.:
            if uv[tip, 0] - uv[nasion, 0] < 12.:
                return None, "defaced_or_flat_profile", qc
            return None, "no_nasion_saddle", qc
        # Against Rician background a strip of exact zeros is evidence of a removed face.
        sector = np.arange(tip - 4, nasion + 4)
        directions = dirs[sector]
        front = _zero_air(head, f.origin + r[sector, None] * directions, directions)
        rear_dirs = directions - 2 * (directions @ f.y)[:, None] * f.y
        rear_r, rear_good, _, _ = _outer_radii(head, rear_dirs, max_radius=220.)
        if rear_good.any():
            rear_pts = f.origin + rear_r[rear_good, None] * rear_dirs[rear_good]
            rear, rear_count = _zero_air(head, rear_pts, rear_dirs[rear_good], with_count=True)
        else:
            box = bounds(head.envelope.mask, 0)
            corners = np.array([[a, b, c]
                                for a in (box[0].start, box[0].stop - 1)
                                for b in (box[1].start, box[1].stop - 1)
                                for c in (box[2].start, box[2].stop - 1)], dtype=float)
            aff = head.study.ref.affine
            ras_corners = corners @ aff[:3, :3].T + aff[:3, 3]
            posterior_extent = float(np.max((f.origin - ras_corners) @ f.y))
            fallback_r = max(125., posterior_extent + 3.)
            rear, rear_count = _zero_air(head, f.origin + fallback_r * rear_dirs, rear_dirs, with_count=True)
        qc.update(anterior_zero_fraction=front, posterior_zero_fraction=rear)
        if front > .7 and rear < .1 and rear_count > 0 and head.envelope.sigma_bg > 0:
            return None, "defaced", qc
        # Subnasale is the deepest concavity immediately below the nose tip.
        lower = np.flatnonzero((deg >= deg[tip] - 50) & (deg <= deg[tip]))[::-1]
        below = uv[lower]
        sn = below[int(np.argmax(_hull_depth(below)))]
        axis = uv[nasion] - sn
        perp = np.array([axis[1], -axis[0]])
        if (uv[tip] - sn) @ perp < 0:
            perp *= -1
        # Refine pronasale against the nasion-to-subnasale chord. Constrain
        # the refinement to the prominent peak so it cannot jump to the lip.
        segment = np.flatnonzero((np.abs(deg - deg[tip]) <= 15.) & (r >= r[tip] - 2.5))
        tip = segment[int(np.argmax((uv[segment] - sn) @ perp))]
        pts = [f.origin + r[k] * dirs[k] for k in (nasion, tip)]
        if (pts[1] - pts[0]) @ f.y < 12. or (pts[0] - pts[1]) @ f.z <= 0:
            return None, "defaced_or_flat_profile", qc
        return pts, None, qc
    except QhullError:
        return None, "no_nasion_saddle", qc
    except ValueError as exc:
        return None, str(exc), qc


class Head:
    def __init__(self, study):
        self.study = study

    @cached_property
    def envelope(self):
        return head_mask(self.study.t1, self.study.brain)

    @cached_property
    def mesh(self):
        # Small or asymmetric masks can still support the original whole-head
        # surface without providing a reliable frame for nasal adaptation.
        try:
            frame = self.frame if self.envelope.full and self.frame.rms <= MAX_MSP_RMS else None
        except ValueError:
            frame = None
        return surface_nets(self.envelope, self.study.ref.affine, self.study.t1, frame)

    @cached_property
    def frame(self):
        lesion = getattr(self.study, "lesion", None)
        lesion_mask = lesion.mask if lesion is not None else None
        frame = symmetry_frame(self.study.brain, self.study.ref.affine, lesion_mask=lesion_mask)
        if frame.rms > MAX_MSP_RMS and self.envelope.full:
            anchor = self.study.brain
            if lesion_mask is not None:
                lesion_bool = np.asarray(lesion_mask) > 0
                if lesion_bool.shape == anchor.shape and np.any(lesion_bool & ~anchor):
                    anchor = anchor | lesion_bool
            try:
                cand = _fit_superior_scalp_symmetry(self.envelope.mask, anchor, self.study.ref.affine)
            except ValueError:
                cand = None
            if cand is not None and cand.rms < MAX_MSP_RMS and cand.rms < frame.rms:
                frame = cand
        return frame

    @cached_property
    def face(self):
        return facial_points(self)

    @cached_property
    def proposals(self):
        return propose(self)


def _visible(points, tissue, filled, frame, side, coarse=False):
    """Trace lateral rays only until they meet tissue or escape the filled envelope."""
    if not len(points):
        return np.zeros(0, bool)
    slopes = np.tan(np.deg2rad([0, -25, 25] if coarse else [0, -15, 15, -30, 30]))
    directions = [side * frame.x + ay * frame.y + az * frame.z for ay in slopes for az in slopes]
    steps = np.arange(1., 40.1, 1.) if coarse else np.arange(.5, 40.1, .5)
    shape = np.asarray(tissue.shape)
    visible = np.zeros(len(points), bool)
    for direction in directions:
        delta = np.rint(steps[:, None] * direction / np.linalg.norm(direction)).astype(np.int32)
        # Voxel lookup is invariant to duplicate sub-voxel steps.
        delta = delta[np.any(np.diff(delta, axis=0, prepend=np.zeros((1, 3), int)), axis=1)]
        live = np.flatnonzero(~visible)
        for d in delta:
            if len(live) == 0:
                break
            q = points[live] + d
            inside = ((q >= 0) & (q < shape)).all(axis=1)
            q, live = q[inside], live[inside]
            clear = ~tissue[tuple(q.T)]
            escaped = ~filled[tuple(q.T)]
            visible[live[escaped & clear]] = True
            live = live[~escaped & clear]
    return visible


# Return the largest 6-connected component of a set of integer voxel coordinates.
def _component(points):
    lo = points.min(axis=0)
    v = points - lo
    mask = np.zeros(v.max(axis=0) + 1, bool)
    mask[tuple(v.T)] = True
    labels = ndi.label(mask, B6)[0][tuple(v.T)]
    return points[labels == np.bincount(labels).argmax()]


# Minimum distance from point p to the volume border, zero-padding cuts, or resampled source edge.
def _edge_distance(head, p):
    inv = head.study.inv_affine
    voxel = np.asarray(p) @ inv[:3, :3].T + inv[:3, 3]
    distance = np.min(np.minimum(voxel, np.asarray(head.study.ref.shape) - 1 - voxel), axis=-1)
    for axis, side, edge in head.envelope.cuts:
        distance = np.minimum(distance, side * (edge - voxel[..., axis]))
    if head.study.resampled:
        distance = np.minimum(distance, head.study.source_margin_mm(p, padding=True))
    return float(distance) if distance.ndim == 0 else distance


def find_canal(head, side):
    """Find visible deep air in each temporal ROI independently. No contralateral fallback."""
    study, frame = head.study, head.frame
    n, y, z = side * frame.x, frame.y, frame.z
    # A guard band around the search box prevents crop edges becoming candidate entrances.
    corners = np.array([frame.origin + i * n + j * y + k * z
                        for i in (30, 100) for j in (-75, 35) for k in (-85, 15)])
    vox = corners @ study.inv_affine[:3, :3].T + study.inv_affine[:3, 3]
    lo = np.maximum(np.floor(vox.min(0)).astype(int) - 4, 0)
    hi = np.minimum(np.ceil(vox.max(0)).astype(int) + 5, study.ref.shape)
    cut = tuple(slice(a, b) for a, b in zip(lo, hi))
    tissue = np.ascontiguousarray((study.t1[cut] > head.envelope.threshold) | study.brain[cut])
    if tissue.size == 0:
        return None, "fov_clipped", {}
    # Test against the raw, locally closed tissue so the coarse core cannot
    # displace the canal mouth laterally.
    filled = ndi.binary_fill_holes(ndi.binary_closing(tissue, ball(4)))
    idx = np.argwhere(~tissue & filled)
    affine = study.ref.affine
    offset = affine[:3, :3] @ lo + affine[:3, 3]
    local = (idx @ affine[:3, :3].T + offset - frame.origin) @ np.stack([n, y, z], axis=1)
    idx = idx[((local >= [30, -75, -85]) & (local <= [100, 35, 15])).all(axis=1)]
    if len(idx):
        depth = ndi.distance_transform_edt(filled)
        idx = idx[depth[tuple(idx.T)] >= 5.]
    qc = {"candidate_voxels": len(idx)}
    reason = "canal_not_visible"
    if any(axis == 2 and sign < 0 and edge >= (frame.origin[2] - affine[2, 3] - 60)
           or axis == 0 and sign == side for axis, sign, edge in head.envelope.cuts):
        reason = "fov_clipped"
    if len(idx) < 150:
        return None, reason, qc

    # Coarse-to-fine visibility check: find air pockets visible from the lateral exterior.
    coarse = idx[(idx % 2 == 0).all(axis=1)]
    visible = coarse[_visible(coarse, tissue, filled, frame, side, coarse=True)]
    if len(visible) < 5:
        return None, reason, qc
    mid = _component(visible // 2).mean(axis=0) * 2
    near = idx[np.sum((idx - mid)**2, axis=1) <= 12**2]
    visible = near[_visible(near, tissue, filled, frame, side)]
    qc["visible_voxels"] = len(visible)
    if len(visible) < 150:
        return None, reason, qc
    points = _component(visible)
    qc["canal_voxels"] = len(points)
    if len(points) < 150:
        return None, reason, qc
    # A flared medial opening can join the dark skull layer. Test the entire
    # component first, then fit the central tube without the medial flare.
    center = points.mean(axis=0)
    _, sv, vectors = np.linalg.svd(points - center, full_matrices=False)
    qc.update(axis_dot_lr=float(abs(vectors[0] @ n)), elongation=float(sv[0] / max(1e-6, sv[1])))
    if abs(vectors[0] @ n) < .75:
        return None, reason if reason == "fov_clipped" else "canal_axis_uncertain", qc
    longitudinal = points @ n
    low, high = np.quantile(longitudinal, [.12, .97])
    outer = points[longitudinal >= np.quantile(longitudinal, .7)].mean(axis=0)
    transverse = (points - outer) @ np.stack([y, z], axis=1)
    tube = points[(np.linalg.norm(transverse, axis=1) < 3.4)
                  & (longitudinal >= low) & (longitudinal <= high)]
    if len(tube) >= 100:
        center = tube.mean(axis=0)
        _, _, vectors = np.linalg.svd(tube - center, full_matrices=False)
    axis = vectors[0] * np.sign(vectors[0] @ n)
    qc["tube_axis_dot_lr"] = float(axis @ n)
    if axis @ n < .75:
        return None, "canal_axis_uncertain", qc
    # March outward along the fitted canal axis until exiting the closed head envelope.
    path = center + np.arange(0., 55., .25)[:, None] * axis
    outside = np.flatnonzero(ndi.map_coordinates(filled.view(np.uint8), path.T, order=0) == 0)
    if not len(outside):
        return None, reason, qc
    entrance = affine[:3, :3] @ path[outside[0]] + offset
    qc["canal_entrance"] = entrance.tolist()
    if _edge_distance(head, entrance) < MIN_FOV:
        return None, "fov_clipped", qc
    return entrance, None, qc


# Find the tragus notch on the skin mesh near the ear canal entrance.
def notch(head, side):
    entrance, reason, qc = find_canal(head, side)
    if entrance is None:
        return None, reason, qc
    mesh, f = head.mesh, head.frame
    outward = side * f.x
    # Identify the anterior tragal bulge independently of the posterior helix.
    # Its lateral crest provides a more stable anterior reference than the
    # apparent concavity of a voxel-sized fold at the ear canal.
    around = np.asarray(mesh.tree.query_ball_point(entrance, 18.), dtype=int)
    local = (mesh.verts[around] - entrance) @ np.stack([outward, f.y, f.z], axis=1)
    lateral, anterior, superior = local.T
    cap = ((anterior >= 2.) & (anterior <= 12.) & (np.abs(superior) < 4.) &
           (mesh.normals[around] @ outward >= .35))
    scalp = (anterior >= 12.) & (anterior < 17.) & (np.abs(superior) < 4.)
    dy, dz = 4., 8.
    if cap.sum() >= 6 and scalp.sum() >= 4:
        crest = float(np.percentile(lateral[cap], 85))
        protrusion = crest - np.median(lateral[scalp])
        qc["tragus_protrusion_mm"] = float(protrusion)
        if protrusion >= 1.5:
            top = cap & (lateral >= crest - 1.25)
            dy = float(np.median(anterior[top]))
            dz = float(np.clip(np.median(superior[top]) + 7., 6., 9.))
    prior = entrance + dy * f.y + dz * f.z
    near = np.array(mesh.tree.query_ball_point(prior, 16.), dtype=int)
    delta = mesh.verts[near] - entrance
    distance = np.linalg.norm(delta, axis=1)
    eligible = ((mesh.normals[near] @ outward >= .2) & (delta @ f.y >= -2.) &
                (delta @ outward <= 6.) & (distance >= 6.) & (distance <= 16.))
    candidates = near[eligible]
    if not len(candidates):
        return None, "no_notch_candidates", qc
    h = mesh.concavity[candidates]
    curvature = (h - h.mean()) / max(float(h.std()), .002)
    # Saturate strong curvature so a sharper but more distant helix fold cannot
    # displace the local indentation at the upper root of the tragus.
    score = np.minimum(curvature, 1.5) - np.sum((mesh.verts[candidates] - prior)**2, axis=1) / 18.
    best = int(np.argmax(score))
    p = mesh.verts[candidates[best]].astype(float)
    qc.update(concavity=float(h[best]), notch_to_canal_mm=float(np.linalg.norm(p - entrance)))
    if h[best] < .003:
        return None, "notch_not_distinct", qc
    return p, None, qc


# Distance in voxels from a point to the nearest brain voxel, capped at MIN_BRAIN.
def _clearance(study, point):
    pos = study.inv_affine[:3, :3] @ point + study.inv_affine[:3, 3]
    lo = np.maximum(np.floor(pos - MIN_BRAIN).astype(int), 0)
    hi = np.ceil(pos + MIN_BRAIN).astype(int) + 1
    brain = study.brain[tuple(slice(a, b) for a, b in zip(lo, hi))]
    near = np.argwhere(brain) + lo
    return float(np.min(np.linalg.norm(near - pos, axis=1), initial=MIN_BRAIN))


def _half_rise(distance, signal, floor):
    """Half-height of the first rise sustained over 1 mm, from exterior to interior."""
    n = PROFILE_SAMPLES_PER_MM
    if len(signal) < n:
        return None
    sustained = np.convolve(signal > floor, np.ones(n, int), mode="valid") == n
    starts = np.flatnonzero(sustained)
    if not len(starts) or starts[0] == 0:
        return None  # No measured exterior, e.g. an acquisition cut through tissue.
    k = starts[0]
    # External baseline 1.5–4 mm before the rise and the first 3 mm of tissue.
    outside = distance - distance[k]
    air = signal[(outside >= 1.5) & (outside <= 4.)]
    baseline = np.median(air) if len(air) else signal[:k].min()
    stop = k + 3 * n + 1
    peak = signal[k:stop].max()
    if baseline >= peak:
        return None
    level = .5 * (baseline + peak)
    before = np.flatnonzero(signal[:k + 1] < level)
    if not len(before):
        return None
    j = before[-1] + 1
    j += np.flatnonzero(signal[j:stop] >= level)[0]
    t = (level - signal[j - 1]) / (signal[j] - signal[j - 1])
    return distance[j - 1] + t * (distance[j] - distance[j - 1])


def _skin_offset(mesh, point, normal):
    """Nearest outward-facing triangle hit on the local normal, signed outward in mm."""
    # A pick can fall between vertices or on a tightly folded ear. Test the
    # triangles on this ray rather than projecting a neighbouring fold onto it.
    nearby = np.zeros(len(mesh.verts), bool)
    nearby[mesh.tree.query_ball_point(point, 8.)] = True
    faces = mesh.faces[nearby[mesh.faces].any(axis=1)]
    triangle = mesh.verts[faces] - point
    # Signed areas projected perpendicular to the ray give barycentric weights.
    areas = np.cross(triangle[:, [1, 2, 0]], triangle[:, [2, 0, 1]]) @ normal
    total = areas.sum(axis=1)
    hit = (total > 1e-10) & (areas >= -1e-10).all(axis=1)
    if not hit.any():
        return None
    offsets = (areas[hit] * (triangle[hit] @ normal)).sum(axis=1) / total[hit]
    return offsets[np.argmin(np.abs(offsets))]


def _image_warnings(head, point, vertex):
    """Inspect the supplied location without snapping it or treating padding as measured air."""
    study, mesh, env = head.study, head.mesh, head.envelope
    normal = mesh.normals[vertex].astype(float)
    # Search 8 mm either side, allowing another 3 mm inward to measure the rise.
    n = PROFILE_SAMPLES_PER_MM
    distance = np.arange(8 * n, -11 * n - 1, -1) / n
    ray = point + distance[:, None] * normal
    valid = _edge_distance(head, ray) >= 0.
    ray, distance = ray[valid], distance[valid]
    vox = ray @ study.inv_affine[:3, :3].T + study.inv_affine[:3, 3]
    signal = ndi.map_coordinates(study.t1, vox.T, order=1, output=float) / env.brain_median
    inward = signal[(distance >= -3.) & (distance <= 0.)]
    if not len(inward):
        return  # The scan-edge warning already flags a point outside acquired tissue.
    peak = max(0., inward.max())
    if peak < .1:
        yield (f"Weak local T1 signal (peak {100 * peak:.1f}% of median brain intensity within 3 mm inward). "
               "Verify this landmark carefully on 2D T1 slices.")
    edge = _half_rise(distance, signal, max(.04, 5. * env.sigma_bg / env.brain_median))
    if edge is not None and edge >= -8.:
        skin = 0. if np.array_equal(mesh.verts[vertex], point) else _skin_offset(mesh, point, normal)
        if abs(edge) > 2.5 or (skin is not None and abs(edge - skin) > 2.5):
            gap = "" if skin is None else f" and {abs(edge - skin):.2f} mm from Skin"
            yield (f"T1 air–skin transition is {abs(edge):.2f} mm from the landmark{gap} along the local normal. "
                   "Inspect the orthogonal 2D T1 slices.")


def _inspect(head, points, manual_names=(), *, check_image=False):
    """Apply geometry gates; mild asymmetry/margin on manual points warns instead of blocking."""
    issues, soft, stats = {}, {}, {}
    if not points:
        return issues, soft, stats
    if not head.envelope.full:
        return {name: "insufficient_scalp" for name in points}, soft, stats

    def add_soft(name, reason):
        bucket = soft.setdefault(name, [])
        if reason not in bucket:
            bucket.append(reason)

    manual = set(manual_names)
    try:
        frame = head.frame
    except ValueError:
        return {name: "poor_midline_symmetry" for name in points}, soft, stats
    if frame.rms > MAX_MSP_RMS:
        if not manual:
            return {name: "poor_midline_symmetry" for name in points}, soft, stats
        for name in points:
            if name in manual:
                add_soft(name, "poor_midline_symmetry")
            else:
                issues[name] = "poor_midline_symmetry"
    for name, p in points.items():
        side = float((p - frame.origin) @ frame.x)
        margin = _edge_distance(head, p)
        skin, vertex = head.mesh.tree.query(p)
        clearance = _clearance(head.study, p)
        stats[name] = {"skin_distance_mm": float(skin), "brain_clearance_mm_capped_at_8": clearance,
                       "fov_margin_mm": margin, "midline_offset_mm": side,
                       "normal": head.mesh.normals[vertex].tolist()}
        if check_image:
            for message in _image_warnings(head, p, vertex):
                add_soft(name, message)
        if name in issues:
            continue
        is_manual = name in manual
        max_skin = 3.0 if is_manual else 1.5
        if margin < MIN_FOV:
            if margin < 3.:
                add_soft(name, f"Near the acquired scan edge ({margin:.2f} mm margin). "
                         "This landmark may be cropped. Check the 2D T1 slices.")
            elif is_manual:
                add_soft(name, "fov_clipped")
            if not is_manual:
                issues[name] = "fov_clipped"
                continue
        if skin > max_skin:
            issues[name] = "not_on_skin"
        elif clearance < MIN_BRAIN:
            issues[name] = "insufficient_brain_clearance"
        elif name in LANDMARKS[:2]:
            if abs(side) > (15.0 if is_manual else MAX_MIDLINE_OFFSET):
                issues[name] = "off_midline"
            elif not is_manual and head.face[1]:
                issues[name] = head.face[1]
            elif (p - frame.origin) @ frame.y <= 0.:
                issues[name] = "not_anterior"
            elif is_manual and abs(side) > MAX_MIDLINE_OFFSET:
                add_soft(name, "off_midline")
        elif (name == LANDMARKS[2] and side >= 0) or (name == LANDMARKS[3] and side <= 0):
            issues[name] = "check_landmark_sides"

    def reject(pair, reason, allow_soft=False):
        any_manual = allow_soft and any(n in manual for n in pair)
        for name in pair:
            if any_manual:
                add_soft(name, reason)
            else:
                issues.setdefault(name, reason)

    bridge, tip, left, right = (points.get(name) for name in LANDMARKS)
    if bridge is not None and tip is not None:
        dist = float(np.linalg.norm(bridge - tip))
        if not 15. <= dist <= 90.:
            reject(LANDMARKS[:2], "nasion_tip_distance")
        elif not 30. <= dist <= 65.:
            reject(LANDMARKS[:2], "nasion_tip_distance", allow_soft=True)
        if (tip - bridge) @ frame.y < 12. or (bridge - tip) @ frame.z <= 0.:
            reject(LANDMARKS[:2], "nose_orientation")
    if left is not None and right is not None:
        reflected = left - 2. * ((left - frame.origin) @ frame.x) * frame.x
        span = float(np.linalg.norm(left - right))
        mismatch = float(np.linalg.norm(reflected - right))
        if not 80. <= span <= 220.:
            reject(LANDMARKS[2:], "notch_spacing")
        elif not 115. <= span <= 170.:
            reject(LANDMARKS[2:], "notch_spacing", allow_soft=True)
        if mismatch > 10.:
            reject(LANDMARKS[2:], "notch_asymmetry", allow_soft=True)
            # Keep the existing code on each row and include the pairwise advice once in exports.
            anterior, _ = unpitched_axes(frame.x)
            ap = abs((reflected - right) @ anterior)
            add_soft(LANDMARKS[2], f"Mirrored ear landmarks differ by {mismatch:.2f} mm total, "
                     f"including {ap:.2f} mm anterior–posterior (A–P). Check the notch just above "
                     "each tragus on 2D T1 slices. Earplugs can shift the tragus itself.")
        elif (115. <= span <= 170. and bridge is not None and
              abs(np.linalg.norm(bridge - left) - np.linalg.norm(bridge - right)) > 8.):
            reject(LANDMARKS[2:], "nasion_notch_asymmetry", allow_soft=True)
    if bridge is not None:
        for name, ear in zip(LANDMARKS[2:], (left, right)):
            if ear is not None and (bridge - ear) @ frame.y <= 0.:
                issues.setdefault(name, "notch_ahead_of_nasion")
    return issues, soft, stats


def _row(name, p=None, normal=None, reason=None, qc=None):
    return {"name": name, "ras": p.tolist() if p is not None else None,
            "normal": normal, "source": "auto", "verified": False,
            "status": "proposed" if p is not None else "unavailable",
            "confidence": "review_required" if p is not None else "unavailable",
            "reason": reason, "warnings": [] if reason is None else [reason],
            "qc": qc or {}, "detector_version": DETECTOR_VERSION}


# Generate unverified landmark proposals (nasion, nose tip, left/right ear) with QC diagnostics.
def propose(head):
    env = head.envelope
    points, reasons, diagnostics = {}, {}, {}
    frame = None
    if not env.full:
        reasons = dict.fromkeys(LANDMARKS, "insufficient_scalp")
    else:
        try:
            frame = head.frame
            require(frame.rms <= MAX_MSP_RMS, "poor_midline_symmetry")
            mesh = head.mesh
            pair, why, qc = head.face
            for i, name in enumerate(LANDMARKS[:2]):
                diagnostics[name] = dict(qc)
                if pair is None:
                    reasons[name] = why
                else:
                    distance, idx = mesh.tree.query(pair[i])
                    if distance > 1.5:
                        reasons[name] = "facial_surface_mismatch"
                    else:
                        points[name] = mesh.verts[idx].astype(float)
            for name, side in zip(LANDMARKS[2:], (-1, 1)):
                position, why, diagnostics[name] = notch(head, side)
                if position is None:
                    reasons[name] = why
                else:
                    points[name] = position
            issues, _, stats = _inspect(head, points)
            reasons.update(issues)
            for name, extra in stats.items():
                diagnostics[name].update(extra)
        except ValueError as exc:
            reasons = dict.fromkeys(LANDMARKS, str(exc))
    entries, warnings = [], []
    for name in LANDMARKS:
        qc = diagnostics.get(name, {})
        normal = qc.pop("normal", None)
        if name in reasons:
            warnings.append(f"{name}: {reasons[name]}")
            entries.append(_row(name, reason=reasons[name], qc=qc))
        else:
            entries.append(_row(name, points[name], normal, qc=qc))
    return {
        "landmarks": entries, "landmark_names": list(LANDMARKS), "warnings": warnings,
        "note": "Inspect and confirm each proposal on the individual MRI. " +
                (" ".join(warnings) if warnings else "No landmarks are verified automatically."),
        "detector_version": DETECTOR_VERSION, "frame": frame.json() if frame else None,
        "qc": {"threshold": env.threshold, "sigma_bg": env.sigma_bg,
               "defaced": any("defaced" in r for r in reasons.values()),
               "fov_clipped": [name for name, reason in reasons.items() if reason == "fov_clipped"]},
    }


ALIASES = {name.casefold(): name for name in LANDMARKS}
ALIASES.update({"left tragus": LANDMARKS[2], "right tragus": LANDMARKS[3], "tip of nose": LANDMARKS[1]})


# Normalize dict or list landmark inputs into a list of row dicts.
def landmark_rows(raw):
    if isinstance(raw, dict) and "landmarks" in raw:
        raw = raw["landmarks"]
    if isinstance(raw, dict):
        raw = [{**(v if isinstance(v, dict) else {"ras": v}), "name": k} for k, v in raw.items()]
    require(isinstance(raw, list), "Landmarks must be a list or name-to-coordinate object")
    require(all(isinstance(row, dict) for row in raw), "Each landmark must be an object")
    return raw


def validate_landmarks(study, raw):
    """A partial set may have valid geometry but is never exportable."""
    rows = landmark_rows(raw)
    errors, warnings, unexpected = [], [], []
    records, points = {}, {}
    for row in rows:
        supplied = str(row.get("name", "")).strip()
        name = ALIASES.get(supplied.casefold())
        if not name:
            unexpected.append(supplied)
            continue
        if name in records:
            errors.append(f"Duplicate landmark {name}.")
            continue
        records[name] = row
        if row.get("ras") is None:
            continue
        try:
            p = as_ras(row["ras"])
            study.voxel(p)
            require(row.get("source", "manual") in ("manual", "auto"), "Invalid landmark source")
            require(type(row.get("verified", False)) is bool, "verified must be a boolean")
            require(row.get("status") != "unavailable", "Unavailable proposal cannot be verified")
            points[name] = p
        except (ValueError, TypeError) as exc:
            errors.append(f"{name}: {exc}")
    missing = [name for name in LANDMARKS if name not in points]
    if unexpected:
        errors.append(f"Unexpected landmarks. missing={missing} unexpected={unexpected}")
    elif rows and missing:
        warnings.append(f"Mark all four landmarks or omit them. missing={missing} unexpected=[]")
    manual_names = [name for name in points if records[name].get("source", "manual") == "manual"]
    issues, soft, stats = _inspect(study.head, points, manual_names, check_image=True) if points else ({}, {}, {})
    errors.extend(f"{name}: {why}" for name, why in issues.items())
    warnings.extend(f"{name}: {why}" for name, reasons in soft.items() for why in reasons)
    entries = []
    for name in LANDMARKS:
        if name not in points:
            continue
        row = records[name]
        verified = row.get("verified") is True
        source = row.get("source", "manual")
        checks = stats.get(name, {})
        normal = checks.pop("normal", None)
        if source == "auto":
            original = study.head.proposals["landmarks"][LANDMARKS.index(name)]
            if original["ras"] is None or np.linalg.norm(points[name] - original["ras"]) > .1:
                errors.append(f"{name}: edited coordinates must be marked as manual.")
            checks = {**original["qc"], **checks}
        entries.append({"name": name, "ras": points[name].tolist(), "normal": normal, "source": source,
                        "verified": verified, "confirmed": verified, "qc": checks,
                        "warnings": list(soft.get(name, ())),
                        "detector_version": DETECTOR_VERSION if source == "auto" else None})
    unverified = [e["name"] for e in entries if not e["verified"]]
    if unverified:
        warnings.append(f"Unverified landmarks require explicit confirmation: {', '.join(unverified)}.")
    can_export = not errors and (not rows or (not missing and not unverified))
    return {"valid": not errors, "complete": not missing, "can_export": can_export,
            "landmarks": entries, "missing": missing, "unexpected": unexpected,
            "unverified": unverified, "errors": errors, "warnings": warnings}
