"""Research-only trajectory and cortical grid geometry on the 1 mm RAS+ working grid."""

import numpy as np
from scipy import ndimage as ndi

TRAJECTORY_VERSION = "skin_ray_v2"
DISK_WARNING = "Skin rises {:.2f} mm above the 28 mm tangent disk. Review coil access."


def _cross(a, b):
    """Cross products for matching (..., 3) arrays without broadcast setup."""
    ax, ay, az = a.T
    bx, by, bz = b.T
    result = np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])
    # Match np.cross's contiguous XYZ layout for subsequent dot products.
    return np.ascontiguousarray(result.T)


# Normalize a 3D vector, rejecting zero or non-finite normals.
def _unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if v.shape != (3,) or not np.isfinite(length) or length < 1e-12:
        raise ValueError("Invalid normal")
    return v / length


def transport_frame(base_axes, new_z):
    """Shortest rotation between normals, with a deterministic antipodal axis."""
    x, _, z = np.asarray(base_axes, dtype=float)
    n = _unit(new_z)
    v = _cross(z, n)
    s = np.linalg.norm(v)
    if s > 1e-12:
        # Rodrigues rotation moves X by the minimal rotation mapping old Z to new Z.
        axis = v / s
        c = np.clip(z @ n, -1., 1.)
        x = c * x + s * _cross(axis, x) + (1 - c) * (axis @ x) * axis
    # At exactly opposite normals use the half-turn around X. Reproject to
    # eliminate accumulated roundoff without choosing a new anatomical twist.
    y = _unit(_cross(n, x))
    return np.array([_cross(y, n), y, n])


def axes_from_normal(normal, coil_angle=0.):
    """Rows X (wings), Y (forward, handle at -Y), Z (outward), positive about Z."""
    if not np.isfinite(coil_angle):
        raise ValueError("Invalid grid angle")
    # Transport the superior frame instead of switching reference vectors near
    # anterior/posterior. Only the exact inferior antipode needs a tie break.
    x, y, z = transport_frame([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], normal)
    theta = np.deg2rad(coil_angle)
    x = np.cos(theta) * x + np.sin(theta) * y
    return np.array([x, _cross(z, x), z])


def _wrap_degrees(angle):
    """A tiny negative angle can round to exactly 360 after float modulo."""
    wrapped = float(angle) % 360.
    return 0. if wrapped == 360. else wrapped


def brain_normal(mask, point):
    """Outward negative gradient of a 9 mm Gaussian, also at subvoxel positions."""
    p = np.asarray(point, dtype=float)
    centre = np.rint(p).astype(int)
    start = np.maximum(centre - 27, 0)
    stop = np.minimum(centre + 28, mask.shape)
    if np.any(stop <= start):
        raise ValueError("No clear boundary for a draft grid here")
    block = mask[tuple(map(slice, start, stop))]
    offsets = [np.arange(a, b) - c for a, b, c in zip(start, stop, p)]
    weights = [np.exp(-x**2 / (2 * 9**2)) for x in offsets]

    # First Gaussian moment points inward toward brain mass; negate for outward normal.
    def moment(dim):
        v = [x * w if axis == dim else w for axis, (x, w) in enumerate(zip(offsets, weights))]
        return np.einsum("i,j,k,ijk->", *v, block, optimize=True)

    mass = moment(None)
    if mass > 0:
        normal = -np.array([moment(k) for k in range(3)]) / mass
        if np.linalg.norm(normal) > .5:
            return _unit(normal)
    raise ValueError("No clear boundary for a draft grid here")


def _compute_depth_mm(study, ijk, normal, head_mask=None):
    """First exit along the outward ray. A clipped ray has unknown depth."""
    use_anatomy = head_mask is None
    if head_mask is None:
        if not study.head.envelope.full:
            return None
        head_mask = study.head.envelope.mask
    n = np.asarray(normal, dtype=float)
    if np.linalg.norm(n) < 1e-6 or not head_mask[tuple(ijk)]:
        return None
    steps = np.arange(.5, 100.5, .5)
    voxels = np.rint(ijk + steps[:, None] * (n / np.linalg.norm(n))).astype(int)
    valid = np.all((voxels >= 0) & (voxels < np.array(study.ref.shape)), axis=1)
    valid_voxels = voxels[valid]
    valid_steps = steps[valid]
    exits = np.flatnonzero(~head_mask[tuple(valid_voxels.T)])
    if not len(exits):
        return None
    first = int(exits[0])
    if use_anatomy:
        from brainsight_head import _edge_distance
        # A zero-padded crop can look like an exit even inside the working array.
        if _edge_distance(study.head, study.ras(valid_voxels[first])) <= 1.:
            return None
    return float(valid_steps[first])


def _patch_weights(d2):
    """Coil-scale 18 mm Gaussian weights multiplied by a C^2 taper vanishing smoothly at 28 mm."""
    r = np.sqrt(d2)
    t = np.clip((r - 18.) / 10., 0., 1.)
    u = 1. - t
    window = (u**3) * (1. + 3. * t + 6. * t * t)
    return np.exp(-d2 / (2. * 18.**2)) * window


def _skin_patch(mesh, c, n0):
    """Direct patch query, also used for points at a selection cutoff."""
    ids = mesh.vertex_ball(c, 28.)
    ids = ids[mesh.normals.take(ids, axis=0) @ n0 > .25]
    delta = mesh.tree.data.take(ids, axis=0) - c
    d2 = np.einsum("ij,ij->i", delta, delta)
    return ids, _patch_weights(d2)


class _SkinPatch:
    """Local search shared by the iterations of one fixed-reference solve."""

    def __init__(self, mesh, anchor, radius, ids, facing):
        self.mesh = mesh
        self.last = None
        self._set_ball(anchor, radius, ids, facing)

    def _set_ball(self, anchor, radius, ids, facing):
        self.anchor = anchor
        self.margin = radius - 28. - 1e-8
        self.near_cutoff = np.any(np.abs(facing - .25) < 1e-12)
        self.ids = ids[facing > .25]
        self.points = self.mesh.tree.data.take(self.ids, axis=0)

    def sample(self, c, n0):
        if c is self.last:
            return self.sampled
        # Reuse the seed search when it contains the 28 mm ball. Otherwise
        # leave room for a further 3 mm step. Filtering a larger ball keeps
        # the same k-d tree visit order, including in the weighted reduction.
        if np.linalg.norm(c - self.anchor) > self.margin:
            radius = 31. + 1e-8
            ids = self.mesh.vertex_ball(c, radius)
            self._set_ball(c, radius, ids, self.mesh.normals.take(ids, axis=0) @ n0)
        delta = self.points - c
        d2 = np.einsum("ij,ij->i", delta, delta)
        # At a cutoff the tree distance or the smaller dot product can round
        # differently. Defer those membership decisions to the original query.
        if self.near_cutoff or np.any(np.abs(d2 - 28.**2) < 1e-9):
            self.sampled = _skin_patch(self.mesh, c, n0)
        else:
            inside = d2 <= 28.**2
            self.sampled = self.ids[inside], _patch_weights(d2[inside])
        self.last = c
        return self.sampled


def _skin_normal(mesh, c, n0):
    """Coil-scale outward normal at an arbitrary point on the measured Skin."""
    if isinstance(mesh, _SkinPatch):
        ids, weights = mesh.sample(c, n0)
        mesh = mesh.mesh
    else:
        ids, weights = _skin_patch(mesh, c, n0)
    if not len(ids):
        return None
    vec = weights @ mesh.normals.take(ids, axis=0)
    if np.linalg.norm(vec) < 1e-12:
        return None
    return _unit(vec)


def _contact(study, point, n0):
    """Rank skin vertices to seed the ray direction, never to report a hit."""
    from brainsight_head import _edge_distance

    head = study.head
    try:
        mesh = head.mesh
    except ValueError:  # The measured tissue may have no usable skin surface.
        return None
    if mesh is None or not len(mesh.faces):
        return None
    distance, nearest = mesh.tree.query(point)
    closest = mesh.verts[nearest]
    if _edge_distance(head, closest) <= 1.:
        return None
    scale = max(30., 1.5 * distance)
    indices = mesh.vertex_ball(closest, scale)
    vertices, normals = mesh.verts.take(indices, axis=0), mesh.normals.take(indices, axis=0)
    delta = vertices - point
    dx, dy, dz = delta.T
    d_all = np.sqrt(dx**2 + dy**2 + dz**2)
    u = delta / np.maximum(d_all[:, None], 1e-6)
    alignment = np.einsum("ij,ij->i", delta, normals)
    # Pick the outer scalp contact directly above the target along the outward
    # brain normal n0 so ear/pinna valleys cannot pull contacts sideways.
    facing = normals @ n0
    eligible = (alignment > 0.) & (u @ n0 > .75) & (facing > .25)
    if not eligible.any():
        eligible = (alignment > 0.) & (delta @ n0 > 0.)
    if not eligible.any():
        return None
    candidates = np.flatnonzero(eligible)
    d = d_all[candidates]
    ray_align = u.take(candidates, axis=0) @ n0
    surf_align = alignment[candidates] / np.maximum(d, 1e-6)
    # Rank candidate skin vertices by ray alignment with n0, normal alignment, and closeness.
    score = .75 * ray_align + .15 * surf_align + .10 * (1. - d / scale)
    best = candidates[score.argmax()]
    contact = vertices[best].astype(float)
    if _edge_distance(head, contact) <= 1.:
        return None
    patch = _SkinPatch(mesh, closest, scale, indices, facing)
    normal = _skin_normal(patch, contact, n0)
    return (patch, normal) if normal is not None and (contact - point) @ normal > 0. else None


def _ray_hits(mesh, p, z):
    """All positive Skin crossings as (distance in mm, signed face cosine, face index)."""
    p, z = np.asarray(p, dtype=float), _unit(z)
    lo, hi = mesh.tree.mins - p, mesh.tree.maxes - p
    start, end = 0., np.inf
    for left, right, step in zip(lo, hi, z):
        if step > 0.:
            start, end = max(start, left / step), min(end, right / step)
        elif step < 0.:
            start, end = max(start, right / step), min(end, left / step)
        elif left > 0. or right < 0.:
            return []
    if end < start or end <= 0.:
        return []
    # Every intersection is within 2 mm of a sample along this bounded ray.
    samples = p + np.arange(start, end + 4., 4.)[:, None] * z
    groups = mesh.tri_tree.query_ball_point(samples, mesh.max_tri_radius + 2. + 1e-8,
                                             return_sorted=False)
    ids = np.unique([i for group in groups for i in group])
    if not len(ids):
        return []
    # cKDTree holds float64 coordinates even for the float32 exported Skin.
    tri = mesh.tree.data.take(mesh.faces[ids], axis=0) - p
    areas = _cross(tri[:, [1, 2, 0]], tri[:, [2, 0, 1]]) @ z
    total = areas.sum(axis=1)
    # Keep both signs. Discarding inward hits would hide re-entry at an ear.
    hit = (np.abs(total) > 1e-11) & (areas * np.sign(total)[:, None] >= -1e-9).all(axis=1)
    depths = np.einsum("ij,ij->i", areas[hit], tri[hit] @ z) / total[hit]
    faces = ids[hit]
    hits = []
    for k in np.argsort(depths, kind="stable"):
        t = float(depths[k])
        if t <= 0.:
            continue
        face = int(faces[k])
        a, b, c = mesh.tree.data[mesh.faces[face]]
        cosine = float(_unit(_cross(b - a, c - a)) @ z)
        if hits and t - hits[-1][0] <= 1e-6:
            # Shared edges and corners count as one crossing; keep the maximum outward cosine.
            if cosine > hits[-1][1]:
                hits[-1] = (hits[-1][0], cosine, face)
            continue
        hits.append((t, cosine, face))
    return hits


def _distance_to_skin(mesh, p):
    """Exact minimum over face interiors and finite edges (including corners)."""
    upper = mesh.tree.query(p)[0]
    ids = mesh.tri_tree.query_ball_point(p, upper + mesh.max_tri_radius + 1e-8)
    a, b, c = (mesh.tree.data.take(idx, axis=0) - p for idx in mesh.faces[ids].T)
    normal = _cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    inside = length > 1e-12
    normal /= np.maximum(length[:, None], 1e-12)
    d2 = np.full(len(ids), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        # Signed half-plane tests are invariant to projection along the face normal.
        inside &= np.einsum("ij,ij->i", _cross(start, end), normal) >= -1e-10
        edge = end - start
        u = -np.einsum("ij,ij->i", start, edge) / np.maximum(np.einsum("ij,ij->i", edge, edge), 1e-24)
        delta = start + np.clip(u, 0., 1.)[:, None] * edge
        d2 = np.minimum(d2, np.einsum("ij,ij->i", delta, delta))
    d2[inside] = np.einsum("ij,ij->i", normal[inside], a[inside])**2
    return float(np.sqrt(d2.min()))


def _disk_rise(mesh, c, z):
    """Maximum vertex protrusion above a 28 mm tangent disk, an access screen only."""
    c, z = np.asarray(c, dtype=float), _unit(z)
    # The support corner of the Skin bounding box bounds every height h by H.
    # For 0 <= h <= H, distance² to the midpoint is lateral² + (h - H/2)².
    # This ball therefore covers the entire outward cylinder, including high
    # rims outside the normal patch. Keep the exact plane and disk tests below.
    corner = np.where(z >= 0., mesh.tree.maxes, mesh.tree.mins)
    half = max(0., (corner - c) @ z) * .5
    ids = mesh.vertex_ball(c + half * z, np.hypot(28., half) + 1e-8)
    vertices = mesh.tree.data.take(ids, axis=0)
    delta = vertices[vertices @ z > c @ z] - c
    height = delta @ z
    lateral2 = np.einsum("ij,ij->i", delta, delta) - height**2
    return float(height[lateral2 <= 28.**2].max(initial=0.))


def _angle_deg(a, b):
    return float(np.degrees(np.arctan2(np.linalg.norm(_cross(a, b)), float(a @ b))))


def _fallback_contact(reason, depth=None):
    warning = f"{reason} Using the brain-normal fallback."
    if depth is not None:
        warning += " Depth is estimated from the head mask."
    return dict(trajectory_method="brain_normal", contact_status="fallback", scalp_ras=None,
                depth_mm=depth, tilt_deg=None, min_skin_distance_mm=None, disk_rise_mm=None,
                angle_from_brain_deg=0., contact_warnings=[warning])


def _solve_contact(study, p, n0):
    """Return (outward axis, diagnostics) without moving the cortical target."""
    from brainsight_head import _edge_distance

    head = study.head
    ijk = study.voxel(p)

    def fallback(reason):
        return n0, _fallback_contact(reason, _compute_depth_mm(study, ijk, n0))

    if not head.envelope.full:
        return fallback("Full-head anatomy is unavailable.")
    if not head.envelope.mask[ijk]:
        return fallback("The target is outside the head mask.")
    seed = _contact(study, p, n0)
    if seed is None:
        return fallback("No usable Skin patch was found away from the scan edge.")
    patch, z = seed
    mesh = head.mesh
    best = None
    best_normal = None
    for _ in range(24):
        hits = _ray_hits(mesh, p, z)
        if not hits or hits[0][1] <= 0.:
            break
        t = hits[0][0]
        c = p + t * z
        normal = _skin_normal(patch, c, n0)
        if normal is None:
            break
        tilt = _angle_deg(z, normal)
        # Keep the direction that produced this hit together with that hit,
        # even when a later iteration is worse.
        if best is None or (tilt, t) < best[:2]:
            best = (tilt, t, z, c, hits)
            best_normal = normal
        if tilt <= .005:
            break
        z = normal
    # If undamped Picard stalled or oscillated above the convergence gate,
    # retry with damped half-steps from the best valid ray found so far.
    if best is not None and best[0] > .05 and best_normal is not None:
        mid = .5 * best[2] + .5 * best_normal
        if np.linalg.norm(mid) >= 1e-12:
            z = _unit(mid)
            for _ in range(24):
                hits = _ray_hits(mesh, p, z)
                if not hits or hits[0][1] <= 0.:
                    break
                t = hits[0][0]
                c = p + t * z
                normal = _skin_normal(patch, c, n0)
                if normal is None:
                    break
                tilt = _angle_deg(z, normal)
                if (tilt, t) < best[:2]:
                    best = (tilt, t, z, c, hits)
                if tilt <= .005:
                    break
                mid = .5 * z + .5 * normal
                if np.linalg.norm(mid) < 1e-12:
                    break
                z = _unit(mid)
    if best is None:
        return fallback("No outward Skin intersection with a usable normal was found.")
    tilt, t, z, c, hits = best
    if len(hits) != 1:
        return fallback("The ray has multiple Skin crossings.")
    if tilt > .05:
        return fallback("The scalp normal did not converge within 0.05°.")
    margin = _edge_distance(head, c)
    if margin <= 1.:
        return fallback("The scalp intersection is too close to a scan edge.")
    if hits[0][1] < .5:
        return fallback("The ray grazes the Skin triangle.")
    deviation = _angle_deg(z, n0)
    if deviation > 40.:
        return fallback("The scalp normal differs from the brain normal by more than 40°.")
    # Bound the change of each scan-plane distance over the patch. Source
    # margins are in mm, while working-grid margins use the inverse affine.
    scale = max(1., np.linalg.norm(study.inv_affine[:3, :3], axis=1).max())
    if margin <= 1. + 28. * scale + 1e-8:
        ids, weights = patch.sample(c, n0)
        at_edge = _edge_distance(head, mesh.tree.data.take(ids, axis=0)) <= 1.
        if weights[at_edge].sum() > .05 * weights.sum():
            return fallback("More than 5% of the scalp patch weight lies at a scan edge.")
    minimum = _distance_to_skin(mesh, p)
    if t - minimum > 1.:
        return fallback("The ray exceeds the nearest Skin distance by more than 1 mm.")
    rise = _disk_rise(mesh, c, z)
    warnings = []
    if deviation > 30.:
        warnings.append("Steep scalp angle (>30°). Review coil access near the ear or face.")
    if rise > 2.:
        warnings.append(DISK_WARNING.format(rise))
    pose = dict(trajectory_method="scalp_normal", contact_status="ok", scalp_ras=c.tolist(),
                depth_mm=t, tilt_deg=tilt, angle_from_brain_deg=deviation,
                min_skin_distance_mm=minimum, disk_rise_mm=rise, contact_warnings=warnings)
    lesion = getattr(study, "lesion", None)
    if lesion is not None:
        pose["ray_distance_to_lesion_mm"] = lesion.ray_distance(p, c)
    return z, pose


def optimize_trajectory(study, p_target, coil_angle=0., base_axes=None, *, normal=None,
                        angle_mode="manual", site=None, region=None):
    """Solve the outward axis, then fit the center handle or transport it to a node."""
    from brainsight_plan import as_ras, finite_number, require

    require(type(angle_mode) is str and angle_mode in ("manual", "gyrus"), "Use angle_mode manual or gyrus")
    require(finite_number(coil_angle), "Invalid grid angle")
    p = as_ras(p_target)
    if normal is None:
        voxel = study.inv_affine[:3, :3] @ p + study.inv_affine[:3, 3]
        n0 = brain_normal(study.brain, voxel)
    else:
        n0 = _unit(normal)
    z, pose = _solve_contact(study, p, n0)
    if base_axes is not None:
        axes = transport_frame(base_axes, z)
    else:
        from brainsight_cortex import align_coil_to_gyrus

        gyrus = align_coil_to_gyrus(study, p, z, site=site, region=region)
        resolved = _wrap_degrees(coil_angle)
        if angle_mode == "gyrus":
            if gyrus["alignment_status"] in ("ok", "ambiguous_sign") and gyrus["gyrus_angle"] is not None:
                resolved = float(gyrus["gyrus_angle"])
            else:
                resolved = 0.
                gyrus["alignment_warnings"].append("Using the 0° fallback angle. Review handle direction.")
        axes = axes_from_normal(z, resolved)
        pose.update(gyrus, angle_mode=angle_mode, coil_angle=resolved)
    return dict(pose, axes=axes.tolist(), trajectory_version=TRAJECTORY_VERSION)


class CorticalEnvelope:
    """Smooth signed distance (positive outside) of a closed brain mask."""

    def __init__(self, study):
        from brainsight_skin import bounds

        region = bounds(study.brain, 0)
        # Extend beyond the scan before closing. Euclidean distance thresholds
        # implement an 8 mm spherical dilation and erosion without a large kernel.
        pad = 12
        mask = np.pad(study.brain[region], pad)
        dilated = ndi.distance_transform_edt(~mask) <= 8.
        closed = ndi.distance_transform_edt(dilated) > 8.
        field = np.where(
            closed,
            0.5 - ndi.distance_transform_edt(closed),
            ndi.distance_transform_edt(~closed) - 0.5,
        ).astype(np.float32)
        ndi.gaussian_filter(field, 2., output=field)
        self.field = field
        self.origin = study.ref.affine[:3, 3] + [s.start - pad for s in region]
        self.upper = np.array(field.shape) - 1

    # Trilinear signed distance inside the grid, extended linearly outside the bounding box.
    def distance(self, ras):
        xyz = np.atleast_2d(ras) - self.origin
        clipped = np.clip(xyz, 0., self.upper)
        values = ndi.map_coordinates(self.field, clipped.T, order=1, output=float, mode="nearest")
        return values + np.linalg.norm(xyz - clipped, axis=1)

    # Central-difference gradient of the signed distance field over a +/-2 mm step.
    def normals(self, ras):
        delta = np.eye(3) * 2.
        points = np.asarray(ras)[:, None, :] + np.concatenate([delta, -delta])
        values = self.distance(points.reshape(-1, 3)).reshape(-1, 6)
        return values[:, :3] - values[:, 3:]

    def bend(self, center, axes, offsets):
        """Solve for arc angle r/R on each radial line at fixed arc length r."""
        radii = np.linalg.norm(offsets, axis=1)
        z = axes[2]
        # Retain the selected depth. Ease unusually deep or exterior picks
        # toward a bounded offset away from the exact, fixed centre.
        h0 = self.distance(center)[0]
        height = h0 + (np.clip(h0, -8., 2.) - h0) * np.minimum(1., (radii / 25.)**2)

        def arc(theta):
            # Stable also at theta=0 (including the centre). Negative theta bends
            # gently outward for locally concave regions while preserving arc length.
            tangent = np.sinc(theta / np.pi)
            drop = .5 * radii * theta * np.sinc(theta / (2. * np.pi))**2
            return center + tangent[:, None] * offsets - drop[:, None] * z

        flat = self.distance(center + offsets) - height
        lo = np.where(flat > .1, radii / 1000., np.where(flat < -.1, -np.minimum(.5, radii / 25.), 0.))
        hi = np.where(flat > .1, np.minimum(np.pi * .5, radii / 12.), np.where(flat < -.1, -radii / 1000., 0.))
        # Monotonic inward displacement with increasing theta handles both convex
        # (theta > 0, R >= 12 mm, <= 90 deg) and gently concave (theta < 0) cortex.
        for _ in range(18):
            mid = (lo + hi) * .5
            outside = self.distance(arc(mid)) > height
            lo, hi = np.where(outside, mid, lo), np.where(outside, hi, mid)
        points = arc((lo + hi) * .5)
        residuals = self.distance(points) - height
        return points, residuals


def _warn_grid_steps(nodes):
    """Inspect signed handles as well as Z, without modifying the center pose."""
    by_index = {(node["i"], node["j"]): node for node in nodes}
    for (i, j), node in by_index.items():
        axes = np.asarray(node["axes"])
        for neighbor in ((i - 1, j), (i, j - 1)):
            if neighbor not in by_index:
                continue
            other = by_index[neighbor]
            frame = np.asarray(other["axes"])
            dz = _angle_deg(axes[2], frame[2])
            dh = _angle_deg(-axes[1], -frame[1])
            if max(dz, dh) > 25.:
                dest = node if (i, j) != (0, 0) else other
                dest["contact_warnings"].append(
                    f"Grid step above 25° between {(i, j)} and {neighbor} "
                    f"(Z {dz:.1f}°, handle {dh:.1f}°). Review the grid or reduce spacing.")


def curved_grid_nodes(study, p_center, center_axes, size, spacing, *, curved=True,
                      trajectory=True, center=None):
    """Return row-major nodes. Curve along the cortical envelope, then orient each coil pose."""
    origin, axes = np.asarray(p_center, float), np.asarray(center_axes, float)
    half = size // 2
    indices = [(i, j) for j in range(-half, half + 1) for i in range(-half, half + 1)]
    normals = None
    residuals = None
    if curved and size > 1:
        envelope = study.cortical_envelope
        # Bend around the local cortical envelope normal (not the tilted scalp
        # trajectory axis) so grids conform symmetrically even on off-centre scalps.
        env_n = envelope.normals(origin[None])[0]
        surf_axes = transport_frame(axes, _unit(env_n)) if np.linalg.norm(env_n) > 1e-8 else axes
        offsets = spacing * (np.asarray(indices) @ surf_axes[:2])
        points, residuals = envelope.bend(origin, surf_axes, offsets)
        # On a small head a wide grid can hit the bend limit while still in
        # air. Keeping both spacing and the radius bound is impossible there.
        # Preserve the usual out-of-T1 preview for points outside the scan.
        for k in np.flatnonzero(residuals > 2.):
            try:
                ijk = study.voxel(points[k])
            except ValueError:
                continue
            if indices[k] != (0, 0) and not study.head.envelope.mask[ijk]:
                raise ValueError(f"Curved grid node {indices[k]} cannot reach the cortical envelope. "
                                 "Reduce grid size or spacing.")
        normals = envelope.normals(points)
    else:
        offsets = spacing * (np.asarray(indices) @ axes[:2])
        points = origin + offsets
    nodes = []
    for k, ((i, j), p) in enumerate(zip(indices, points)):
        pose = dict(axes=axes.tolist(), scalp_ras=None, depth_mm=None,
                    trajectory_method="unoriented_marker")
        if i == j == 0:
            p = origin
            if center is not None:
                pose.update(center)
            elif trajectory:
                pose.update(optimize_trajectory(study, p, base_axes=axes))
        else:
            n = None if normals is None or np.linalg.norm(normals[k]) < 1e-8 else normals[k]
            if n is not None:
                pose["axes"] = transport_frame(axes, n).tolist()
            if trajectory:
                try:
                    study.voxel(p)
                except ValueError:
                    # Preserve out-of-volume nodes for preview and named export rejection.
                    pose.update(_fallback_contact(f"Grid node {(i, j)} is outside the T1."),
                                trajectory_version=TRAJECTORY_VERSION)
                else:
                    try:
                        pose = optimize_trajectory(study, p, base_axes=axes, normal=n)
                    except ValueError as exc:
                        raise ValueError(f"Grid node {(i, j)} has no usable trajectory. {exc}. "
                                         "Reduce grid size or spacing.") from exc
                    if pose["contact_status"] == "fallback":
                        pose["contact_warnings"] = [f"Grid node {(i, j)} needs review. {w}"
                                                    for w in pose["contact_warnings"]]
        if residuals is not None:
            pose["envelope_residual_mm"] = float(0. if i == j == 0 else residuals[k])
        nodes.append(dict(pose, i=i, j=j, ras=p.tolist()))
    if trajectory and size > 1:
        _warn_grid_steps(nodes)
    return nodes
