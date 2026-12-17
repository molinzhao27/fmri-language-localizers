"""Research-only trajectory and cortical grid geometry on the 1 mm RAS+ working grid."""

import numpy as np
from scipy import ndimage as ndi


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
    v = np.cross(z, n)
    s = np.linalg.norm(v)
    if s > 1e-12:
        # Rodrigues rotation moves X by the minimal rotation mapping old Z to new Z.
        axis = v / s
        c = np.clip(z @ n, -1., 1.)
        x = c * x + s * np.cross(axis, x) + (1 - c) * (axis @ x) * axis
    # At exactly opposite normals use the half-turn around X. Reproject to
    # eliminate accumulated roundoff without choosing a new anatomical twist.
    y = _unit(np.cross(n, x))
    return np.array([np.cross(y, n), y, n])


def axes_from_normal(normal, coil_angle=0.):
    """Rows X (wings), Y (forward, handle at -Y), Z (outward), positive about Z."""
    if not np.isfinite(coil_angle):
        raise ValueError("Invalid grid angle")
    # Transport the superior frame instead of switching reference vectors near
    # anterior/posterior. Only the exact inferior antipode needs a tie break.
    x, y, z = transport_frame([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], normal)
    theta = np.deg2rad(coil_angle)
    x = np.cos(theta) * x + np.sin(theta) * y
    return np.array([x, np.cross(z, x), z])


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
    exits = np.flatnonzero(~head_mask[tuple(voxels[valid].T)])
    if not len(exits):
        return None
    first = int(exits[0])
    if use_anatomy:
        from brainsight_head import _edge_distance
        # A zero-padded crop can look like an exit even inside the working array.
        if _edge_distance(study.head, study.ras(voxels[first])) <= 1.:
            return None
    return float(steps[first])


def _contact(study, point, n0):
    """Choose a real skin vertex and smooth its normal at coil scale (~18 mm)."""
    from brainsight_head import _edge_distance

    head = study.head
    try:
        mesh = head.mesh
    except ValueError:  # The measured tissue may have no usable skin surface.
        return None
    distance, nearest = mesh.tree.query(point)
    closest = mesh.verts[nearest]
    if _edge_distance(head, closest) <= 1.:
        return None
    scale = max(30., 1.5 * distance)
    indices = mesh.tree.query_ball_point(closest, scale)
    vertices, normals = mesh.verts[indices], mesh.normals[indices]
    delta = vertices - point
    d_all = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(d_all[:, None], 1e-6)
    alignment = np.einsum("ij,ij->i", delta, normals)
    # Pick the outer scalp contact directly above the target along the outward
    # brain normal n0 so ear/pinna valleys cannot pull contacts sideways.
    eligible = (alignment > 0.) & (u @ n0 > .75) & (normals @ n0 > .25)
    if not eligible.any():
        eligible = (alignment > 0.) & (delta @ n0 > 0.)
    if not eligible.any():
        return None
    d = d_all[eligible]
    ray_align = u[eligible] @ n0
    surf_align = alignment[eligible] / np.maximum(d, 1e-6)
    # Rank candidate skin vertices by ray alignment with n0, normal alignment, and closeness.
    score = .75 * ray_align + .15 * surf_align + .10 * (1. - d / scale)
    best = np.flatnonzero(eligible)[score.argmax()]
    contact = vertices[best].astype(float)
    if _edge_distance(head, contact) <= 1.:
        return None
    # Smooth at coil scale (18 mm sigma) over outward-facing scalp vertices so
    # pinna folds and small skin creases cannot swing the trajectory wildly.
    patch_indices = mesh.tree.query_ball_point(contact, 28.)
    p_verts, p_normals = mesh.verts[patch_indices], mesh.normals[patch_indices]
    offsets = p_verts - contact
    weight = np.exp(-np.einsum("ij,ij->i", offsets, offsets) / (2. * 18.**2))
    outward = (p_normals @ n0) > .25
    if not outward.any():
        outward = (p_normals @ normals[best]) > .5
    weight *= outward
    if weight.sum() <= 1e-12:
        return None
    normal = _unit(weight @ p_normals)
    return (contact, normal) if (contact - point) @ normal > 0. else None


def optimize_trajectory(study, p_target, coil_angle=0., base_axes=None, *, normal=None):
    """Return a draft target frame and the measured contact-to-target distance."""
    p = np.asarray(p_target, dtype=float)
    ijk = study.voxel(p)
    if normal is None:
        voxel = study.inv_affine[:3, :3] @ p + study.inv_affine[:3, 3]
        n0 = brain_normal(study.brain, voxel)
    else:
        n0 = _unit(normal)
    env = study.head.envelope
    hit = _contact(study, p, n0) if env.full and env.mask[ijk] else None
    if hit is None:
        z, scalp, method = n0, None, "brain_normal"
        depth = _compute_depth_mm(study, ijk, n0)
    else:
        contact, skin_normal = hit
        delta = contact - p
        depth = float(np.linalg.norm(delta))
        # Blend target-to-scalp ray and smoothed scalp normal, weighting the ray more for deeper targets.
        w = .0025 * depth**2 / (1. + .0025 * depth**2)
        z = _unit(w * delta / depth + (1. - w) * skin_normal)
        scalp, method = contact.tolist(), "scalp_normal"
    angle_deg = float(np.rad2deg(np.arccos(np.clip(z @ n0, -1., 1.))))
    axes = axes_from_normal(z, coil_angle) if base_axes is None else transport_frame(base_axes, z)
    return dict(axes=axes.tolist(), scalp_ras=scalp, depth_mm=depth,
                trajectory_method=method, angle_from_brain_deg=angle_deg)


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
        field = ndi.distance_transform_edt(~closed).astype(np.float32)
        field -= ndi.distance_transform_edt(closed)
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
                pose.update({key: center[key] for key in pose})
                if "angle_from_brain_deg" in center:
                    pose["angle_from_brain_deg"] = center["angle_from_brain_deg"]
            elif trajectory:
                pose.update(optimize_trajectory(study, p, base_axes=axes))
                pose["axes"] = axes.tolist()
        else:
            n = axes[2] if normals is None or np.linalg.norm(normals[k]) < 1e-8 else _unit(normals[k])
            if curved:
                pose["axes"] = transport_frame(axes, n).tolist()
            if trajectory:
                try:
                    study.voxel(p)
                except ValueError:
                    # Preserve out-of-volume nodes for preview and named export rejection.
                    pose["trajectory_method"] = "brain_normal"
                else:
                    if normals is None:
                        voxel = study.inv_affine[:3, :3] @ p + study.inv_affine[:3, 3]
                        try:
                            n = brain_normal(study.brain, voxel)
                        except ValueError:
                            pass  # Far outside the brain use the centre direction.
                    pose = optimize_trajectory(study, p, base_axes=axes, normal=n)
        if residuals is not None:
            pose["envelope_residual_mm"] = float(0. if i == j == 0 else residuals[k])
        nodes.append(dict(i=i, j=j, ras=p.tolist(), **pose))
    return nodes
