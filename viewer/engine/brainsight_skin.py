"""Full-head envelope and dependency-free (NumPy/SciPy) Surface Nets in scanner RAS."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import product

import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.spatial import cKDTree

from brainsight_plan import require


B6 = ndi.generate_binary_structure(3, 1)


# Solid 3D spherical structuring element of the given voxel radius.
def ball(radius):
    a = np.arange(-radius, radius + 1)**2
    return a[:, None, None] + a[None, :, None] + a[None, None, :] <= radius**2


# Tight bounding-box slices around a binary mask, expanded by margin.
def bounds(mask, margin):
    lo, hi = [], []
    for axis in range(3):
        present = np.flatnonzero(mask.any(axis=tuple(k for k in range(3) if k != axis)))
        require(present.size, "Empty head mask")
        lo.append(max(0, present[0] - margin))
        hi.append(min(mask.shape[axis], present[-1] + margin + 1))
    return tuple(slice(a, b) for a, b in zip(lo, hi))


# Downsample a binary mask by 2x using max-pooling (logical OR per 2x2x2 block).
def _down2(mask):
    pad = tuple((0, d % 2) for d in mask.shape)
    m = np.pad(mask, pad) if any(d % 2 for d in mask.shape) else mask
    m = m[::2] | m[1::2]
    m = m[:, ::2] | m[:, 1::2]
    return m[:, :, ::2] | m[:, :, 1::2]


def _fill(mask):
    # Connected components touching any of the six faces are external air.
    lab, count = ndi.label(~mask, B6)
    external = np.zeros(count + 1, bool)
    for k in range(3):
        external[lab.take([0, -1], axis=k)] = True
    external[0] = False
    return ~external[lab]


@dataclass
class Envelope:
    mask: np.ndarray
    threshold: float
    sigma_bg: float
    full: bool
    cuts: tuple
    brain: np.ndarray | None = None
    brain_median: float = 0.

    @cached_property
    def field(self):
        region = bounds(self.mask, 2)
        # Extra halo keeps the iso-surface closed even at a truncated FOV.
        crop = np.pad(self.mask[region], 2)
        origin = np.array([sl.start - 2 for sl in region])
        return ndi.gaussian_filter(crop, .8, output=np.float32, mode="constant"), origin


def padding_planes(t1, threshold):
    """Broad tissue cut faces at a zero-padding boundary, excluding normal air."""
    cuts = []
    for axis in range(3):
        other = tuple(i for i in range(3) if i != axis)
        support = np.flatnonzero((t1 != 0).any(axis=other))
        if not support.size:
            continue
        for side, edge in ((-1, support[0]), (1, support[-1])):
            face = np.moveaxis(t1, axis, 0)[edge]
            if np.count_nonzero(face > threshold) >= 250:
                cuts.append((axis, side, int(edge)))
    return tuple(cuts)


# Segment a closed full-head mask from T1 and brain mask, rejecting brain-only scans and ghosts.
def head_mask(t1, brain):
    med = float(np.median(t1[brain]))
    if med <= 0:
        return Envelope(brain.copy(), 0., 0., False, ())
    # The mode of the low-intensity magnitude histogram estimates Rician sigma.
    # Guard against background-zeroed T1 scans where exact zeros dominate air voxels.
    sample = t1[::2, ::2, ::2]
    bg = sample[sample < .1 * med]
    low = bg[bg > 0]
    sigma = 0.
    if low.size > 1000 and float(np.mean(bg == 0)) < .75:
        hist, bins = np.histogram(low, bins=100, range=(0., .1 * med))
        k = int(np.argmax(ndi.gaussian_filter1d(hist.astype(float), 1.5)))
        sigma = float(.5 * (bins[k] + bins[k + 1]))
    # Threshold at the stricter of 5*sigma background noise or 15% median brain intensity.
    threshold = max(5 * sigma, .15 * med)
    signal = np.ascontiguousarray(t1 > threshold)
    if sigma > .05 * med:
        # At high noise a 5-sigma seed can perforate real scalp. Retain adjacent
        # weaker voxels only where a majority of the local neighbourhood is tissue.
        weak = (t1 > 3.5 * sigma).astype(np.float32)
        support = ndi.uniform_filter(weak, size=3, mode="constant")
        signal |= (weak > 0) & (support >= .5)
    cuts = padding_planes(t1, threshold)
    # Avoid manufacturing a scalp by dilating a brain-only scan.
    if np.count_nonzero(signal & ~brain) < .08 * np.count_nonzero(brain):
        return Envelope(brain.copy(), threshold, sigma, False, cuts)
    signal |= brain
    region = bounds(signal, 9)
    b = brain[region]
    tissue = ndi.binary_opening(signal[region], B6)
    lab, count = ndi.label(tissue, B6)
    if count > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        # The dark skull can completely separate the outer shell from both hemispheres.
        significant = sizes >= max(500., .02 * sizes.max())
        tissue = significant[lab] | b
    del lab
    # Close gaps at half resolution to build a solid inner core, then seal at full resolution.
    t2, b2 = _down2(tissue), _down2(b)
    env = _fill(ndi.binary_closing(t2, ball(4)))
    core = ndi.binary_erosion(env, ball(2)) | (ndi.binary_dilation(b2, ball(3)) & env)
    core = core.repeat(2, 0).repeat(2, 1).repeat(2, 2)[tuple(slice(n) for n in tissue.shape)]
    sealed = ndi.binary_closing(tissue, B6) | core
    mask = np.zeros(brain.shape, bool)
    solid = _fill(sealed)
    # Discard detached ghosts even if their signal and volume look like tissue.
    # Wait until after sealing so a dark skull cannot detach the real scalp.
    lab, count = ndi.label(solid, B6)
    if count > 1:
        sizes = np.bincount(lab[b])
        sizes[0] = 0
        solid = lab == sizes.argmax()
    mask[region] = solid
    return Envelope(mask, threshold, sigma, True, cuts, brain, med)


def unpitched_axes(x):
    """Project scanner anterior onto the symmetry plane before the detector's PCA pitch."""
    y = np.array([0., 1., 0.]) - x[1] * x
    y /= np.linalg.norm(y)
    return y, np.cross(x, y)


def _ramp(u, a, b):
    t = np.clip((u - a) / (b - a), 0., 1.)
    return t * t * (3. - 2. * t)


def _max_projection(mask, coeff, const):
    """Exact maximum of coeff @ ijk + const over True voxels of a 3D binary mask."""
    if not mask.any():
        return None
    box = bounds(mask, 0)
    crop = mask[box]
    lo = np.array([sl.start for sl in box], dtype=float)
    axis = int(np.argmax(np.abs(coeff)))
    moved = np.moveaxis(crop, axis, 0)
    present = moved.any(axis=0)
    if coeff[axis] >= 0.:
        extreme = moved.shape[0] - 1 - moved[::-1].argmax(axis=0)
    else:
        extreme = moved.argmax(axis=0)
    a, b = np.nonzero(present)
    other = [k for k in range(3) if k != axis]
    vals = (coeff[axis] * (extreme[a, b] + lo[axis])
            + coeff[other[0]] * (a + lo[other[0]])
            + coeff[other[1]] * (b + lo[other[1]])
            + const)
    return float(vals.max())


def _nose_field(envelope, affine, t1, frame):
    """Blend measured local contrast into the anterior protrusion on the 1 mm RAS+ grid."""
    axes = np.stack((frame.x, *unpitched_axes(frame.x)))
    linear = axes @ affine[:3, :3]
    offset = axes @ (affine[:3, 3] - frame.origin)
    front = offset[1] + np.maximum(linear[1], 0.) @ (np.asarray(t1.shape) - 1)
    if front <= 0.:
        return envelope.field

    # Anchor the nose y-ramp relative to anterior brain extent (calibrated so a standard
    # ~82 mm anterior adult brain matches [103, 117] mm while adapting to smaller/larger heads),
    # and stay anterior to the midline forehead envelope.
    brain_ant = _max_projection(envelope.brain, linear[1], offset[1])
    y_start = 103. if brain_ant is None else brain_ant + 21.
    fh_corners = np.array(list(product((-22., 22.), (0., front), (5., 55.))))
    fh_vox = (fh_corners - offset) @ np.linalg.inv(linear).T
    fh_lo = np.maximum(np.floor(fh_vox.min(0)).astype(int), 0)
    fh_hi = np.minimum(np.ceil(fh_vox.max(0)).astype(int) + 1, t1.shape)
    if np.all(fh_hi > fh_lo):
        fh_reg = tuple(map(slice, fh_lo, fh_hi))
        fi, fj, fk = np.ogrid[fh_reg]
        fx = linear[0, 0] * fi + linear[0, 1] * fj + linear[0, 2] * fk + offset[0]
        fz = linear[2, 0] * fi + linear[2, 1] * fj + linear[2, 2] * fk + offset[2]
        forehead = envelope.mask[fh_reg] & (np.abs(fx) <= 22.) & (fz >= 5.) & (fz <= 55.)
        fh_ant = _max_projection(forehead, linear[1], offset[1] + float(linear[1] @ fh_lo))
        if fh_ant is not None:
            y_start = max(y_start, fh_ant + 12.)
    y_end = y_start + 14.
    if front <= y_start:
        return envelope.field

    # Only filter the nonzero support plus four voxels for the Gaussian and local maximum.
    corners = np.array(list(product((-22., 22.), (y_start, front), (-120., 25.))))
    vox = (corners - offset) @ np.linalg.inv(linear).T
    lo = np.maximum(np.floor(vox.min(0)).astype(int) - 4, 0)
    hi = np.minimum(np.ceil(vox.max(0)).astype(int) + 5, t1.shape)
    if np.any(hi <= lo):
        return envelope.field
    region = tuple(map(slice, lo, hi))
    i, j, k = np.ogrid[region]
    x, y, z = (a * i + b * j + c * k + d for (a, b, c), d in zip(linear, offset))
    # The wider facial ramps (y 65..90 and |x| 30..50) are identically one
    # wherever the two narrower nose ramps are nonzero.
    weight = (_ramp(y, y_start, y_end) * (1. - _ramp(np.abs(x), 10., 22.)) *
              (1. - _ramp(z, 5., 25.)) * _ramp(z, -120., -95.)).astype(np.float32)
    image = np.maximum(t1[region], 0.) / envelope.brain_median
    signal = ndi.gaussian_filter(image, .45, mode="constant")
    high = ndi.maximum_filter(ndi.gaussian_filter(image, .60, mode="constant"), 5, mode="constant")
    level = np.maximum(max(.04, 5. * envelope.sigma_bg / envelope.brain_median), .45 * high)
    if not np.any((weight > 0.) & (signal > level)):
        return envelope.field

    # A weak tip can lie outside the entire thresholded crop. Include the full
    # acquisition and two air voxels, without modifying the cached envelope.
    original, origin = envelope.field
    field = np.zeros(np.array(t1.shape) + 4, np.float32)
    start = origin + 2
    field[tuple(map(slice, start, start + original.shape))] = original
    patch = field[tuple(map(slice, lo + 2, hi + 2))]
    patch[:] = (1. - weight) * patch + weight * (signal / (signal + level))

    # Relabel only changed signs. Binarizing the whole field would lose the
    # subvoxel crossings and move the scalp far outside the nasal patch.
    labels, count = ndi.label(field > .5, B6)
    if count > 1:
        overlap = np.bincount(labels[2:-2, 2:-2, 2:-2][envelope.brain])
        overlap[0] = 0
        if not overlap.any():
            return envelope.field
        keep = labels == overlap.argmax()
        field[(labels != 0) & ~keep] = 0.
    else:
        keep = labels != 0
    del labels
    field[_fill(keep) & ~keep] = 1.
    return field, np.full(3, -2)


@dataclass
class Skin:
    verts: np.ndarray
    normals: np.ndarray
    faces: np.ndarray

    @cached_property
    def tree(self):
        return cKDTree(self.verts)

    def vertex_ball(self, center, radius):
        """Reuse the exact tree order for repeated searches on this Skin."""
        return self._vertex_balls(tuple(center), radius)

    @cached_property
    def _vertex_balls(self):
        tree = self.tree

        # A 5x5 grid typically needs a seed, a patch and a disk per node.
        # Cache only indices, with the lifetime of this mesh, never poses.
        @lru_cache(maxsize=96)
        def query(center, radius):
            group = tree.query_ball_point(center, radius, return_sorted=False)
            ids = np.fromiter(group, dtype=np.intp, count=len(group))
            ids.flags.writeable = False
            return ids

        return query

    @cached_property
    def tri_tree(self):
        """Face centroids for exact ray and nearest-triangle candidate searches."""
        return cKDTree(self.verts[self.faces].mean(axis=1, dtype=np.float64))

    @cached_property
    def max_tri_radius(self):
        # Every point on a triangle lies within its farthest corner's radius.
        centers = self.tri_tree.data
        return float(max(np.linalg.norm(self.verts[idx] - centers, axis=1).max(initial=0.)
                         for idx in self.faces.T))

    @cached_property
    def concavity(self):
        # Signed inward fold depth. A concave neighbourhood sits above its centre
        # along the outward normal. Diffuse over the mesh, never across an air gap.
        w = adjacency(self.faces, len(self.verts))
        h = np.sum((w @ self.verts - self.verts) * self.normals, axis=1)
        for _ in range(6):
            h = .5 * (h + w @ h)
        return h


# Row-normalized vertex adjacency matrix for Laplacian mesh smoothing.
def adjacency(faces, n):
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    # Closed, consistently wound triangles already supply both edge directions.
    a = sparse.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n))
    a.data[:] = np.repeat(1. / np.maximum(np.diff(a.indptr), 1), np.diff(a.indptr))
    return a


def _crossings(field):
    """Find each crossing once, resolving alternating 2x2 signs before splitting quads."""
    inside = field > .5
    for _ in range(12):
        edges = []
        ambiguous = []
        for axis in range(3):
            shifted = np.moveaxis(inside, axis, 0)
            crossed = shifted[1:] != shifted[:-1]
            coords = np.column_stack(np.nonzero(np.moveaxis(crossed, 0, axis))).astype(np.int32)
            edges.append(coords)
            for b in range(axis + 1, 3):
                # On an alternating face both parallel edges cross in opposite directions.
                p = coords[coords[:, b] < inside.shape[b] - 1]
                q = p.copy()
                q[:, b] += 1
                flip = np.moveaxis(crossed, 0, axis)[tuple(q.T)] & (inside[tuple(p.T)] != inside[tuple(q.T)])
                if np.any(flip):
                    p, q = p[flip], q[flip]
                    low = np.where(inside[tuple(p.T)][:, None], q, p)
                    ambiguous.append(low)
        if not ambiguous:
            return inside, edges
        # Seal the smaller opening. Only change a sign once (outside to inside).
        for pts in ambiguous:
            inside[tuple(pts.T)] = True
    raise ValueError("Could not resolve ambiguous skin topology")


def _largest_mesh_component(verts, faces, normals, *, graph=None):
    """Drop isolated pockets left by ambiguous faces, preserving outer vertex and face order."""
    if not len(faces):
        return verts, faces, normals
    if graph is None:
        graph = adjacency(faces, len(verts))
    count, labels = sparse.csgraph.connected_components(graph, directed=False)
    if count <= 1:
        return verts, faces, normals
    components = labels[faces[:, 0]]
    largest = np.bincount(components).argmax()
    keep = labels == largest
    remap = np.cumsum(keep, dtype=faces.dtype) - 1
    return verts[keep], remap[faces[components == largest]], normals[keep]


def surface_nets(envelope, affine, t1=None, frame=None):
    """A dual vertex per active cell and a quad per sign-changing edge."""
    require(envelope.full, "Insufficient non-brain tissue for skin reconstruction")
    field, origin = envelope.field
    grid_origin = origin
    if t1 is not None and frame is not None and envelope.brain is not None and envelope.brain_median > 0.:
        field, grid_origin = _nose_field(envelope, affine, t1, frame)
    # Keep interpolation and Taubin arithmetic in the original crop coordinates
    # even when the nasal field extends beyond it. This preserves scalp precision.
    shift = (grid_origin - origin).astype(np.int32)
    inside, edges = _crossings(field)
    dims = np.array(field.shape, np.int32) - 1
    stride = np.array([dims[1] * dims[2], dims[2], 1], np.int32)
    quads, points = [], []
    for axis, p in enumerate(edges):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        q = p.copy()
        q[:, axis] += 1
        lo, hi = field[tuple(p.T)], field[tuple(q.T)]
        real = (lo > .5) != (hi > .5)
        frac = np.full(len(p), .5, np.float32)
        np.divide(.5 - lo, hi - lo, where=real, out=frac)
        pt = (p + shift).astype(np.float32)
        pt[:, axis] += frac
        points.append(pt)
        # Connect the 4 dual cells sharing each crossing edge, orienting quads outward.
        base = p @ stride
        cells = np.stack((base - stride[b] - stride[c], base - stride[c], base, base - stride[b]), axis=1)
        reverse = ~inside[tuple(p.T)]
        cells[reverse] = cells[reverse, ::-1]
        quads.append(cells)
    ids, inverse = np.unique(np.concatenate(quads).ravel(), return_inverse=True)
    require(len(ids) > 100 and np.min(ids) >= 0, "No usable skin surface")
    pts = np.concatenate(points)
    counts = np.bincount(inverse)
    xyz = [np.bincount(inverse, weights=np.repeat(a, 4)) / counts for a in pts.T]
    verts = np.column_stack(xyz).astype(np.float32)
    q = inverse.astype(np.int32).reshape(-1, 4)
    faces = np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    # Taubin smoothing (alternating shrink/inflate) reduces voxel staircasing without shrinking the head.
    w = adjacency(faces, len(verts))
    for coefficient in (.5, -.53) * 6:
        verts += coefficient * (w @ verts - verts)
    verts = ((verts + origin) @ affine[:3, :3].T + affine[:3, 3]).astype(np.float32)
    if np.linalg.det(affine[:3, :3]) < 0.:
        faces = faces[:, [0, 2, 1]]
    # Compute area-weighted vertex normals from triangle cross products.
    a, b, c = (verts[ix] for ix in faces.T)
    fn = np.cross(b - a, c - a)
    vn = np.column_stack([sum(np.bincount(ix, weights=v, minlength=len(verts)) for ix in faces.T)
                          for v in fn.T])
    verts, faces, vn = _largest_mesh_component(verts, faces, vn, graph=w)
    norms = np.linalg.norm(vn, axis=1)
    require(np.all(norms > 1e-8), "Degenerate skin surface")
    return Skin(verts, (vn / norms[:, None]).astype(np.float32), faces)
