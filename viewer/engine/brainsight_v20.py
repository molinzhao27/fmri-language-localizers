"""Write a native, offline Brainsight 2.5 research draft from plan.json.

Only the schema and model metadata come from the local MNI template. All
coordinates, actors, scenes and relationships belong to the supplied plan.
The working grid is 1 mm axis-aligned RAS+. Surface inputs are scanner mm.
"""

import base64
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import uuid

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


TEMPLATE = Path('/Library/Application Support/Rogue Research/Brainsight/'
                'ProjectTemplates/MNIICBM152-v20.bsproj')
DRAFT = 'DRAFT.bsproj'
GRID_ATOL = 1e-6
ATOL = 1e-4  # mm for image alignment and coordinate comparisons
# Inline Swift snippet that builds and verifies macOS Foundation file bookmarks.
BOOKMARK_SCRIPT = r'''
import Foundation
do {
    struct Image: Decodable {
        let path: String
        let bookmark: Data?
    }
    let images = try JSONDecoder().decode([Image].self,
        from: FileHandle.standardInput.readDataToEndOfFile())
    for image in images {
        let url = URL(fileURLWithPath: image.path)
        let data = try image.bookmark ?? url.bookmarkData(options: [],
            includingResourceValuesForKeys: [.nameKey, .localizedNameKey, .parentDirectoryURLKey, .volumeURLKey],
            relativeTo: nil)
        var stale = false
        let resolved = try URL(resolvingBookmarkData: data, options: [.withoutUI, .withoutMounting],
            relativeTo: nil, bookmarkDataIsStale: &stale)
        guard !stale && resolved.resolvingSymlinksInPath().path == url.resolvingSymlinksInPath().path else {
            throw CocoaError(.fileReadCorruptFile)
        }
        print(data.base64EncodedString())
    }
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
'''
# SQLite table partitions for the Core Data entities written here.
TABLES = {
    'DataSetProperty': 'ACTORPROPERTY', 'LandmarkProperty': 'ACTORPROPERTY',
    'TargetProperty': 'ACTORPROPERTY', 'SurfaceProperty': 'ACTORPROPERTY',
    'Anatomical': 'DATASET', 'Overlay': 'DATASET', 'PaintSegmentation': 'DATASET',
    'Isosurface': 'RECONSTRUCTION', 'TransientSurface': 'RECONSTRUCTION',
    'LandmarkActor': 'LANDMARK', 'Trajectory': 'TARGETNODE',
    'RectangularGrid': 'TARGETNODE', 'RectangularGridNode': 'TARGETNODE',
}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _uuid():
    return str(uuid.uuid4()).upper()


def _open_readonly(path):
    path = Path(path).absolute()
    uri = path.as_uri()
    conn = None
    try:
        conn = sqlite3.connect(uri + '?mode=ro', uri=True)
        conn.execute('PRAGMA schema_version').fetchone()
    except sqlite3.OperationalError:
        if conn is not None:
            conn.close()
        wal = path.with_name(path.name + '-wal')
        if wal.exists() or wal.is_symlink():
            raise
        conn = sqlite3.connect(uri + '?mode=ro&immutable=1', uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _plist(value):
    return plistlib.dumps(value, fmt=plistlib.FMT_BINARY)


def _class(name, *parents):
    return {'$classname': name, '$classes': [name, *parents, 'NSObject']}


# Wrap objects in an NSKeyedArchiver binary plist, matching Brainsight's Core Data blobs.
def _archive(*objects):
    return _plist({'$archiver': 'NSKeyedArchiver', '$version': 100000,
                   '$top': {'root': plistlib.UID(1)}, '$objects': ['$null', *objects]})


def _transform_record(class_index, data_index):
    return {
        '$class': plistlib.UID(class_index),
        'com.rogue-research.version': 2,
        'com.rogue-research.byteOrderIsLittleEndian': True,
        'needsEstimation': True,
        'angleX': 0.0,
        'angleY': 0.0,
        'angleZ': 0.0,
        'transformData': plistlib.UID(data_index),
    }


def _matrix_bytes(matrix):
    matrix = np.asarray(matrix, dtype='<f8')
    _require(matrix.shape == (4, 4) and np.isfinite(matrix).all() and
             np.array_equal(matrix[3], [0., 0., 0., 1.]) and abs(np.linalg.det(matrix[:3, :3])) > 1e-12,
             'Expected a finite invertible affine transform')
    return matrix.tobytes()


# Pack a 4x4 float64 matrix into an archived RRTransform.
def _transform(matrix):
    return _archive(_transform_record(3, 2), _matrix_bytes(matrix), _class('RRTransform'))


def _objects(value, name, count):
    _require(isinstance(value, bytes) and value.startswith(b'bplist00'), f'Invalid {name} archive')
    archive = plistlib.loads(value)
    objects = archive.get('$objects')
    _require(archive.get('$archiver') == 'NSKeyedArchiver' and archive.get('$version') == 100000
             and archive.get('$top') == {'root': plistlib.UID(1)}
             and isinstance(objects, list) and len(objects) == count and objects[0] == '$null'
             and objects[-1] == _class(name) and isinstance(objects[1], dict)
             and objects[1].get('$class') == plistlib.UID(count - 1), f'Invalid {name} archive')
    return objects


def _read_transform(value):
    objects = _objects(value, 'RRTransform', 4)
    _require(objects[1] == _transform_record(3, 2)
             and objects[1]['com.rogue-research.byteOrderIsLittleEndian'] is True
             and objects[1]['needsEstimation'] is True
             and isinstance(objects[2], bytes) and len(objects[2]) == 128, 'Invalid RRTransform v2')
    matrix = np.frombuffer(objects[2], dtype='<f8').reshape(4, 4)
    _matrix_bytes(matrix)
    return matrix


def _translation(xyz):
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    return matrix


# Store row-vector axes as columns alongside the RAS origin.
def _pose(ras, axes):
    matrix = _translation(ras)
    matrix[:3, :3] = axes.T
    return matrix


def _point(xyz):
    _require(np.shape(xyz) == (3,) and np.isfinite(xyz).all(), 'Invalid RRPoint')
    return _archive({'$class': plistlib.UID(2), 'com.rogue-research.version': 1,
                     **{f'{axis}Value': float(v) for axis, v in zip('xyz', xyz)}},
                    _class('RRPoint'))


def _colour(red, green, blue, class_index):
    return {'NSRGB': f'{red:g} {green:g} {blue:g}\0'.encode(), 'NSColorSpace': 1,
            '$class': plistlib.UID(class_index)}


def _builtin_lut(name):
    return _archive({'$class': plistlib.UID(3), 'com.rogue-research.version': 3,
                     'com.rogue-research.uuid': plistlib.UID(2)},
                    f'com.rogue-research.{name}Lut', _class('RRLookupTable'))


def _single_colour_lut(rgb, name, identifier=None):
    # Matches the v20 single-colour LUT used by the template's overlays/paint.
    return _archive(
        {'$class': plistlib.UID(11), 'com.rogue-research.version': 3,
         'com.rogue-research.interpolationType': 0, 'com.rogue-research.numberOfPointsInLUT': 256,
         'com.rogue-research.colours': plistlib.UID(2), 'com.rogue-research.locations': plistlib.UID(6),
         'com.rogue-research.name': plistlib.UID(9), 'com.rogue-research.uuid': plistlib.UID(10),
         'com.rogue-research.isIndexed': False},
        {'NS.objects': [plistlib.UID(3)] * 2, '$class': plistlib.UID(5)},
        _colour(*rgb, 4), _class('NSColor'), _class('NSArray'),
        {'NS.objects': [plistlib.UID(7), plistlib.UID(8)], '$class': plistlib.UID(5)},
        0.0, 1.0, name, identifier or _uuid(), _class('RRLookupTable'))


def _box(shape):
    # Include the complete outer voxels, as in the template's paint editor.
    bounds = {f'min{axis}': -0.5 for axis in 'XYZ'}
    bounds.update({f'max{axis}': float(n) - 0.5 for axis, n in zip('XYZ', shape)})
    return _archive({'$class': plistlib.UID(5), 'com.rogue-research.version': 1,
                     **bounds, 'transform': plistlib.UID(2)},
                    _transform_record(4, 3), _matrix_bytes(np.eye(4)), _class('RRTransform'), _class('RRBox'))


def _surface_box(shape):
    # Matches MNIICBM152-v20.bsproj's Isosurface.ZBOX1 bounds [0.0, n - 1.0].
    bounds = {f'min{axis}': 0.0 for axis in 'XYZ'}
    bounds.update({f'max{axis}': float(n) - 1.0 for axis, n in zip('XYZ', shape)})
    return _archive({'$class': plistlib.UID(5), 'com.rogue-research.version': 1,
                     **bounds, 'transform': plistlib.UID(2)},
                    _transform_record(4, 3), _matrix_bytes(np.eye(4)), _class('RRTransform'), _class('RRBox'))


def _grid_record(shape):
    return {'$class': plistlib.UID(7), 'com.rogue-research.version': 4,
            'com.rogue-research.byteOrderIsLittleEndian': True, 'revisionCount': 1,
            **{f'size{axis}': n for axis, n in zip('XYZ', shape)}, 'sizeT': 1,
            'spacingX': 1.0, 'spacingY': 1.0, 'spacingZ': 1.0, 'spacingT': 1.0, 'originT': 0.0,
            'scalarType': 3, 'scalarsPerVoxel': 1, 'worldTransform': plistlib.UID(2),
            'voxelData': plistlib.UID(0), 'mutableVoxelData': plistlib.UID(5),
            'metadata': plistlib.UID(0), 'minVoxelValue': 0.0, 'maxVoxelValue': 1.0,
            'hasFixedValueRange': True}


def _roi_grid(mask, world):
    # Brainsight's internal near corner is Right/Anterior/Inferior, x fastest.
    data = mask[::-1, ::-1, :].astype(np.uint8).tobytes(order='F')
    return _archive(
        _grid_record(mask.shape),
        _transform_record(4, 3), _matrix_bytes(world), _class('RRTransform'),
        {'$class': plistlib.UID(6), 'NS.data': data}, _class('NSMutableData', 'NSData'),
        _class('RRStructuredGrid'))


SCANNER_FRAME = 'scanner_ras'
SURFACE_NAMES = {'cortex_midthickness': 'FreeSurfer Midthickness', 'cortex_pial': 'FreeSurfer Pial',
                 'skin': 'Skin'}
CORTEX_COLOUR = (.84, .82, .79)
SKIN_COLOUR = (1., .694, .448)
ROI_COLOUR = (1., .5, 0.)
MASK_COLOUR = (.5, 0., .5)
INT32_MAX = np.iinfo(np.int32).max


def _unit_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    length = np.linalg.norm(vectors, axis=1)
    _require(np.isfinite(length).all() and np.all(length > 1e-12), 'Invalid or zero-length mesh normals')
    return vectors / length[:, None]


def geometry_sha256(verts, faces, normals):
    """Digest scanner geometry at native GIFTI precision, independent of RRMesh index width.

    XYZ and unit normals use little-endian float32, faces use signed int64.
    Remove numerical zeroes introduced by affine round trips before hashing.
    """
    digest = hashlib.sha256(struct.pack('<QQ', len(verts), len(faces)))
    for values in (verts, _unit_vectors(normals)):
        xyz = np.array(values, dtype='<f4', order='C', copy=True)
        xyz[np.abs(xyz) < 1e-12] = 0.
        digest.update(xyz)
    digest.update(np.ascontiguousarray(faces, dtype='<i8'))
    return digest.hexdigest()


def _check_shell(verts, faces, normals, name):
    """Require closed, consistent winding and positive volume for every connected shell."""
    n = len(verts)
    _require(faces.min() >= 0 and faces.max() < n, f'{name}: mesh index out of range')
    # Pack undirected edges with one low bit for direction. A closed, consistently
    # wound surface has exactly one consecutive even/odd pair for every edge.
    starts = faces.ravel().astype(np.int64)
    ends = faces[:, [1, 2, 0]].ravel().astype(np.int64)
    _require(np.all(starts != ends) and np.all(np.bincount(starts, minlength=n) > 0),
             f'{name}: repeated triangle index or unused mesh vertex')
    edges = 2 * (np.minimum(starts, ends) * n + np.maximum(starts, ends)) + (starts > ends)
    del starts, ends
    edges.sort()
    _require(len(edges) % 2 == 0 and np.all(edges[::2] % 2 == 0)
             and np.array_equal(edges[::2] + 1, edges[1::2]) and np.all(np.diff(edges[::2]) > 0),
             f'{name}: open, non-manifold or inconsistently wound mesh topology')
    # Use the already paired undirected edges to label disconnected shells,
    # including multiple shells within one hemisphere or scalp reconstruction.
    row, col = np.divmod(edges[::2] // 2, n)
    del edges
    graph = csr_matrix((np.ones(len(row), bool), (row, col)), shape=(n, n))
    del row, col
    count, components = connected_components(graph, directed=False)
    del graph
    centre = verts.mean(axis=0, dtype=np.float64)
    volume6 = np.zeros(count, dtype=np.float64)
    agreement = 0
    # Bound the temporary vertex and cross-product buffers for full-resolution heads.
    for start in range(0, len(faces), 65536):
        tri = faces[start:start + 65536]
        a, b, c = (verts[i].astype(np.float64, copy=False) for i in tri.T)
        cross = np.cross(b - a, c - a)
        _require(np.all(np.linalg.norm(cross, axis=1) > 1e-12), f'{name}: degenerate triangle')
        signed = np.einsum('ij,ij->i', a - centre, cross)
        volume6 += np.bincount(components[tri[:, 0]], weights=signed, minlength=count)
        agreement += np.count_nonzero(np.einsum('ij,ij->i', cross, normals[tri].sum(axis=1)) > 0.)
    _require(np.isfinite(volume6).all() and np.all(volume6 > 0.),
             f'{name}: non-positive signed mesh volume in a connected component')
    # Real pial folds have ~99% agreement. Locally concave faces can disagree.
    _require(agreement / len(faces) > .90, f'{name}: mesh normals disagree with face winding')


def _check_geometry(verts, faces, normals, name, hemispheres):
    _require(verts.ndim == 2 and verts.shape[1] == 3 and 0 < 3 * len(verts) <= INT32_MAX
             and verts.dtype.kind in 'fiu' and np.isfinite(verts).all(), f'{name}: invalid mesh vertices')
    _require(faces.ndim == 2 and faces.shape[1] == 3 and len(faces) and faces.dtype.kind in 'iu'
             and faces.min() >= 0 and faces.max() < len(verts), f'{name}: invalid mesh faces or index range')
    _require(normals.shape == verts.shape and normals.dtype.kind == 'f' and np.isfinite(normals).all()
             and np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-5, rtol=0),
             f'{name}: expected finite unit mesh normals')
    if not hemispheres:
        _check_shell(verts, faces, normals, name)
        return
    for h in 'LR':
        start, stop = hemispheres[h]['vertex_range']
        first, last = hemispheres[h]['face_range']
        _check_shell(verts[start:stop], faces[first:last].astype(np.int64) - start, normals[start:stop],
                     f'{name} ({h})')


@dataclass(frozen=True)
class Mesh:
    """A scanner-RAS+ mesh passed in memory. Only metadata goes into plan.json."""
    name: str
    kind: str
    verts: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    hemispheres: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)

    def metadata(self, world):
        _check_geometry(self.verts, self.faces, self.normals, self.name, self.hemispheres)
        return dict(name=self.name, kind=self.kind, frame=SCANNER_FRAME, should_blend=self.kind != 'skin',
                    vertex_count=len(self.verts), face_count=len(self.faces), hemispheres=self.hemispheres,
                    bounds_ras_mm=[self.verts.min(axis=0).tolist(), self.verts.max(axis=0).tolist()],
                    sources=self.sources, geometry_sha256=geometry_sha256(self.verts, self.faces, self.normals),
                    rrmesh_sha256=_buffer_digest(_mesh_buffers(self, world)))


def _buffer_digest(buffers):
    """Bind every stored bit as well as the scanner-space geometry at source precision."""
    digest = hashlib.sha256()
    for buffer in buffers:
        digest.update(buffer)
    return digest.hexdigest()


def _mesh_record(wide):
    return {'$class': plistlib.UID(7), 'com.rogue-research.version': 5,
            'com.rogue-research.byteOrderIsLittleEndian': True,
            'points': plistlib.UID(2), 'connectivity': plistlib.UID(4),
            'offsets': plistlib.UID(5), 'normals': plistlib.UID(6),
            'parametricUVs': plistlib.UID(0), 'cartesianUVs': plistlib.UID(0),
            'vertexValues': plistlib.UID(0), 'scalarType': 3, 'scalarsPerPoint': 3,
            'is64Bit': wide}


def _mutable_data(raw_bytes, class_index):
    return {'$class': plistlib.UID(class_index), 'NS.data': raw_bytes}


def _mesh_buffers(mesh, world):
    # The two-axis flip is a proper rotation. Keep the original winding.
    to_internal = np.linalg.inv(world)
    points = nib.affines.apply_affine(to_internal, mesh.verts)
    normals = _unit_vectors(mesh.normals @ to_internal[:3, :3].T)
    wide = bool(3 * len(mesh.faces) > INT32_MAX or mesh.faces.max() > INT32_MAX)
    index_type = '<i8' if wide else '<i4'
    # RRConvertMeshToVTK uses SetStrips. One strip of length three per face.
    offsets = np.arange(len(mesh.faces) + 1, dtype=index_type) * 3
    return (np.ascontiguousarray(points, dtype='<f8'), np.ascontiguousarray(mesh.faces, dtype=index_type),
            offsets, np.ascontiguousarray(normals, dtype='<f8'))


def _mesh_archive(mesh, plan):
    buffers = _mesh_buffers(mesh, plan.world)
    _check_bounds(buffers[0], plan.shape, mesh.name)
    points, connectivity, offsets, normals = (b.tobytes() for b in buffers)
    return _archive(
        _mesh_record(buffers[1].itemsize == 8),
        _mutable_data(points, 3),
        _class('NSMutableData', 'NSData'),
        _mutable_data(connectivity, 3),
        _mutable_data(offsets, 3),
        _mutable_data(normals, 3),
        _class('RRMesh'),
    )


def _check_bounds(points, shape, name):
    # Surface Nets can close a boundary just outside the acquired voxel centres.
    _require(np.isfinite(points).all() and np.all(points.min(axis=0) >= -2. - ATOL)
             and np.all(points.max(axis=0) <= np.array(shape) + 1. + ATOL),
             f'{name}: mesh outside the anatomical grid')


def _check_embedded_mesh(value, meta, plan):
    name = meta['name']
    objects = _objects(value, 'RRMesh', 8)
    n, f = meta['vertex_count'], meta['face_count']
    wide = 3 * f > INT32_MAX
    header = objects[1]
    _require(header == _mesh_record(wide)
             and header['com.rogue-research.byteOrderIsLittleEndian'] is True
             and header['is64Bit'] is wide,
             f'{name}: invalid RRMesh v5 fields or nonempty vertex values')
    _require(objects[3] == _class('NSMutableData', 'NSData'),
             f'{name}: invalid RRMesh NSMutableData class')
    wrappers = [objects[2], objects[4], objects[5], objects[6]]
    index_type = np.dtype('<i8' if wide else '<i4')
    lengths = [24 * n, index_type.itemsize * 3 * f, index_type.itemsize * (f + 1), 24 * n]
    raw = []
    for wrapper, size in zip(wrappers, lengths):
        _require(isinstance(wrapper, dict)
                 and set(wrapper.keys()) == {'$class', 'NS.data'}
                 and wrapper['$class'] == plistlib.UID(3)
                 and isinstance(wrapper['NS.data'], bytes)
                 and len(wrapper['NS.data']) == size,
                 f'{name}: incorrect RRMesh vertex or face count')
        raw.append(wrapper['NS.data'])
    points = np.frombuffer(raw[0], '<f8').reshape(n, 3)
    faces = np.frombuffer(raw[1], index_type).reshape(f, 3)
    offsets = np.frombuffer(raw[2], index_type)
    normals = np.frombuffer(raw[3], '<f8').reshape(n, 3)
    _require(offsets[0] == 0 and offsets[-1] == 3 * f and np.all(np.diff(offsets) == 3),
             f'{name}: bad RRMesh triangle strip offsets')
    _check_bounds(points, plan.shape, name)
    _check_geometry(points, faces, normals, name, meta['hemispheres'])
    verts = nib.affines.apply_affine(plan.world, points)
    bounds = np.array([verts.min(axis=0), verts.max(axis=0)])
    _require(np.allclose(bounds, meta['bounds_ras_mm'], rtol=0., atol=GRID_ATOL), f'{name}: mesh bounds mismatch')
    _require(geometry_sha256(verts, faces, normals @ plan.world[:3, :3].T) == meta['geometry_sha256'],
             f'{name}: geometry_sha256 mismatch')
    _require(_buffer_digest(raw) == meta['rrmesh_sha256'], f'{name}: RRMesh buffer hash mismatch')


# Create or verify macOS file bookmarks via Swift Foundation.
def _bookmarks(paths, existing=None):
    if sys.platform != 'darwin':
        raise RuntimeError('Writing Brainsight image bookmarks requires macOS Foundation')
    images = [{'path': str(p), 'bookmark': base64.b64encode(existing[p]).decode() if existing else None}
              for p in paths]
    try:
        command = subprocess.run(['swift', '-e', BOOKMARK_SCRIPT], input=json.dumps(images),
                                 capture_output=True, text=True, check=True, timeout=60)
        result = [base64.b64decode(line, validate=True) for line in command.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        action = 'resolve the draft image bookmarks in this bundle' if existing else 'create native image bookmarks'
        detail = ''
        raw_err = getattr(exc, 'stderr', None)
        if isinstance(raw_err, bytes):
            raw_err = raw_err.decode('utf-8', errors='replace')
        if isinstance(raw_err, str):
            text = raw_err.strip()
            if text:
                if len(text) > 300:
                    text = text[:300] + '...'
                detail = f': {text}'
        raise RuntimeError(f'Could not {action} using macOS Foundation{detail}') from exc
    _require(len(result) == len(paths) and all(bookmark.startswith(b'book') for bookmark in result),
             'Foundation did not return all image bookmarks')
    return dict(zip(paths, result))


def _text(value, label):
    _require(isinstance(value, str) and value.strip() and value.isprintable(), f'Invalid {label}')
    return value


# Verify bundle containment, SHA-256, and strict 1 mm axis-aligned RAS+ NIfTI headers.
def _image(folder, name, hashes, *, allow_gz=False):
    _text(name, 'image filename')
    path = folder / name
    ok_ext = path.name.endswith(('.nii', '.nii.gz')) if allow_gz else path.suffix == '.nii'
    _require(Path(name).name == name and ok_ext and '|' not in name and not path.is_symlink(),
             f'Expected a local NIfTI filename: {name}')
    path = path.resolve(strict=True)
    _require(path.is_relative_to(folder) and path.is_file(), f'Image is outside the bundle: {name}')
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    _require(hashes.get(name) == actual, f'Image hash mismatch: {name}')
    image = nib.load(path)
    _require(isinstance(image, nib.Nifti1Image) and len(image.shape) == 3 and all(n > 1 for n in image.shape),
             f'Expected a 3D NIfTI-1 image: {name}')
    _require(image.header.get_xyzt_units()[0] == 'mm', f'Expected millimetre units: {name}')
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    _require(qcode in (0, 1, 2) and scode in (0, 1, 2) and (qcode or scode),
             f'Expected an explicit native NIfTI transform: {name}')
    _require(not (qcode and scode) or np.allclose(qform, sform, rtol=0, atol=ATOL),
             f'NIfTI qform and sform disagree: {name}')
    _require(np.isfinite(image.affine).all() and
             np.allclose(image.affine[:3, :3], np.eye(3), rtol=0, atol=GRID_ATOL),
             f'Expected an axis-aligned 1 mm RAS+ grid: {name}')
    slope = getattr(image.dataobj, 'slope', 1.0)
    inter = getattr(image.dataobj, 'inter', 0.0)
    _require(np.isfinite(slope) and np.isfinite(inter) and slope == 1.0 and inter == 0.0,
             f'Expected unscaled NIfTI intensities (scl_slope/scl_inter): {name}')
    return path, image


def _data(image, filename):
    slope = getattr(image.dataobj, 'slope', 1.0)
    inter = getattr(image.dataobj, 'inter', 0.0)
    _require(np.isfinite(slope) and np.isfinite(inter) and slope == 1.0 and inter == 0.0,
             f'Expected unscaled NIfTI intensities (scl_slope/scl_inter): {filename}')
    data = np.asanyarray(image.dataobj)
    _require(data.dtype == image.get_data_dtype() and data.dtype.kind in 'uif' and np.isfinite(data).all(),
             f'Invalid image values: {filename}')
    return data


def _scalar_type(data):
    types = ('float64', 'float32', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32')
    _require(data.dtype.name in types, f'Unsupported native scalar type: {data.dtype}')
    return types.index(data.dtype.name)


@dataclass(frozen=True)
class Overlay:
    path: Path
    name: str
    kind: str
    low: float
    high: float
    mask: np.ndarray | None
    scalar_type: int


@dataclass(frozen=True)
class Grid:
    name: str
    ras: np.ndarray
    spacing: float
    size: int
    axes: np.ndarray
    annotation_type: str = 'marker'
    curved: bool = False
    nodes: dict | None = None

    def offsets(self, *, native=False):
        """Use preview/TSV row order by default and Brainsight's X-first order for inserts."""
        half = (self.size - 1) / 2
        for outer in range(self.size):
            for inner in range(self.size):
                x, y = (outer, inner) if native else (inner, outer)
                offset = self.spacing * np.array([x - half, y - half, 0.0])
                yield x, y, offset

    def node_pose(self, x, y, offset):
        if self.nodes is None:
            return _pose(self.ras + offset @ self.axes, self.axes)
        return self.nodes[x - self.size // 2, y - self.size // 2]


@dataclass(frozen=True)
class Plan:
    subject: str
    anatomy: Path
    shape: tuple
    world: np.ndarray
    window: tuple
    overlays: list
    targets: dict
    grids: list
    landmarks: dict
    target_axes: dict = field(default_factory=dict)
    scalar_type: int = 1
    reconstructions: list = field(default_factory=list)
    scanner_sforms: frozenset = field(default_factory=frozenset)


def _number(value, label):
    _require(type(value) in (int, float) and np.isfinite(value), f'Invalid {label}')
    return float(value)


def _array(value, shape, label):
    _require(isinstance(value, list) and np.shape(value) == shape and
             all(type(v) in (int, float) for v in np.asarray(value, dtype=object).flat),
             f'Invalid {label}')
    array = np.asarray(value, dtype=float)
    _require(np.isfinite(array).all(), f'Invalid {label}')
    return array


def _axes(entry, name):
    axes = _array(entry.get('axes'), (3, 3), f'axes for {name}')
    _require(np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=ATOL) and
             np.isclose(np.linalg.det(axes), 1, rtol=0, atol=ATOL),
             f'Expected right-handed orthonormal grid axes: {name}')
    return axes


def _annotation(entry):
    kind = entry.get('annotation_type', 'marker')
    _require(kind in ('marker', 'trajectory'), f'Invalid annotation type for {entry["name"]}')
    return kind


# Check trajectory method, scalp contact, and depth consistency against the annotation type.
def _check_contact(entry, name, ras, axes, annotation):
    method = entry.get('trajectory_method')
    scalp, depth = entry.get('scalp_ras'), entry.get('depth_mm')
    version = entry.get('trajectory_version')
    if annotation == 'marker':
        _require(method in (None, 'unoriented_marker') and scalp is None and depth is None and version is None,
                 f'Unexpected trajectory on marker {name}')
        return
    _require(method in (None, 'scalp_normal', 'brain_normal'), f'Invalid trajectory method for {name}')
    _require(version in (None, 'skin_ray_v2'), f'Invalid trajectory version for {name}')
    exact = version == 'skin_ray_v2'
    if depth is not None or (exact and scalp is not None):
        depth = _number(depth, f'depth for {name}')
        _require(depth > 0., f'Invalid depth for {name}')
    if scalp is not None:
        delta = _array(scalp, (3,), f'scalp RAS for {name}') - ras
        if exact:
            # Only exact ray contacts close along the exported outward axis.
            consistent = np.linalg.norm(delta - depth * axes[2]) <= ATOL
        else:
            # Legacy trajectories blended the ray and the smoothed skin normal.
            consistent = depth is None or np.isclose(np.linalg.norm(delta), depth, rtol=0., atol=ATOL)
        _require(method != 'brain_normal' and delta @ axes[2] > 0. and consistent,
                 f'Inconsistent scalp contact for {name}')
    else:
        _require(method != 'scalp_normal', f'Missing scalp contact for {name}')


# Parse per-node poses for curved or trajectory grids and validate the centre node.
def _grid_nodes(entry, centre, axes, annotation, spacing):
    name, size = entry['name'], entry['size']
    curved = entry.get('curved', False)
    _require(type(curved) is bool, f'Invalid curved flag for {name}')
    if 'nodes' not in entry:
        _require(not curved, f'Missing curved grid nodes for {name}')
        return None, False
    raw = entry['nodes']
    _require(isinstance(raw, list) and len(raw) == size**2 and size % 2 == 1,
             f'Expected a complete odd grid for {name}')
    nodes = {}
    for node in raw:
        _require(isinstance(node, dict), f'Invalid grid node for {name}')
        i, j = node.get('i'), node.get('j')
        _require(all(type(k) is int and abs(k) <= size // 2 for k in (i, j)) and (i, j) not in nodes,
                 f'Invalid or duplicate grid node index for {name}')
        label = f'{name} ({i},{j})'
        ras = _array(node.get('ras'), (3,), f'node RAS for {label}')
        frame = _axes(node, label)
        _check_contact(node, label, ras, frame, annotation)
        _require(node.get('annotation_type', annotation) == annotation,
                 f'Grid node must inherit annotation type for {label}')
        if i == j == 0:
            _require(np.allclose(_pose(ras, frame), _pose(centre, axes), rtol=0, atol=ATOL),
                     f'Grid centre node mismatch for {name}')
        flat = centre + spacing * (i * axes[0] + j * axes[1])
        if not np.allclose(ras, flat, rtol=0, atol=ATOL):
            _require(entry.get('curved', True), f'Non-planar position on flat grid for {label}')
            curved = True
        nodes[i, j] = _pose(ras, frame)
    return nodes, curved


def _points(entries, label):
    points = {}
    for entry in entries:
        name = _text(entry['name'], f'{label} name')
        _require(name not in points, f'Duplicate {label}: {name}')
        points[name] = _array(entry['ras'], (3,), f'RAS coordinate for {name}')
    return points


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _reconstructions(raw):
    records = raw.get('reconstructions', [])
    _require(isinstance(records, list), 'Invalid reconstruction list')
    inputs = raw.get('sources', {})
    _require(isinstance(inputs, dict), 'Invalid source hashes')
    names = set()
    for meta in records:
        _require(isinstance(meta, dict), 'Invalid reconstruction metadata')
        name = _text(meta.get('name'), 'reconstruction name')
        kind = meta.get('kind')
        synthetic = kind == 'phantom' and raw['subject'] == 'TESTONLY'
        _require(isinstance(kind, str) and name not in names and (synthetic or name == SURFACE_NAMES.get(kind)),
                 f'Unexpected or duplicate reconstruction: {name}')
        names.add(name)
        n, f = meta.get('vertex_count'), meta.get('face_count')
        _require(type(n) is int and 0 < 3 * n <= INT32_MAX and type(f) is int and f > 0
                 and meta.get('frame') == SCANNER_FRAME and meta.get('should_blend') is (kind != 'skin')
                 and _sha256(meta.get('geometry_sha256')) and _sha256(meta.get('rrmesh_sha256')),
                 f'{name}: invalid reconstruction metadata or geometry_sha256')
        bounds = _array(meta.get('bounds_ras_mm'), (2, 3), f'mesh bounds for {name}')
        _require(np.all(bounds[1] > bounds[0]), f'{name}: invalid mesh bounds')
        sources = meta.get('sources')
        _require(isinstance(sources, dict) and (synthetic or (inputs and sources))
                 and all(isinstance(path, str) and path.strip() and _sha256(digest)
                         and inputs.get(path) == digest for path, digest in sources.items()),
                 f'{name}: invalid mesh source hashes')
        if not synthetic and 't1_sha256' in raw:
            # A transferred project has no derivatives. Tie every reconstruction
            # to the same anatomical inputs the original Study hashed.
            t1s = [p for p in inputs if p.endswith('_desc-preproc_T1w.nii.gz')]
            _require(len(t1s) == 1 and sources.get(t1s[0]) == raw['t1_sha256'],
                     f'{name}: mismatched T1 source')
            t1 = t1s[0]
            required = {t1, t1.removesuffix('.nii.gz') + '.json', t1.replace('preproc_T1w', 'brain_mask')}
            if kind != 'skin':
                required.add(t1.replace('preproc_T1w', 'aparcaseg_dseg'))
            _require(required <= sources.keys(), f'{name}: incomplete anatomical source hashes')
        hemis = meta.get('hemispheres')
        if kind not in ('cortex_pial', 'cortex_midthickness'):
            _require(hemis == {}, f'{name}: unexpected hemispheres')
            continue
        _require(isinstance(hemis, dict) and set(hemis) == {'L', 'R'}
                 and all(isinstance(side, dict) for side in hemis.values()), f'{name}: expected bilateral geometry')
        for key, total in [('vertex_range', n), ('face_range', f)]:
            start = 0
            for h in 'LR':
                limits = hemis[h].get(key)
                _require(isinstance(limits, list) and len(limits) == 2 and all(type(x) is int for x in limits)
                         and limits[0] == start < limits[1] <= total, f'{name}: invalid {h} {key}')
                start = limits[1]
            _require(start == total, f'{name}: incomplete {key}')
        for h in 'LR':
            available = set()
            masks = [p for p in inputs if f'_hemi-{h}_' in Path(p).name
                     and p.endswith('_desc-cortex_mask.label.gii')]
            _require(len(masks) <= 1 and all(p in sources for p in masks),
                     f'{name}: missing or ambiguous {h} cortex mask source hash')
            for surface in ('pial', 'midthickness', 'white'):
                paths = [p for p in inputs if f'_hemi-{h}_' in Path(p).name and p.endswith(f'_{surface}.surf.gii')]
                _require(len(paths) <= 1 and all(p in sources for p in paths),
                         f'{name}: missing or ambiguous {h} {surface} source hash')
                if paths:
                    available.add(surface)
            _require('pial' in available, f'{name}: missing native {h} pial source')
            method = 'pial'
            if kind == 'cortex_midthickness':
                _require(available & {'midthickness', 'white'}, f'{name}: unmeasured {h} midthickness')
                method = 'midthickness' if 'midthickness' in available else 'pial_white_average'
            _require(hemis[h].get('method') == method, f'{name}: inconsistent {h} measurement method')
    return records


def _image_world(image):
    # Left/posterior internal axes, right/anterior corner as zero, z superior.
    flip = np.diag([-1., -1., 1., 1.])
    flip[:2, 3] = np.array(image.shape[:2]) - 1
    return image.affine @ flip


def reconstruction_metadata(meshes, image):
    """Use the saved NIfTI affine so the manifest and the native buffers share a grid."""
    world = _image_world(image)
    return [mesh.metadata(world) for mesh in meshes]


# Load plan.json, validate all images and coordinates, and compute Brainsight's internal world affine.
def _load_plan(folder):
    raw = json.loads((folder / 'plan.json').read_text())
    subject = _text(raw['subject'], 'subject')
    hashes = raw.get('images')
    _require(isinstance(hashes, dict) and hashes, 'Missing or empty NIfTI image manifest (images)')
    anatomy, image = _image(folder, raw['anatomy'], hashes)
    scanner_sforms = {anatomy} if image.header['sform_code'] == 1 else set()
    if 'affine' in raw:
        recorded = _array(raw['affine'], (4, 4), 'working affine')
        _require(np.allclose(recorded, image.affine, atol=ATOL, rtol=0.), 'Plan and anatomical affine disagree')
    data = _data(image, anatomy.name)
    low, high = float(data.min()), float(data.max())
    _require(low < high, 'Anatomy has no intensity range')
    world = _image_world(image)
    _require(np.isclose(np.linalg.det(world[:3, :3]), 1., rtol=0, atol=ATOL), 'Invalid working grid orientation')
    overlays, names = [], set()
    paths = {anatomy}

    def overlay_image(filename, kind):
        path, other = _image(folder, filename, hashes, allow_gz=(kind == 'roi'))
        if other.header['sform_code'] == 1:
            scanner_sforms.add(path)
        _require(path not in paths and other.shape == image.shape and
                 np.allclose(other.affine, image.affine, rtol=0, atol=ATOL),
                 f'Overlay does not match the anatomical grid: {path.name}')
        paths.add(path)
        values = _data(other, path.name)
        if kind == 'r':
            _require(np.all(np.abs(values) <= 1.00001), f'Correlation outside [-1, 1]: {path.name}')
        return path, values

    for entry in raw['overlays']:
        name = _text(entry['name'], 'overlay name')
        kind = entry['kind']
        _require(kind in ('z', 'r', 'atlas', 'roi') and name not in names, f'Invalid or duplicate overlay: {name}')
        names.add(name)
        path, values = overlay_image(entry['file'], kind)
        lower, upper = _number(entry['min'], f'{name} min'), _number(entry['max'], f'{name} max')
        _require(lower < upper and (kind not in ('z', 'r') or lower > 0.), f'Invalid display range for {name}')
        mask = None
        if kind == 'roi':
            _require(np.all((values == 0) | (values == 1)), f'Expected a binary 0/1 ROI: {path.name}')
            mask = values == 1
        elif kind == 'atlas':
            _require(lower == .5, f'Invalid atlas background threshold for {name}')
            _require(np.all((values >= 0) & (values == np.rint(values))), f'Expected integer atlas labels: {path.name}')
        else:
            _require(upper <= float(values.max()), f'Display ceiling exceeds image maximum for {name}')
        overlays.append(Overlay(path, name, kind, lower, upper, mask, _scalar_type(values)))
    # An explicitly overridden target may have no suprathreshold voxels. Its
    # review-only NIfTI is still bound to the manifest and the working grid.
    for record in raw.get('maps', []):
        if 'review_file' in record:
            _require(record.get('unit') in ('r', 'z'), 'Invalid review map unit')
            path, values = overlay_image(record['review_file'], record['unit'])
            threshold = _number(record.get('threshold'), 'review map threshold')
            _require(threshold > 0. and float(values.max()) < threshold,
                     f'Invalid below-threshold review map: {path.name}')
    _require(set(hashes) == {p.name for p in paths}, 'Incorrect NIfTI image manifest')

    targets = _points(raw['targets'], 'target')
    target_axes = {}
    for entry in raw['targets']:
        name, annotation = entry['name'], _annotation(entry)
        if annotation == 'trajectory':
            target_axes[name] = _axes(entry, name)
        else:
            _require('axes' not in entry, f'Unexpected orientation on point marker {name}')
        _check_contact(entry, name, targets[name], target_axes.get(name), annotation)
    landmarks = _points(raw['landmarks'], 'landmark')
    centres = _points(raw['grids'], 'grid')
    grids = []
    for entry in raw['grids']:
        name, size = entry['name'], entry['size']
        spacing = _number(entry['spacing'], f'{name} spacing')
        axes = _axes(entry, name)
        _require(type(size) is int and 1 <= size <= 50 and spacing > 0, f'Invalid grid size or spacing: {name}')
        annotation = _annotation(entry)
        _check_contact(entry, name, centres[name], axes, annotation)
        nodes, curved = _grid_nodes(entry, centres[name], axes, annotation, spacing)
        grid = Grid(name, centres[name], spacing, size, axes, annotation, curved, nodes)
        grids.append(grid)
        _require(name not in targets, f'Duplicate target or grid name: {name}')

    for name, ras in [*targets.items(), *landmarks.items(), *centres.items(),
                      *((g.name, g.node_pose(x, y, offset)[:3, 3]) for g in grids for x, y, offset in g.offsets())]:
        voxel = nib.affines.apply_affine(np.linalg.inv(image.affine), ras)
        _require(np.all(voxel >= -ATOL) and np.all(voxel <= np.array(image.shape) - 1 + ATOL),
                 f'Coordinate lies outside the anatomical volume: {name}')
    _require(all(.01 <= grid.spacing <= 100 for grid in grids), 'Invalid native grid spacing')
    return Plan(subject, anatomy, image.shape, world, (low, high), overlays, targets, grids, landmarks,
                target_axes, _scalar_type(data), _reconstructions(raw), frozenset(scanner_sforms))


# Fingerprints of the installed BSProjectDocument20 model and schema. Validation
# works on a transferred bundle even if no vendor template is installed there.
MODEL_CHECKSUM = 'FBoAOhdo3TX64q1TyrNcCx9WObbI0wvZ1XfCWpGWRR8='
ENTITY_HASHES = '00648a0f1fbd101f1e295de0f9e48589167bde3710d5bb6f7f0ea4be358308cf'
ENTITY_LAYOUT = '8e8b9a81eeb8b3694d97dde506e850a3c7500aa579d6c753bc8b5a804d158b7f'
SCHEMA_HASH = '3d584a29ae46e0d9d2ab967392c38d53992c462dfba42254fe37486def28c2c9'
CACHE_HASH = '0b97f85e0ef0202dd4861b87e11950ebd7d7696e5f5e08a83bd1eee12e010ffb'
VERSION_KEY = 'com.rogue-research.xcdatamodel-version'
BUILD_KEY = 'com.rogue-research.CFBundleVersion'


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def _metadata(db):
    records = db.execute('SELECT * FROM Z_METADATA').fetchall()
    _require(len(records) == 1 and records[0]['Z_VERSION'] == 1, 'Invalid Core Data store metadata')
    info = plistlib.loads(records[0]['Z_PLIST'])
    _require(type(info.get(VERSION_KEY)) is int and info[VERSION_KEY] == 20 and
             info.get('NSStoreModelVersionIdentifiers') == ['BSProjectDocument20'],
             'Expected a Brainsight 2.5 v20 project')
    return records[0], info


def _verify_model(db):
    schema = [tuple(r) for r in db.execute('SELECT type,name,sql FROM sqlite_master ORDER BY type,name')]
    _require(_digest(schema) == SCHEMA_HASH, 'Unexpected Brainsight v20 SQLite schema')
    layout = [tuple(r) for r in db.execute('SELECT Z_ENT,Z_NAME,Z_SUPER FROM Z_PRIMARYKEY ORDER BY Z_ENT')]
    _require(len(layout) == 73 and _digest(layout) == ENTITY_LAYOUT, 'Invalid v20 entity definitions')
    cache = db.execute('SELECT Z_CONTENT FROM Z_MODELCACHE').fetchall()
    _require(len(cache) == 1 and hashlib.sha256(cache[0][0]).hexdigest() == CACHE_HASH,
             'Unexpected Brainsight v20 model cache')
    row, info = _metadata(db)
    hashes = info.get('NSStoreModelVersionHashes')
    _require(info.get('NSStoreType') == 'SQLite' and isinstance(info.get(BUILD_KEY), str)
             and info.get('NSStoreModelVersionChecksumKey') in (None, MODEL_CHECKSUM)
             and info.get('NSStoreModelVersionHashesVersion') == 3
             and isinstance(hashes, dict) and len(hashes) == 73
             and _digest(sorted((k, v.hex()) for k, v in hashes.items())) == ENTITY_HASHES,
             'Incompatible Brainsight v20 model checksum or entity hashes')
    return row, info


def _filtered_metadata(info):
    # Discard MNI-specific frames, tabs, selected views, and template store UUID.
    return {k: v for k, v in info.items()
            if k != 'NSStoreUUID' and (not k.startswith('com.') or k in (VERSION_KEY, BUILD_KEY))}


class _Store:
    """Allocate a single sequence per root entity across all of its subtypes."""

    def __init__(self, db, template):
        self.db = db
        metadata, info = _metadata(template)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA auto_vacuum=INCREMENTAL')
        for sql, in template.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
                                     "AND type IN ('table', 'index') ORDER BY type DESC"):
            db.execute(sql)
        for table in ('Z_PRIMARYKEY', 'Z_MODELCACHE'):
            for row in template.execute(f'SELECT * FROM {table}'):
                self.add_row(table, dict(row))
        db.execute('UPDATE Z_PRIMARYKEY SET Z_MAX=0')
        self.add_row('Z_METADATA', dict(Z_VERSION=metadata['Z_VERSION'], Z_UUID=_uuid(),
                                        Z_PLIST=_plist(_filtered_metadata(info))))
        self.entities = {name: (entity, parent) for entity, name, parent in
                         db.execute('SELECT Z_ENT,Z_NAME,Z_SUPER FROM Z_PRIMARYKEY')}
        self.parents = {entity: parent for entity, parent in self.entities.values()}
        self.date = time.time() - 978307200  # seconds since 2001-01-01 UTC
        self.next_pk = {}
        self.uuid_tables = {t for t in ('ZPROJECT', 'ZDATASET', 'ZWORLDTRANSFORM', 'ZRECONSTRUCTION',
                                        'ZTARGETNODE', 'ZLANDMARK', 'ZSCENE')
                            if any(c[1] == 'ZUUID' for c in db.execute(f'PRAGMA table_info({t})'))}

    def add_row(self, table, values):
        columns = ','.join(values)
        placeholders = ','.join('?' for _ in values)
        self.db.execute(f'INSERT INTO {table} ({columns}) VALUES ({placeholders})', tuple(values.values()))

    def insert(self, entity, **values):
        table = 'Z' + TABLES.get(entity, entity.upper())
        pk = self.next_pk.get(table, 1)
        self.next_pk[table] = pk + 1
        root = ent = self.entity(entity)
        while self.parents[root]:
            root = self.parents[root]
        self.db.execute('UPDATE Z_PRIMARYKEY SET Z_MAX=? WHERE Z_ENT=?', (pk, root))
        if table in self.uuid_tables and 'UUID' not in values:
            values['UUID'] = _uuid()
        self.add_row(table, {'Z_PK': pk, 'Z_ENT': ent, 'Z_OPT': 1, **{'Z' + k: v for k, v in values.items()}})
        return pk

    def entity(self, name):
        return self.entities[name][0]

    def actor(self, entity, **kwargs):
        return self.insert(entity, VISIBILITY=kwargs.pop('VISIBILITY', 1), OPACITY=kwargs.pop('OPACITY', 1.0), **kwargs)

    def file_reference(self, entity, dataset, path, bookmarks):
        self.insert('FileReference', DATASET=dataset, **{'26_DATASET': self.entity(entity)},
                    LASTKNOWNDISPLAYNAME=path.name, BOOKMARK=bookmarks[path])

    def world_transform(self, entity, dataset, archive, *, scanner_sform):
        # Brainsight 2.5 uses TYPE=1 for NIfTI:Scanner and TYPE=0 for World.
        return self.insert('WorldTransform', TYPE=int(scanner_sform), DATASET=dataset,
                           **{'22_DATASET': self.entity(entity)}, TRANSFORM=archive,
                           REGISTRATIONOVERLAY=dataset if entity == 'Overlay' else None)


# (interface group, dimension, slice mask, zoom group)
STOCK_VIEWS = {
    'Sagittal': ('2DMPR', 2, 1, 1), 'Coronal': ('2DMPR', 2, 2, 1), 'Transverse': ('2DMPR', 2, 4, 1),
    'Inline': ('2DOblique', 2, 8, 1), 'Inline90': ('2DOblique', 2, 16, 1),
    'Perpendicular': ('2DOblique', 2, 32, 1), '3DMPR': ('3DMPR', 3, 0xE00000000, 0),
}
RECONSTRUCTION_VIEW = ('Reconstructions', 3, 0, 0)
VARIANTS = ('', 'AllSubjectLandmarks', 'AllTargets')
ISOLATION_VIEWS = ('Sagittal', 'Coronal', 'Transverse', '3DMPR')


def _scene_fields(view, variant='', *, isolation=False):
    group, dimension, slices, zoom = view
    return dict(DIMENSION=dimension, SLICES=slices, ZOOMGROUP=zoom, WASUSERCREATED=0,
                INTERFACEGROUP='scene.interfacegroup.' + group,
                HASANATOMICAL=1, HASALLUSEROVERLAYS=int(not isolation),
                HASSOMEMASKOVERLAYS=int(isolation),
                HASALLSUBJECTLANDMARKS=int(variant == 'AllSubjectLandmarks'), HASALLTARGETS=int(variant == 'AllTargets'),
                HASALLATLASSPACELANDMARKS=0, HASALLELECTRODES=0, HASALLONSETS=0, HASALLPLACEDCHAMBERS=0,
                HASALLREFINEMENTLANDMARKS=0, HASALLSAMPLES=0, HASALLSCALINGLANDMARKS=0,
                RECTANGLESOPERATION=0, RECTANGLESUSEAUTORANGE=1, RECTANGLESLOOKUPTABLE=_builtin_lut('jet'))


def _write_scenes(store, anatomy, datasets, paints, reconstructions, landmarks, targets):
    def join(table, objects, scene):
        for pk in objects:
            store.db.execute(f'INSERT INTO {table} VALUES (?,?)', (pk, scene))

    def ordinary(identifier, view, name=None, reconstruction=None):
        for variant in VARIANTS:
            suffix = '&' + variant if reconstruction and variant else variant
            scene = store.insert('Scene', UUID=identifier + suffix, NAME=name, CREATIONDATE=store.date,
                                 **_scene_fields(view, variant))
            join('Z_22SCENESWEAK', datasets, scene)
            if reconstruction:
                join('Z_44SCENESSTRONG', [reconstruction], scene)
            if variant == 'AllSubjectLandmarks':
                join('Z_33SCENESWEAK', landmarks, scene)
            if variant == 'AllTargets':
                join('Z_62SCENESWEAK', targets, scene)

    for view, attrs in STOCK_VIEWS.items():
        ordinary('scene.' + view, attrs)
    for pk, identifier, name in reconstructions:
        # The unsuffixed scene is the prototype for future Session Perform views.
        ordinary(identifier, RECONSTRUCTION_VIEW, name, pk)
        store.date += .001
    for paint, mask, identifier in paints:
        for view in ISOLATION_VIEWS:
            scene = store.insert('Scene', UUID=f'{identifier}&IsolationOverlay-{view}', NAME='scene.' + view,
                                 CREATIONDATE=store.date, **_scene_fields(STOCK_VIEWS[view], isolation=True))
            join('Z_22SCENESWEAK', [anatomy], scene)
            join('Z_22SCENESSTRONG', [paint, mask], scene)


def _colour_archive(rgb):
    return _archive(_colour(*rgb, 2), _class('NSColor'))


def _dataset_property(store, pk, entity, bounds, lut, *, visible=1, opacity=1., below=1, above=0):
    store.actor('DataSetProperty', DEFAULTDATASET=pk, **{'22_DEFAULTDATASET': store.entity(entity)},
                VISIBILITY=visible, OPACITY=opacity, USEMODIFIEDSTRUCTUREDGRID=0,
                TRANSPARENTBELOWMIN=below, TRANSPARENTABOVEMAX=above,
                THRESHOLDMIN=bounds[0], THRESHOLDMAX=bounds[1], LOOKUPTABLE=lut,
                SHOWVECTORS=0, VECTORKERNELSTRIDE=8, VECTORSCALEFACTOR=1.0, VECTORSHAPE=2)


def _write_roi(store, overlay, anatomy, plan, layer, image_attrs):
    identifier = _uuid()
    mask_pk = store.next_pk.get('ZDATASET', 1) + 1
    roi = store.insert('PaintSegmentation', TYPE=3, LAYER=layer, DEFAULTPROPERTY=store.next_pk.get('ZACTORPROPERTY', 1),
                       DATASET=anatomy, **{'22_DATASET': store.entity('Anatomical')}, MASKOVERLAY=mask_pk,
                       NAME=overlay.name, UUID=identifier, PAINTCOLOUR=_colour_archive(ROI_COLOUR),
                       THRESHOLDMIN=plan.window[0], THRESHOLDMAX=plan.window[1], BOX=_box(plan.shape),
                       STRUCTUREDGRID=_roi_grid(overlay.mask, plan.world))
    _dataset_property(store, roi, 'PaintSegmentation', (0., 255.), _single_colour_lut(ROI_COLOUR, identifier),
                      visible=0, above=1)
    # Type 4 obtains transient image data through its inverse segmentation link.
    mask = store.insert('Overlay', TYPE=4, LAYER=layer, DEFAULTPROPERTY=store.next_pk.get('ZACTORPROPERTY', 1),
                        ANATOMICAL1=anatomy, SEGMENTATION=roi, **{'24_SEGMENTATION': store.entity('PaintSegmentation')},
                        REGISTRATIONTYPE=0, REGISTRATIONTRANSFORM=_transform(np.eye(4)),
                        CACHEDSCALARTYPE=1, **image_attrs)
    _dataset_property(store, mask, 'Overlay', plan.window, _single_colour_lut(MASK_COLOUR, identifier),
                      opacity=.5, above=1)
    return roi, mask, identifier


def _write_surface(store, mesh, plan):
    identifier = _uuid()
    skin = mesh.kind == 'skin'
    # Native type 2 is a persistent imported tissue. In v20 it requires BOX1
    # and threshold bounds, and has no shouldBlend or closeAtBoxEdges column.
    pk = store.insert('Isosurface', NAME=mesh.name, UUID=identifier, CREATIONDATE=store.date,
                      TYPE=2, ALGORITHMVERSION=0, KEEPONLYLARGEST=0, SMOOTHNESS1=.5,
                      BOX1=_surface_box(plan.shape), THRESHOLDMIN1=0.0, THRESHOLDMAX1=0.0,
                      DEFAULTPROPERTY1=store.next_pk.get('ZACTORPROPERTY', 1),
                      MESH=_mesh_archive(mesh, plan))
    store.date += 1e-3
    store.actor('SurfaceProperty', DEFAULTSURFACE=pk, **{'46_DEFAULTSURFACE': store.entity('Isosurface')},
                COLOUR=_colour_archive(SKIN_COLOUR if skin else CORTEX_COLOUR))
    return pk, identifier, mesh.name


def _write_store(db, template, plan, bookmarks, meshes=()):
    store = _Store(db, template)
    encoded_world = _transform(plan.world)
    image_attrs = {f'CACHEDSIZE{axis}': n for axis, n in zip('XYZ', plan.shape)}
    image_attrs.update(CACHEDSIZET=1, CACHEDSPACINGT=1., CACHEDSPACINGX=1., CACHEDSPACINGY=1.,
                       CACHEDSPACINGZ=1., CACHEDWORLDTRANSFORM=encoded_world)
    anatomy = store.insert('Anatomical', TYPE=0, LAYER=1, PROJECT=1, DEFAULTPROPERTY=1, NAME=plan.subject,
                           ACTUALORIENTATION=0, SCANNERORIENTATION=0, CACHEDSCALARTYPE=plan.scalar_type,
                           **image_attrs)
    store.insert('Project', HEADTYPE=0, ANATOMICAL=anatomy)
    # Blended surfaces collapse the anatomical LUT at its midpoint. Both
    # transparent tails expose the surface base colour while MPR uses the full window.
    _dataset_property(store, anatomy, 'Anatomical', plan.window, _builtin_lut('grey'), below=1, above=1)
    store.file_reference('Anatomical', anatomy, plan.anatomy, bookmarks)
    anatomical_world = store.world_transform('Anatomical', anatomy, encoded_world,
                                             scanner_sform=plan.anatomy in plan.scanner_sforms)

    datasets, paints = [anatomy], []
    primary = next((o for o in plan.overlays if o.kind in ('z', 'r')), None)
    for layer, overlay in enumerate(plan.overlays, 1):
        if overlay.kind == 'roi':
            paint = _write_roi(store, overlay, anatomy, plan, layer, image_attrs)
            paints.append(paint)
            datasets.append(paint[0])
            continue
        dataset = store.insert('Overlay', TYPE=1, LAYER=layer, DEFAULTPROPERTY=store.next_pk.get('ZACTORPROPERTY', 1),
                               ANATOMICAL1=anatomy, NAME=overlay.name, REGISTRATIONTYPE=1,
                               ANATOMICALWORLDTRANSFORM=anatomical_world,
                               REGISTRATIONWORLDTRANSFORM=store.next_pk.get('ZWORLDTRANSFORM', 1),
                               REGISTRATIONTRANSFORM=_transform(np.eye(4)), CACHEDSCALARTYPE=overlay.scalar_type,
                               **image_attrs)
        store.world_transform('Overlay', dataset, encoded_world, scanner_sform=overlay.path in plan.scanner_sforms)
        store.file_reference('Overlay', dataset, overlay.path, bookmarks)
        lut = _builtin_lut('atlas' if overlay.kind == 'atlas' else 'hot')
        _dataset_property(store, dataset, 'Overlay', (overlay.low, overlay.high), lut,
                          visible=int(overlay is primary), opacity=.65)
        datasets.append(dataset)

    reconstructions = [_write_surface(store, mesh, plan) for mesh in meshes]
    to_internal = np.linalg.inv(plan.world)
    targets, landmarks = [], []
    for name, ras in plan.targets.items():
        axes = plan.target_axes.get(name)
        position = (to_internal @ _pose(ras, axes) if axes is not None
                    else _translation(nib.affines.apply_affine(to_internal, ras)))
        targets.append(_write_target(store, 'Trajectory', name, position, trajectory=axes is not None))
    for grid in plan.grids:
        position = to_internal @ _pose(grid.ras, grid.axes)
        parent = _write_target(store, 'RectangularGrid', grid.name, position,
                               trajectory=grid.annotation_type == 'trajectory',
                               SIZEX=grid.size, SIZEY=grid.size, SPACINGX=grid.spacing, SPACINGY=grid.spacing,
                               CURVATURE=0., NODETWIST=0., NAMINGSCHEME=0)
        targets.append(parent)
        inverse_parent = np.linalg.inv(position)
        for x, y, offset in grid.offsets(native=True):
            # BSGridNode.realPosition = parent @ adjustment @ flat @ Rz(nodeTwist).
            adjustment = np.eye(4)
            if grid.nodes is not None:
                desired = to_internal @ grid.node_pose(x, y, offset)
                adjustment = inverse_parent @ desired @ _translation(-offset)
            store.insert('RectangularGridNode', TYPE=4, ISLEAF=1, ENABLED=1, INDEXX=x, INDEXY=y,
                         NAME=f'{grid.name} ({x + 1},{y + 1})', CREATIONDATE=store.date, PARENT=parent,
                         **{'57_PARENT': store.entity('RectangularGrid')},
                         POSITION=_transform(_translation(offset)), TRANSFORM=_transform(adjustment))
            store.date += 1e-3
    for index, (name, ras) in enumerate(plan.landmarks.items()):
        prop = store.next_pk.get('ZACTORPROPERTY', 1)
        # Distinct monotonic timestamps give Brainsight's Registration list deterministic order.
        landmark = store.insert('LandmarkActor', TYPE=0, SHAPE=0, DEFAULTPROPERTY=prop,
                                CREATIONDATE=store.date + index,
                                SIZE2D=5., SIZE3D=5., NAME=name, COLOUR=_colour_archive((1., 1., 0.)),
                                LOCATION=_point(nib.affines.apply_affine(to_internal, ras)))
        store.actor('LandmarkProperty', DEFAULTLANDMARKACTOR=landmark)
        landmarks.append(landmark)
    _write_scenes(store, anatomy, datasets, paints, reconstructions, landmarks, targets)


def _write_target(store, entity, name, matrix, *, trajectory=False, **grid_fields):
    prop = store.next_pk.get('ZACTORPROPERTY', 1)
    is_point = entity == 'Trajectory'
    if is_point:
        grid_fields.update(CHAMBERHEIGHT=30., CHAMBERLENGTH=20., CHAMBEROFFSET=0.,
                           CHAMBEROUTERDIAMETER=24., CHAMBERWIDTH=20.)
    pk = store.insert(entity, NAME=name, TYPE=1 if is_point else 2, ISLEAF=int(is_point),
                      ANNOTATIONTYPE=int(trajectory),
                      POSITION=_transform(matrix), DEFAULTPROPERTY=prop, CREATIONDATE=store.date,
                      MARKERSHAPE=0, TRAJECTORYSHAPE=2 if trajectory else 0, CHAMBERSHAPE=0, SIZE2D=3., SIZE3D=3.,
                      COLOUR=_colour_archive((.1, 1., .4)), **grid_fields)
    store.date += 1e-3
    store.actor('TargetProperty', DEFAULTTARGETACTOR=pk, **{'62_DEFAULTTARGETACTOR': store.entity(entity)})
    return pk


# Only these join tables have any rows in a generated project. All other
# partitions (including Session, Sample, AtlasSpace and their subtypes) are empty.
SCENE_JOINS = ('Z_22SCENESWEAK', 'Z_22SCENESSTRONG', 'Z_44SCENESSTRONG', 'Z_33SCENESWEAK', 'Z_62SCENESWEAK')


def _check(condition, message):
    _require(condition, 'Invalid Brainsight draft: ' + message)


def _near(actual, expected, message):
    _check(np.allclose(actual, expected, rtol=0, atol=ATOL), message)


def _valid_uuid(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)).upper() == value
    except ValueError:
        return False


def _index(rows, key, label):
    indexed = {}
    for row in rows:
        value = row[key]
        _check(value is not None and value not in indexed, f'duplicate or missing {label}')
        indexed[value] = row
    return indexed


def _fields(row, reason, **expected):
    """Check every persistent column, including unused subtype columns and inverse owners."""
    for key, value in expected.items():
        _check('Z' + key in row and row['Z' + key] == value, f'{reason} (Z{key})')
    for key, value in row.items():
        if value is not None and key not in ('Z_PK', 'Z_ENT', 'Z_OPT', 'ZUUID', 'ZCREATIONDATE'):
            _check(key[1:] in expected, f'{reason} (unexpected {key})')


def _expected_counts(plan):
    paints = sum(o.kind == 'roi' for o in plan.overlays)
    linked = 1 + len(plan.overlays) - paints
    surfaces = len(plan.reconstructions)
    return dict(Project=1, Anatomical=1, Overlay=linked - 1 + paints, PaintSegmentation=paints,
                FileReference=linked, WorldTransform=linked, DataSetProperty=linked + 2 * paints,
                Isosurface=surfaces, SurfaceProperty=surfaces, Scene=21 + 3 * surfaces + 4 * paints,
                Trajectory=len(plan.targets), RectangularGrid=len(plan.grids),
                RectangularGridNode=sum(g.size ** 2 for g in plan.grids),
                TargetProperty=len(plan.targets) + len(plan.grids),
                LandmarkActor=len(plan.landmarks), LandmarkProperty=len(plan.landmarks))


def _partitions(db, plan, store_uuid):
    """Scan whole inheritance tables, never a base-entity-only WHERE Z_ENT query."""
    keys = list(db.execute('SELECT Z_ENT,Z_NAME,Z_SUPER,Z_MAX FROM Z_PRIMARYKEY'))
    ent = {name: number for number, name, _, _ in keys}
    names = {number: name for number, name, _, _ in keys}
    counts = _expected_counts(plan)
    records = {entity: [] for entity in counts}
    partitions = {'Z' + TABLES.get(name, name.upper()) for name in counts}
    used = {*partitions, *SCENE_JOINS, 'Z_METADATA', 'Z_PRIMARYKEY', 'Z_MODELCACHE'}
    for table, in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        if table not in used:
            _check(db.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone() is None,
                   f'unexpected objects in {table}')
    _check(_valid_uuid(store_uuid), 'invalid store UUID')
    uuids = {store_uuid}
    maxima = Counter()
    for table in partitions:
        # Keep at most one large archive resident when decoding surfaces and masks.
        columns = [r[1] for r in db.execute(f'PRAGMA table_info({table})')]
        projection = ','.join(f'length({k}) AS {k}' if k in ('ZMESH', 'ZSTRUCTUREDGRID') else k for k in columns)
        for obj in db.execute(f'SELECT {projection} FROM {table}'):
            row = dict(obj)
            name = names.get(row['Z_ENT'])
            _check(name in counts and 'Z' + TABLES.get(name, name.upper()) == table,
                   f'unexpected {name} subtype in {table}')
            pk = row['Z_PK']
            _check(type(pk) is int and pk > 0 and row['Z_OPT'] == 1, f'invalid {name} primary key or version')
            maxima[table] = max(maxima[table], pk)
            if 'ZUUID' in row and name != 'Scene':
                value = row['ZUUID']
                _check(_valid_uuid(value) and value not in uuids, f'duplicate or invalid {name} UUID')
                uuids.add(value)
            if 'ZCREATIONDATE' in row:
                date = row['ZCREATIONDATE']
                _check(type(date) in (float, int) and np.isfinite(date), f'invalid {name} creation date')
            records[name].append(row)
    for _, name, parent, maximum in keys:
        _check(maximum == (0 if parent else maxima['Z' + name.upper()]), f'incorrect {name} primary key counter')
    for name, count in counts.items():
        _check(len(records[name]) == count, f'incorrect {name} count')
    return records, ent


def _check_roi_grid(blob, overlay, plan):
    objects = _objects(blob, 'RRStructuredGrid', 8)
    header = objects[1]
    reason = f'bad ROI volume for {overlay.name}'
    _check(header == _grid_record(plan.shape)
           and header['com.rogue-research.byteOrderIsLittleEndian'] is True
           and header['hasFixedValueRange'] is True, reason)
    _check(objects[2] == _transform_record(4, 3)
           and objects[2]['com.rogue-research.byteOrderIsLittleEndian'] is True
           and objects[2]['needsEstimation'] is True
           and objects[3] == _matrix_bytes(plan.world) and objects[4] == _class('RRTransform'),
           f'bad ROI affine for {overlay.name}')
    _check(objects[6] == _class('NSMutableData', 'NSData') and objects[5]['$class'] == plistlib.UID(6), reason)
    data = objects[5]['NS.data']
    _check(isinstance(data, bytes) and len(data) == np.prod(plan.shape), reason)
    mask = np.frombuffer(data, dtype=np.uint8).reshape(plan.shape, order='F')[::-1, ::-1, :]
    _check(np.array_equal(mask, overlay.mask), f'wrong ROI voxels for {overlay.name}')


def _check_images(db, plan, rows, ent, bookmarks):
    anatomy, root = rows['Anatomical'][0], rows['Project'][0]
    anatomical_pk = anatomy['Z_PK']
    _fields(root, 'wrong project anatomy', HEADTYPE=0, ANATOMICAL=anatomical_pk)
    props = _index(rows['DataSetProperty'], 'Z_PK', 'dataset property')
    refs = _index(rows['FileReference'], 'ZDATASET', 'file reference')
    worlds = _index(rows['WorldTransform'], 'ZDATASET', 'world transform')
    stored = {}
    encoded_world = _transform(plan.world)
    image_attrs = {f'CACHEDSIZE{axis}': n for axis, n in zip('XYZ', plan.shape)}
    image_attrs.update(CACHEDSIZET=1, CACHEDSPACINGX=1., CACHEDSPACINGY=1., CACHEDSPACINGZ=1.,
                       CACHEDSPACINGT=1., CACHEDWORLDTRANSFORM=encoded_world)

    def display(row, bounds, lut, *, visible=1, opacity=1., below=1, above=0):
        prop = props.pop(row['ZDEFAULTPROPERTY'], None)
        reason = f'bad display properties for dataset {row["Z_PK"]}'
        _check(prop is not None, reason)
        if isinstance(lut, tuple):
            identifier = _objects(prop['ZLOOKUPTABLE'], 'RRLookupTable', 12)[10]
            _check(_valid_uuid(identifier), f'{reason} LUT UUID')
            lut = _single_colour_lut(*lut, identifier)
        _fields(prop, reason, VISIBILITY=visible, OPACITY=opacity, USEMODIFIEDSTRUCTUREDGRID=0,
                THRESHOLDMIN=bounds[0], THRESHOLDMAX=bounds[1], LOOKUPTABLE=lut,
                TRANSPARENTBELOWMIN=below, TRANSPARENTABOVEMAX=above,
                SHOWVECTORS=0, VECTORKERNELSTRIDE=8, VECTORSCALEFACTOR=1.0, VECTORSHAPE=2,
                DEFAULTDATASET=row['Z_PK'], **{'22_DEFAULTDATASET': row['Z_ENT']})

    def linked(row, path):
        pk, entity = row['Z_PK'], row['Z_ENT']
        file = refs.pop(pk, None)
        world = worlds.pop(pk, None)
        _check(file is not None and world is not None, f'missing file or world transform for {path.name}')
        bookmark = file['ZBOOKMARK']
        _check(isinstance(bookmark, bytes) and bookmark.startswith(b'book')
               and (bookmarks is None or bookmarks.get(path) == bookmark), f'bad bookmark for {path.name}')
        _fields(file, f'bad file reference for {path.name}', DATASET=pk, LASTKNOWNDISPLAYNAME=path.name,
                BOOKMARK=bookmark, **{'26_DATASET': entity})
        stored[path] = bookmark
        scanner = int(path in plan.scanner_sforms)
        _fields(world, f'bad world transform for {path.name}', DATASET=pk, TYPE=scanner,
                REGISTRATIONOVERLAY=pk if entity == ent['Overlay'] else None, TRANSFORM=encoded_world,
                **{'22_DATASET': entity})
        return world['Z_PK']

    _fields(anatomy, 'wrong project anatomy', NAME=plan.subject, LAYER=1, TYPE=0, PROJECT=root['Z_PK'],
            DEFAULTPROPERTY=anatomy['ZDEFAULTPROPERTY'], ACTUALORIENTATION=0, SCANNERORIENTATION=0,
            CACHEDSCALARTYPE=plan.scalar_type, **image_attrs)
    display(anatomy, plan.window, _builtin_lut('grey'), below=1, above=1)
    anatomical_world = linked(anatomy, plan.anatomy)
    users = _index((r for r in rows['Overlay'] if r['ZTYPE'] == 1), 'ZNAME', 'user overlay name')
    masks = _index((r for r in rows['Overlay'] if r['ZTYPE'] == 4), 'ZSEGMENTATION', 'companion mask')
    paints = _index(rows['PaintSegmentation'], 'ZNAME', 'paint segmentation name')
    _check(len(users) + len(masks) == len(rows['Overlay']) and len(masks) == len(paints),
           'wrong number of user overlays or companion masks')
    primary = next((o for o in plan.overlays if o.kind in ('z', 'r')), None)
    for layer, overlay in enumerate(plan.overlays, 1):
        name = overlay.name
        if overlay.kind != 'roi':
            row = users.pop(name, None)
            _check(row is not None, f'missing overlay {name}')
            wt = linked(row, overlay.path)
            _fields(row, f'bad overlay registration for {name}', NAME=name, LAYER=layer, TYPE=1,
                    DEFAULTPROPERTY=row['ZDEFAULTPROPERTY'], ANATOMICAL1=anatomical_pk,
                    REGISTRATIONTYPE=1, REGISTRATIONTRANSFORM=_transform(np.eye(4)),
                    ANATOMICALWORLDTRANSFORM=anatomical_world, REGISTRATIONWORLDTRANSFORM=wt,
                    CACHEDSCALARTYPE=overlay.scalar_type, **image_attrs)
            display(row, (overlay.low, overlay.high), _builtin_lut('atlas' if overlay.kind == 'atlas' else 'hot'),
                    visible=int(overlay is primary), opacity=.65)
            continue
        row = paints.pop(name, None)
        _check(row is not None, f'missing paint segmentation {name}')
        mask = masks.pop(row['Z_PK'], None)
        _check(mask is not None and row['ZSTRUCTUREDGRID'], f'missing companion mask or grid for {name}')
        _fields(row, f'bad paint segmentation for {name}', NAME=name, LAYER=layer, TYPE=3,
                DEFAULTPROPERTY=row['ZDEFAULTPROPERTY'], MASKOVERLAY=mask['Z_PK'], DATASET=anatomical_pk,
                **{'22_DATASET': ent['Anatomical']}, BOX=_box(plan.shape), PAINTCOLOUR=_colour_archive(ROI_COLOUR),
                THRESHOLDMIN=plan.window[0], THRESHOLDMAX=plan.window[1], STRUCTUREDGRID=row['ZSTRUCTUREDGRID'])
        display(row, (0., 255.), (ROI_COLOUR, row['ZUUID']), visible=0, above=1)
        grid = db.execute('SELECT ZSTRUCTUREDGRID FROM ZDATASET WHERE Z_PK=?', (row['Z_PK'],)).fetchone()[0]
        _check_roi_grid(grid, overlay, plan)
        del grid
        _fields(mask, f'bad companion mask for {name}', TYPE=4, LAYER=layer, DEFAULTPROPERTY=mask['ZDEFAULTPROPERTY'],
                ANATOMICAL1=anatomical_pk, SEGMENTATION=row['Z_PK'], **{'24_SEGMENTATION': ent['PaintSegmentation']},
                REGISTRATIONTYPE=0, REGISTRATIONTRANSFORM=_transform(np.eye(4)), CACHEDSCALARTYPE=1, **image_attrs)
        display(mask, plan.window, (MASK_COLOUR, row['ZUUID']), opacity=.5, above=1)
    _check(not any((refs, worlds, props, users, masks, paints)), 'unmatched image, mask, property or registration')
    return stored


def _check_surfaces(db, plan, rows, ent):
    surfaces = _index(rows['Isosurface'], 'ZNAME', 'Isosurface name')
    props = _index(rows['SurfaceProperty'], 'Z_PK', 'SurfaceProperty')
    for meta in plan.reconstructions:
        name = meta['name']
        row = surfaces.pop(name, None)
        _check(row is not None and row['ZMESH'], f'missing embedded Isosurface mesh for {name}')
        _fields(row, f'bad Isosurface reconstruction for {name}', NAME=name, TYPE=2, ALGORITHMVERSION=0,
                KEEPONLYLARGEST=0, SMOOTHNESS1=.5, BOX1=_surface_box(plan.shape),
                THRESHOLDMIN1=0.0, THRESHOLDMAX1=0.0,
                DEFAULTPROPERTY1=row['ZDEFAULTPROPERTY1'], MESH=row['ZMESH'])
        prop = props.pop(row['ZDEFAULTPROPERTY1'], None)
        _check(prop is not None, f'missing SurfaceProperty for {name}')
        colour = SKIN_COLOUR if meta['kind'] == 'skin' else CORTEX_COLOUR
        _fields(prop, f'bad SurfaceProperty for {name}', VISIBILITY=1, OPACITY=1., DEFAULTSURFACE=row['Z_PK'],
                **{'46_DEFAULTSURFACE': ent['Isosurface']}, COLOUR=_colour_archive(colour))
        blob = db.execute('SELECT ZMESH FROM ZRECONSTRUCTION WHERE Z_PK=?', (row['Z_PK'],)).fetchone()[0]
        _check_embedded_mesh(blob, meta, plan)
        del blob
    _check(not surfaces and not props, 'unexpected reconstruction or SurfaceProperty')


def _check_targets(plan, rows, ent):
    properties = _index(rows['TargetProperty'], 'Z_PK', 'TargetProperty')

    def position(row, name, trajectory, **fields):
        reason = f'bad {"trajectory" if trajectory else "marker"} properties for {name}'
        prop = properties.pop(row['ZDEFAULTPROPERTY'], None)
        _check(prop is not None, reason)
        _fields(prop, reason, VISIBILITY=1, OPACITY=1., DEFAULTTARGETACTOR=row['Z_PK'],
                **{'62_DEFAULTTARGETACTOR': row['Z_ENT']})
        _fields(row, reason, NAME=name, POSITION=row['ZPOSITION'], DEFAULTPROPERTY=prop['Z_PK'],
                ANNOTATIONTYPE=int(trajectory), TRAJECTORYSHAPE=2 if trajectory else 0,
                MARKERSHAPE=0, CHAMBERSHAPE=0, SIZE2D=3., SIZE3D=3., COLOUR=_colour_archive((.1, 1., .4)),
                **fields)
        return _read_transform(row['ZPOSITION'])

    points = _index(rows['Trajectory'], 'ZNAME', 'target name')
    _check(points.keys() == plan.targets.keys(), 'incorrect Trajectory names')
    for name, row in points.items():
        axes = plan.target_axes.get(name)
        matrix = position(row, name, axes is not None, TYPE=1, ISLEAF=1, CHAMBERHEIGHT=30., CHAMBERLENGTH=20.,
                          CHAMBEROFFSET=0., CHAMBEROUTERDIAMETER=24., CHAMBERWIDTH=20.)
        if axes is None:
            _near(matrix[:3, :3], np.eye(3), f'orientation on point marker {name}')
        else:
            _near((plan.world @ matrix)[:3, :3], axes.T, f'trajectory axes mismatch for {name}')
        _near((plan.world @ matrix)[:3, 3], plan.targets[name], f'target RAS mismatch for {name}')

    grids = _index(rows['RectangularGrid'], 'ZNAME', 'grid name')
    _check(grids.keys() == {g.name for g in plan.grids}, 'incorrect RectangularGrid names')
    nodes = {}
    for node in rows['RectangularGridNode']:
        key = node['ZPARENT'], node['ZINDEXX'], node['ZINDEXY']
        _check(key not in nodes, 'duplicate grid node index')
        nodes[key] = node
    for grid in plan.grids:
        row = grids[grid.name]
        matrix = position(row, grid.name, grid.annotation_type == 'trajectory', TYPE=2, ISLEAF=0,
                          SIZEX=grid.size, SIZEY=grid.size, SPACINGX=grid.spacing, SPACINGY=grid.spacing,
                          CURVATURE=0., NODETWIST=0., NAMINGSCHEME=0)
        centre = plan.world @ matrix
        _near(centre[:3, 3], grid.ras, f'wrong grid centre for {grid.name}')
        _near(centre[:3, :3], grid.axes.T, f'wrong grid axes for {grid.name}')
        for x, y, offset in grid.offsets():
            node = nodes.pop((row['Z_PK'], x, y), None)
            _check(node is not None, f'missing grid node for {grid.name}')
            _fields(node, f'bad grid node for {grid.name}', NAME=f'{grid.name} ({x + 1},{y + 1})',
                    PARENT=row['Z_PK'], **{'57_PARENT': ent['RectangularGrid']}, TYPE=4, ISLEAF=1, ENABLED=1,
                    INDEXX=x, INDEXY=y, POSITION=node['ZPOSITION'], TRANSFORM=node['ZTRANSFORM'])
            adjustment = _read_transform(node['ZTRANSFORM'])
            if grid.nodes is None:
                _near(adjustment, np.eye(4), f'non-planar grid adjustment for {grid.name}')
            flat = _read_transform(node['ZPOSITION'])
            _near(flat, _translation(offset), f'wrong flat node offset for {grid.name}')
            _near(centre @ adjustment @ flat, grid.node_pose(x, y, offset),
                  f'grid node pose mismatch for {grid.name} ({x},{y})')
    _check(not nodes and not properties, 'unmatched grid node or TargetProperty')

    landmarks = _index(rows['LandmarkActor'], 'ZNAME', 'landmark name')
    props = _index(rows['LandmarkProperty'], 'Z_PK', 'LandmarkProperty')
    _check(landmarks.keys() == plan.landmarks.keys(), 'incorrect LandmarkActor names')
    for name, row in landmarks.items():
        reason = f'bad landmark properties for {name}'
        prop = props.pop(row['ZDEFAULTPROPERTY'], None)
        _check(prop is not None, reason)
        _fields(prop, reason, VISIBILITY=1, OPACITY=1., DEFAULTLANDMARKACTOR=row['Z_PK'])
        _fields(row, reason, NAME=name, TYPE=0, SHAPE=0, DEFAULTPROPERTY=prop['Z_PK'], SIZE2D=5., SIZE3D=5.,
                COLOUR=_colour_archive((1., 1., 0.)), LOCATION=row['ZLOCATION'])
        location = _objects(row['ZLOCATION'], 'RRPoint', 3)[1]
        xyz = [location[f'{axis}Value'] for axis in 'xyz']
        _check(row['ZLOCATION'] == _point(xyz), f'bad RRPoint for {name}')
        _near(nib.affines.apply_affine(plan.world, xyz), plan.landmarks[name], f'landmark RAS mismatch for {name}')
    _check(not props, 'unmatched LandmarkProperty')


def _check_scenes(db, rows):
    scenes = _index(rows['Scene'], 'ZUUID', 'scene UUID')
    expected = {table: set() for table in SCENE_JOINS}
    anatomy = rows['Anatomical'][0]['Z_PK']
    datasets = {anatomy, *(r['Z_PK'] for r in rows['Overlay'] if r['ZTYPE'] == 1),
                *(r['Z_PK'] for r in rows['PaintSegmentation'])}
    targets = {r['Z_PK'] for r in rows['Trajectory'] + rows['RectangularGrid']}
    landmarks = {r['Z_PK'] for r in rows['LandmarkActor']}

    def verify(identifier, name, attrs):
        row = scenes.pop(identifier, None)
        _check(row is not None, f'missing scene {identifier}')
        _fields(row, f'bad scene flags for {identifier}', NAME=name, **attrs)
        return row['Z_PK']

    for variant in VARIANTS:
        ordinary = [verify('scene.' + view + variant, None, _scene_fields(attrs, variant))
                    for view, attrs in STOCK_VIEWS.items()]
        for recon in rows['Isosurface']:
            identifier = recon['ZUUID'] + ('&' + variant if variant else '')
            pk = verify(identifier, recon['ZNAME'], _scene_fields(RECONSTRUCTION_VIEW, variant))
            ordinary.append(pk)
            expected['Z_44SCENESSTRONG'].add((recon['Z_PK'], pk))
        for pk in ordinary:
            expected['Z_22SCENESWEAK'].update((d, pk) for d in datasets)
            if variant == 'AllTargets':
                expected['Z_62SCENESWEAK'].update((t, pk) for t in targets)
            if variant == 'AllSubjectLandmarks':
                expected['Z_33SCENESWEAK'].update((l, pk) for l in landmarks)
    for paint in rows['PaintSegmentation']:
        for view in ISOLATION_VIEWS:
            key = f'{paint["ZUUID"]}&IsolationOverlay-{view}'
            pk = verify(key, 'scene.' + view, _scene_fields(STOCK_VIEWS[view], isolation=True))
            expected['Z_22SCENESWEAK'].add((anatomy, pk))
            expected['Z_22SCENESSTRONG'].update(((paint['Z_PK'], pk), (paint['ZMASKOVERLAY'], pk)))
    _check(not scenes, 'unexpected scene UUIDs')
    for table, links in expected.items():
        actual = [tuple(row) for row in db.execute(f'SELECT * FROM {table}')]
        _check(len(actual) == len(links) and set(actual) == links, f'bad scene joins in {table}')


def _check_store(project, plan, bookmarks=None):
    """Read through the complete store, including unexpected entities and extra relationships."""
    with closing(_open_readonly(project)) as db:
        _check([row[0] for row in db.execute('PRAGMA integrity_check')] == ['ok'], 'SQLite integrity check failed')
        metadata, info = _verify_model(db)
        _check(info.get('NSStoreUUID') in (None, metadata['Z_UUID']), 'store UUID mismatch')
        _check(_filtered_metadata(info) == info, 'stale template metadata')
        rows, ent = _partitions(db, plan, metadata['Z_UUID'])
        stored = _check_images(db, plan, rows, ent, bookmarks)
        _check_surfaces(db, plan, rows, ent)
        _check_targets(plan, rows, ent)
        _check_scenes(db, rows)
    if bookmarks is None and sys.platform == 'darwin':
        _bookmarks(list(stored), stored)
    return dict(overlays=len(stored) - 1, rois=len(rows['PaintSegmentation']), targets=len(plan.targets),
                grids=len(plan.grids), grid_nodes=len(rows['RectangularGridNode']), landmarks=len(plan.landmarks),
                reconstructions=len(rows['Isosurface']))


def validate(folder: Path, project: str = DRAFT) -> dict:
    """Round-trip a draft store, images and RAS coordinates against plan.json."""
    folder = Path(folder).resolve(strict=True)
    _require(Path(project).name == project and not (folder / project).is_symlink(),
             f'Invalid project filename: {project}')
    try:
        return _check_store(folder / project, _load_plan(folder))
    except (plistlib.InvalidFileException, KeyError, TypeError, IndexError, AttributeError,
            OverflowError, sqlite3.DatabaseError, struct.error) as exc:
        raise ValueError(f'Invalid Brainsight draft or archive: {exc}') from exc


def _publish_exclusive(src: Path, dst: Path) -> None:
    """Publish src to dst without overwriting dst, falling back when hard links are unsupported."""
    with open(src, 'rb') as inp:
        os.fsync(inp.fileno())
    try:
        os.link(src, dst)
        return
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV, errno.EMLINK):
            raise
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(dst, flags, 0o600)
    try:
        with os.fdopen(fd, 'wb') as out, open(src, 'rb') as inp:
            shutil.copyfileobj(inp, out)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


def build(folder: Path, *, meshes=()) -> Path:
    """Validate plan.json and atomically create a new DRAFT.bsproj in folder."""
    folder = Path(folder).resolve(strict=True)
    output = folder / DRAFT
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    plan = _load_plan(folder)
    meshes = tuple(meshes)
    _require(len(meshes) == len(plan.reconstructions) and all(isinstance(m, Mesh) for m in meshes),
             'Expected a matching mesh payload for every declared reconstruction')
    by_name = {m.name: m for m in meshes}
    _require(len(by_name) == len(meshes) and by_name.keys() == {r['name'] for r in plan.reconstructions},
             'Duplicate, missing or unexpected reconstruction mesh payload')
    meshes = [by_name[meta['name']] for meta in plan.reconstructions]
    for mesh, meta in zip(meshes, plan.reconstructions):
        actual = mesh.metadata(plan.world)
        _require(actual['geometry_sha256'] == meta['geometry_sha256'], f'{mesh.name}: geometry_sha256 mismatch')
        _require(actual == meta, f'{mesh.name}: reconstruction metadata mismatch')
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f'Brainsight 2.5 v20 project template is missing: {TEMPLATE}')
    files = dict.fromkeys([plan.anatomy, *(o.path for o in plan.overlays if o.kind != 'roi')])
    bookmarks = _bookmarks(list(files))
    # Build and verify the store in a hidden staging directory before publishing.
    with tempfile.TemporaryDirectory(prefix='.brainsight-', dir=folder) as temporary:
        staging = Path(temporary) / DRAFT
        with closing(_open_readonly(TEMPLATE)) as template, closing(sqlite3.connect(staging)) as db, db:
            _verify_model(template)
            _write_store(db, template, plan, bookmarks, meshes)
        staging.chmod(0o600)
        _check_store(staging, plan, bookmarks)
        _publish_exclusive(staging, output)  # Publish once, and never overwrite an existing draft.
    return output
