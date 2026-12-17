"""Write a native, offline Brainsight 2.3.12 research draft from plan.json.

The writer uses the v17 Core Data schema and stock display scenes from the
vendor's local MNI project template. Each output has a fresh store ID, native
T1 anatomy, image bookmarks, marker or trajectory targets and grids, and image landmarks.
The coordinate conversion is only defined for a 1 mm axis-aligned RAS+ grid.
"""

import base64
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


TEMPLATE = Path('/Library/Application Support/Rogue Research/Brainsight/'
                'ProjectTemplates/MNIICBM152-v17.bsproj')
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
        let data = try image.bookmark ?? url.bookmarkData()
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
    'AccessoryProperty': 'ACTORPROPERTY', 'DataSetProperty': 'ACTORPROPERTY',
    'LandmarkProperty': 'ACTORPROPERTY', 'TargetProperty': 'ACTORPROPERTY',
    'Anatomical': 'DATASET', 'Overlay': 'DATASET', 'PaintSegmentation': 'DATASET',
    'LandmarkActor': 'LANDMARK', 'Trajectory': 'TARGETNODE',
    'RectangularGrid': 'TARGETNODE', 'RectangularGridNode': 'TARGETNODE',
}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _uuid():
    return str(uuid.uuid4()).upper()


def _open_readonly(path):
    conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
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
    return {'$class': plistlib.UID(class_index), 'com.rogue-research.version': 2,
            'com.rogue-research.byteOrderIsLittleEndian': True,
            'transformData': plistlib.UID(data_index), 'needsEstimation': True,
            'angleX': 0.0, 'angleY': 0.0, 'angleZ': 0.0}


# Pack a 4x4 float64 matrix into an archived RRTransform.
def _transform(matrix):
    return _archive(_transform_record(3, 2), struct.pack('<16d', *matrix.flat),
                    _class('RRTransform'))


def _read_transform(value):
    objects = plistlib.loads(value)['$objects']
    obj = objects[1]
    _require(objects[obj['$class'].data]['$classname'] == 'RRTransform',
             'Expected a native Brainsight transform')
    return np.array(struct.unpack('<16d', objects[obj['transformData'].data])).reshape(4, 4)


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
    return _archive({'$class': plistlib.UID(2), 'com.rogue-research.version': 1,
                     **{f'{axis}Value': float(v) for axis, v in zip('xyz', xyz)}},
                    _class('RRPoint'))


def _colour(red, green, blue, class_index):
    return {'NSRGB': f'{red:g} {green:g} {blue:g}\0'.encode(), 'NSColorSpace': 1,
            '$class': plistlib.UID(class_index)}


def _builtin_lut(name):
    return _archive({'$class': plistlib.UID(3), 'com.rogue-research.version': 2,
                     'com.rogue-research.uuid': plistlib.UID(2)},
                    f'com.rogue-research.{name}Lut', _class('RRLookupTable'))


def _single_colour_lut(rgb, name):
    # Matches the v17 single-colour LUT used by the template's overlays/paint.
    return _archive(
        {'$class': plistlib.UID(11), 'com.rogue-research.version': 2,
         'com.rogue-research.interpolationType': 0, 'com.rogue-research.numberOfPointsInLUT': 256,
         'com.rogue-research.colours': plistlib.UID(2), 'com.rogue-research.locations': plistlib.UID(6),
         'com.rogue-research.name': plistlib.UID(9), 'com.rogue-research.uuid': plistlib.UID(10),
         'com.rogue-research.firstAndLastColoursTransparent': True, 'com.rogue-research.isIndexed': False},
        {'NS.objects': [plistlib.UID(3)] * 2, '$class': plistlib.UID(5)},
        _colour(*rgb, 4), _class('NSColor'), _class('NSArray'),
        {'NS.objects': [plistlib.UID(7), plistlib.UID(8)], '$class': plistlib.UID(5)},
        0.0, 1.0, name, _uuid(), _class('RRLookupTable'))


def _roi_grid(mask, world):
    # Brainsight's internal near corner is Right/Anterior/Inferior. Paint data
    # are stored with x varying fastest, in contrast to NumPy's default order.
    data = mask[::-1, ::-1, :].astype(np.uint8).tobytes(order='F')
    return _archive(
        {'$class': plistlib.UID(7), 'com.rogue-research.version': 3,
         'com.rogue-research.byteOrderIsLittleEndian': True,
         **{f'size{axis}': n for axis, n in zip('XYZ', mask.shape)}, 'sizeT': 1,
         'spacingX': 1.0, 'spacingY': 1.0, 'spacingZ': 1.0, 'spacingT': 1.0, 'originT': 0.0,
         'scalarType': 3, 'scalarsPerVoxel': 1, 'worldTransform': plistlib.UID(2),
         'voxelData': plistlib.UID(0), 'mutableVoxelData': plistlib.UID(5),
         'metadata': plistlib.UID(0), 'minVoxelValue': 0.0, 'maxVoxelValue': 1.0,
         'hasFixedValueRange': True},
        _transform_record(4, 3), struct.pack('<16d', *world.flat), _class('RRTransform'),
        {'$class': plistlib.UID(6), 'NS.data': data}, _class('NSMutableData', 'NSData'),
        _class('RRStructuredGrid'))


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
        raise RuntimeError(f'Could not {action} using macOS Foundation') from exc
    _require(len(result) == len(paths) and all(bookmark.startswith(b'book') for bookmark in result),
             'Foundation did not return all image bookmarks')
    return dict(zip(paths, result))


def _text(value, label):
    _require(isinstance(value, str) and value.strip() and value.isprintable(), f'Invalid {label}')
    return value


# Verify bundle containment, optional SHA-256, and strict 1 mm axis-aligned RAS+ NIfTI headers.
def _image(folder, name, hashes):
    _text(name, 'image filename')
    path = folder / name
    _require(not Path(name).is_absolute() and path.suffix == '.nii' and '..' not in Path(name).parts,
             f'Expected a relative uncompressed NIfTI filename: {name}')
    path = path.resolve(strict=True)
    _require(path.is_relative_to(folder) and path.is_file(), f'Image is outside the bundle: {name}')
    if hashes is not None:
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
    return path, image


def _data(image, filename):
    data = np.asanyarray(image.dataobj)
    _require(data.dtype.kind in 'uif' and np.isfinite(data).all(), f'Invalid image values: {filename}')
    return data


@dataclass(frozen=True)
class Overlay:
    path: Path
    name: str
    kind: str
    low: float
    high: float
    mask: np.ndarray | None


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

    def offsets(self):
        half = (self.size - 1) / 2
        for y in range(self.size):
            for x in range(self.size):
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
    if annotation == 'marker':
        _require(method in (None, 'unoriented_marker') and scalp is None and depth is None,
                 f'Unexpected trajectory on marker {name}')
        return
    _require(method in (None, 'scalp_normal', 'brain_normal'), f'Invalid trajectory method for {name}')
    if depth is not None:
        depth = _number(depth, f'depth for {name}')
        _require(depth > 0., f'Invalid depth for {name}')
    if scalp is not None:
        delta = _array(scalp, (3,), f'scalp RAS for {name}') - ras
        _require(method != 'brain_normal' and delta @ axes[2] > 0. and
                 (depth is None or np.isclose(np.linalg.norm(delta), depth, rtol=0., atol=ATOL)),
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


# Load plan.json, validate all images and coordinates, and compute Brainsight's internal world affine.
def _load_plan(folder):
    raw = json.loads((folder / 'plan.json').read_text())
    subject = _text(raw['subject'], 'subject')
    hashes = raw.get('images')
    anatomy, image = _image(folder, raw['anatomy'], hashes)
    data = _data(image, anatomy.name)
    low, high = float(data.min()), float(data.max())
    _require(low < high, 'Anatomy has no intensity range')
    # Left/posterior internal axes, right/anterior corner as zero, z superior.
    flip = np.diag([-1., -1., 1., 1.])
    flip[:2, 3] = np.array(image.shape[:2]) - 1
    world = image.affine @ flip
    overlays, names = [], set()
    for entry in raw['overlays']:
        name = _text(entry['name'], 'overlay name')
        kind = entry['kind']
        _require(kind in ('z', 'r', 'atlas', 'roi') and name not in names, f'Invalid or duplicate overlay: {name}')
        names.add(name)
        path, other = _image(folder, entry['file'], hashes)
        _require(path != anatomy and other.shape == image.shape and
                 np.allclose(other.affine, image.affine, rtol=0, atol=ATOL),
                 f'Overlay does not match the anatomical grid: {path.name}')
        lower, upper = _number(entry['min'], f'{name} min'), _number(entry['max'], f'{name} max')
        _require(lower < upper, f'Invalid display range for {name}')
        values = _data(other, path.name)
        mask = None
        if kind == 'roi':
            _require(np.all((values == 0) | (values == 1)), f'Expected a binary 0/1 ROI: {path.name}')
            mask = values == 1
        elif kind == 'r':
            _require(np.all(np.abs(values) <= 1.00001), f'Correlation outside [-1, 1]: {path.name}')
        elif kind == 'atlas':
            _require(np.all((values >= 0) & (values == np.rint(values))), f'Expected integer atlas labels: {path.name}')
        overlays.append(Overlay(path, name, kind, lower, upper, mask))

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
        _require(type(size) is int and 1 <= size <= 15 and spacing > 0, f'Invalid grid size or spacing: {name}')
        annotation = _annotation(entry)
        nodes, curved = _grid_nodes(entry, centres[name], axes, annotation, spacing)
        grid = Grid(name, centres[name], spacing, size, axes, annotation, curved, nodes)
        grids.append(grid)
        _require(name not in targets, f'Duplicate target or grid name: {name}')

    for name, ras in [*targets.items(), *landmarks.items(), *centres.items(),
                      *((g.name, g.node_pose(x, y, offset)[:3, 3]) for g in grids for x, y, offset in g.offsets())]:
        voxel = nib.affines.apply_affine(np.linalg.inv(image.affine), ras)
        _require(np.all(voxel >= -ATOL) and np.all(voxel <= np.array(image.shape) - 1 + ATOL),
                 f'Coordinate lies outside the anatomical volume: {name}')
    return Plan(subject, anatomy, image.shape, world, (low, high), overlays, targets, grids, landmarks, target_axes)


# Core Data v17 SQLite writer backed by schema tables cloned from the vendor template.
class _Store:
    def __init__(self, db, template):
        self.db = db
        metadata = template.execute('SELECT * FROM Z_METADATA').fetchone()
        info = plistlib.loads(metadata['Z_PLIST'])
        _require(info.get('com.rogue-research.xcdatamodel-version') == 17 and
                 info.get('NSStoreModelVersionIdentifiers') == ['BSProjectDocument17'],
                 'Expected the official Brainsight v17 project template')
        db.execute('PRAGMA auto_vacuum=INCREMENTAL')
        for sql, in template.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
                                     "AND type IN ('table', 'index') ORDER BY type DESC"):
            db.execute(sql)
        for table in ('Z_PRIMARYKEY', 'Z_MODELCACHE'):
            for row in template.execute(f'SELECT * FROM {table}'):
                self.add_row(table, dict(row))
        db.execute('UPDATE Z_PRIMARYKEY SET Z_MAX=0')
        # Drop template window positions and selected views, which refer to MNI objects.
        info = {k: v for k, v in info.items() if not k.startswith('com.') or k.endswith(('version', 'Version'))}
        self.add_row('Z_METADATA', dict(Z_VERSION=metadata['Z_VERSION'], Z_UUID=_uuid(), Z_PLIST=_plist(info)))
        self.entities = {name: (entity, parent) for entity, name, parent in
                         db.execute('SELECT Z_ENT,Z_NAME,Z_SUPER FROM Z_PRIMARYKEY')}
        self.date = time.time() - 978307200  # Core Data's NSDate reference date
        self.next_pk = {}

    def add_row(self, table, values):
        columns = ','.join(values)
        placeholders = ','.join('?' for _ in values)
        self.db.execute(f'INSERT INTO {table} ({columns}) VALUES ({placeholders})', tuple(values.values()))

    # Allocate the next Z_PK in the entity's partition table and bump Z_PRIMARYKEY for its root entity.
    def insert(self, entity, **values):
        table = 'Z' + TABLES.get(entity, entity.upper())
        pk = self.next_pk.get(table, 1)
        self.next_pk[table] = pk + 1
        ent, root = self.entities[entity]
        if root:
            ancestors = {number: parent for number, parent in self.entities.values()}
            while ancestors[root]:
                root = ancestors[root]
        self.db.execute('UPDATE Z_PRIMARYKEY SET Z_MAX=? WHERE Z_ENT=?', (pk, root or ent))
        if any(col[1] == 'ZUUID' for col in self.db.execute(f'PRAGMA table_info({table})')):
            values.setdefault('UUID', _uuid())
        self.add_row(table, {'Z_PK': pk, 'Z_ENT': ent, 'Z_OPT': 1, **{'Z' + k: v for k, v in values.items()}})
        return pk

    def entity(self, name):
        return self.entities[name][0]

    def clone_scene(self, row, **updates):
        values = {k[1:]: v for k, v in dict(row).items() if k not in ('Z_PK', 'Z_ENT', 'Z_OPT') and v is not None}
        values.update(updates)
        return self.insert('Scene', **values)

    def actor(self, entity, **kwargs):
        return self.insert(entity, VISIBILITY=kwargs.pop('VISIBILITY', 1), OPACITY=kwargs.pop('OPACITY', 1.0), **kwargs)

    def file_reference(self, entity, dataset, path, bookmarks):
        self.insert('FileReference', DATASET=dataset, **{'24_DATASET': self.entity(entity)},
                    LASTKNOWNDISPLAYNAME=path.name, BOOKMARK=bookmarks[path])

    def world_transform(self, entity, dataset, archive):
        return self.insert('WorldTransform', TYPE=0, DATASET=dataset, **{'20_DATASET': self.entity(entity)},
                           TRANSFORM=archive)


# Populate anatomy, stock display scenes, overlays/ROIs, targets, grids, and landmarks.
def _write_store(db, template, plan, bookmarks):
    store = _Store(db, template)
    encoded_world = _transform(plan.world)
    image_attrs = {f'CACHEDSIZE{axis}': n for axis, n in zip('XYZ', plan.shape)}
    image_attrs.update(CACHEDSPACINGX=1., CACHEDSPACINGY=1., CACHEDSPACINGZ=1., CACHEDWORLDTRANSFORM=encoded_world)
    anatomy = store.insert('Anatomical', TYPE=0, LAYER=1, PROJECT=1, DEFAULTPROPERTY=1, NAME=plan.subject,
                           ACTUALORIENTATION=0, SCANNERORIENTATION=0, **image_attrs)
    store.insert('Project', HEADTYPE=0, ANATOMICAL=anatomy)
    store.actor('DataSetProperty', DEFAULTDATASET=anatomy, **{'20_DEFAULTDATASET': store.entity('Anatomical')},
                USEMODIFIEDSTRUCTUREDGRID=0, THRESHOLDMIN=plan.window[0], THRESHOLDMAX=plan.window[1],
                LOOKUPTABLE=_builtin_lut('opaqueGrey'))
    store.file_reference('Anatomical', anatomy, plan.anatomy, bookmarks)
    anatomical_world = store.world_transform('Anatomical', anatomy, encoded_world)

    # Keep the stock MRI display modes. No MNI anatomy, template regions,
    # reconstructions, device configuration, or session objects are copied.
    scene_refs = {}
    rows = template.execute("SELECT * FROM ZSCENE WHERE ZUUID LIKE 'scene.%' AND ZNAME IS NULL "
                            "AND ZHASANATOMICAL=1 AND ZHASALLSAMPLES=0 AND ZDIMENSION IN (2,3) "
                            "AND ZSESSION IS NULL")
    for row in rows:
        pk = store.clone_scene(row, CREATIONDATE=store.date)
        scene_refs[row['ZUUID']] = (pk, row)
        db.execute('INSERT INTO Z_20SCENESWEAK VALUES (?,?)', (anatomy, pk))
    _require(all(name in scene_refs for name in ('scene.Sagittal', 'scene.Coronal', 'scene.Transverse')),
             'The v17 template is missing standard anatomical display scenes')

    overlay_luts = {'z': _builtin_lut('hot'), 'r': _builtin_lut('hot'), 'atlas': _builtin_lut('atlas')}
    for layer, overlay in enumerate(plan.overlays, 1):
        if overlay.kind == 'roi':
            _write_roi(store, overlay, anatomy, encoded_world, plan, layer, scene_refs, (1., .5, 0.))
            continue
        default = store.next_pk.get('ZACTORPROPERTY', 1)
        world_pk = store.next_pk.get('ZWORLDTRANSFORM', 1)
        dataset = store.insert('Overlay', TYPE=1, LAYER=layer, DEFAULTPROPERTY=default, ANATOMICAL1=anatomy,
                               NAME=overlay.name, REGISTRATIONTYPE=1, ANATOMICALWORLDTRANSFORM=anatomical_world,
                               REGISTRATIONWORLDTRANSFORM=world_pk, REGISTRATIONTRANSFORM=_transform(np.eye(4)),
                               **image_attrs)
        store.world_transform('Overlay', dataset, encoded_world)
        store.file_reference('Overlay', dataset, overlay.path, bookmarks)
        store.actor('DataSetProperty', DEFAULTDATASET=dataset, **{'20_DEFAULTDATASET': store.entity('Overlay')},
                    VISIBILITY=0, OPACITY=0.65, USEMODIFIEDSTRUCTUREDGRID=0,
                    THRESHOLDMIN=overlay.low, THRESHOLDMAX=overlay.high,
                    LOOKUPTABLE=overlay_luts[overlay.kind])
        for scene, row in scene_refs.values():
            if row['ZHASALLUSEROVERLAYS']:
                db.execute('INSERT INTO Z_20SCENESWEAK VALUES (?,?)', (dataset, scene))

    to_internal = np.linalg.inv(plan.world)
    for name, ras in plan.targets.items():
        axes = plan.target_axes.get(name)
        position = (to_internal @ _pose(ras, axes) if axes is not None
                    else _translation(nib.affines.apply_affine(to_internal, ras)))
        _write_target(store, 'Trajectory', name, position, scene_refs, trajectory=axes is not None)
    for grid in plan.grids:
        position = to_internal @ _pose(grid.ras, grid.axes)
        parent = _write_target(store, 'RectangularGrid', grid.name, position, scene_refs,
                               trajectory=grid.annotation_type == 'trajectory',
                               SIZEX=grid.size, SIZEY=grid.size, SPACINGX=grid.spacing, SPACINGY=grid.spacing,
                               CURVATURE=0., NODETWIST=0., NAMINGSCHEME=0)
        inverse_parent = np.linalg.inv(position)
        for x, y, offset in grid.offsets():
            # BSGridNode.realPosition = parent @ adjustment @ flat @ Rz(nodeTwist).
            # Children inherit the parent annotation. Keep their editable flat offsets.
            adjustment = np.eye(4)
            if grid.nodes is not None:
                desired = to_internal @ grid.node_pose(x, y, offset)
                adjustment = inverse_parent @ desired @ _translation(-offset)
            store.insert('RectangularGridNode', TYPE=4, ISLEAF=1, ENABLED=1, INDEXX=x, INDEXY=y,
                         NAME=f'{grid.name} ({x + 1},{y + 1})', CREATIONDATE=store.date, PARENT=parent,
                         **{'51_PARENT': store.entity('RectangularGrid')},
                         POSITION=_transform(_translation(offset)), TRANSFORM=_transform(adjustment))
    for name, ras in plan.landmarks.items():
        prop = store.next_pk.get('ZACTORPROPERTY', 1)
        landmark = store.insert('LandmarkActor', TYPE=0, SHAPE=0, DEFAULTPROPERTY=prop, CREATIONDATE=store.date,
                                SIZE2D=3., SIZE3D=3., NAME=name, COLOUR=_archive(_colour(1., 1., 0., 2), _class('NSColor')),
                                LOCATION=_point(nib.affines.apply_affine(to_internal, ras)))
        store.actor('LandmarkProperty', DEFAULTLANDMARKACTOR=landmark)
        for scene, row in scene_refs.values():
            if row['ZHASALLSUBJECTLANDMARKS']:
                db.execute('INSERT INTO Z_30SCENESWEAK VALUES (?,?)', (landmark, scene))


# Store binary ROI masks as PaintSegmentation grids with dedicated isolation scenes.
def _write_roi(store, overlay, anatomy, encoded_world, plan, layer, scenes, rgb):
    prop = store.next_pk.get('ZACTORPROPERTY', 1)
    identifier = _uuid()
    roi = store.insert('PaintSegmentation', TYPE=3, LAYER=layer, DEFAULTPROPERTY=prop, DATASET=anatomy,
                       **{'20_DATASET': store.entity('Anatomical')}, NAME=overlay.name, UUID=identifier,
                       PAINTCOLOUR=_archive(_colour(*rgb, 2), _class('NSColor')),
                       THRESHOLDMIN=plan.window[0], THRESHOLDMAX=plan.window[1],
                       STRUCTUREDGRID=_roi_grid(overlay.mask, plan.world))
    store.actor('DataSetProperty', DEFAULTDATASET=roi, **{'20_DEFAULTDATASET': store.entity('PaintSegmentation')},
                USEMODIFIEDSTRUCTUREDGRID=0, THRESHOLDMIN=0., THRESHOLDMAX=255.,
                LOOKUPTABLE=_single_colour_lut(rgb, overlay.name))
    for view in ('Sagittal', 'Coronal', 'Transverse', '3DMPR'):
        standard = f'scene.{view}'
        _, row = scenes[standard]
        scene = store.clone_scene(row, UUID=f'{identifier}&IsolationOverlay-{view}', NAME=standard,
                                  HASALLUSEROVERLAYS=0, HASSOMEMASKOVERLAYS=1, CREATIONDATE=store.date)
        store.db.execute('INSERT INTO Z_20SCENESWEAK VALUES (?,?)', (anatomy, scene))
        store.db.execute('INSERT INTO Z_20SCENESSTRONG VALUES (?,?)', (roi, scene))


# Insert a point marker, trajectory, or grid parent and link it to target-bearing scenes.
def _write_target(store, entity, name, matrix, scenes, *, trajectory=False, **grid_fields):
    prop = store.next_pk.get('ZACTORPROPERTY', 1)
    is_point = entity == 'Trajectory'
    if is_point:  # Required schema defaults for the point target entity.
        grid_fields.update(CHAMBERHEIGHT=30., CHAMBERLENGTH=20., CHAMBEROFFSET=0.,
                           CHAMBEROUTERDIAMETER=20., CHAMBERWIDTH=20.)
    pk = store.insert(entity, NAME=name, TYPE=1 if is_point else 2, ISLEAF=int(is_point),
                      ANNOTATIONTYPE=int(trajectory),
                      POSITION=_transform(matrix), DEFAULTPROPERTY=prop, CREATIONDATE=store.date,
                      MARKERSHAPE=0, TRAJECTORYSHAPE=2 if trajectory else 0, CHAMBERSHAPE=0, SIZE2D=3., SIZE3D=3.,
                      COLOUR=_archive(_colour(0.1, 1., 0.4, 2), _class('NSColor')), **grid_fields)
    store.actor('TargetProperty', DEFAULTTARGETACTOR=pk, **{'56_DEFAULTTARGETACTOR': store.entity(entity)})
    for scene, row in scenes.values():
        if row['ZHASALLTARGETS']:
            store.db.execute('INSERT INTO Z_56SCENESWEAK VALUES (?,?)', (pk, scene))
    return pk


# Read back the finished SQLite store and verify schema, affines, masks, poses, and bookmarks.
def _check_store(project, plan, bookmarks=None):
    def check(condition, message):
        _require(condition, f'Invalid Brainsight draft: {message}')

    def near(actual, expected, message):
        check(np.allclose(actual, expected, rtol=0, atol=ATOL), message)

    with closing(_open_readonly(project)) as db:
        check(db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'SQLite integrity check failed')
        metadata = plistlib.loads(db.execute('SELECT Z_PLIST FROM Z_METADATA').fetchone()[0])
        check(metadata.get('NSStoreModelVersionIdentifiers') == ['BSProjectDocument17'], 'store is not version 17')
        ent = dict(db.execute('SELECT Z_NAME,Z_ENT FROM Z_PRIMARYKEY'))

        def rows(entity):
            table = 'Z' + TABLES.get(entity, entity.upper())
            return list(db.execute(f'SELECT * FROM {table} WHERE Z_ENT=?', (ent[entity],)))

        def only(entity):
            records = rows(entity)
            check(len(records) == 1, f'expected exactly one {entity}')
            return records[0]

        props = {r['Z_PK']: r for r in db.execute('SELECT * FROM ZACTORPROPERTY')}
        stored_bookmarks = {}
        refs = {r['ZDATASET']: r for r in rows('FileReference')}
        worlds = {r['ZDATASET']: r for r in rows('WorldTransform')}

        def file_data(row, entity, path):
            pk = row['Z_PK']
            file = refs[pk]
            check(file['ZLASTKNOWNDISPLAYNAME'] == path.name and file['Z24_DATASET'] == ent[entity] and
                  file['ZBOOKMARK'].startswith(b'book') and (bookmarks is None or bookmarks[path] == file['ZBOOKMARK']),
                  f'bad file reference for {path.name}')
            stored_bookmarks[path] = file['ZBOOKMARK']
            check(tuple(row[f'ZCACHEDSIZE{axis}'] for axis in 'XYZ') == plan.shape and
                  all(row[f'ZCACHEDSPACING{axis}'] == 1 for axis in 'XYZ'), f'bad voxel grid for {path.name}')
            near(_read_transform(row['ZCACHEDWORLDTRANSFORM']), plan.world, f'bad cached affine for {path.name}')
            world = worlds[pk]
            check(world['Z20_DATASET'] == ent[entity] and world['ZTYPE'] == 0, f'bad world reference for {path.name}')
            near(_read_transform(world['ZTRANSFORM']), plan.world, f'bad world affine for {path.name}')
            prop = props[row['ZDEFAULTPROPERTY']]
            check(prop['ZDEFAULTDATASET'] == pk and prop['Z20_DEFAULTDATASET'] == ent[entity],
                  f'bad display properties for {path.name}')
            return prop

        anatomy = only('Anatomical')
        root = only('Project')
        check(root['ZANATOMICAL'] == anatomy['Z_PK'] and root['ZHEADTYPE'] == 0 and
              anatomy['ZNAME'] == plan.subject, 'wrong project anatomy')
        file_data(anatomy, 'Anatomical', plan.anatomy)
        overlays = {r['ZNAME']: r for r in rows('Overlay')}
        rois = {r['ZNAME']: r for r in rows('PaintSegmentation')}
        check(len(overlays) + len(rois) == len(plan.overlays) and
              len(refs) == len(worlds) == len(overlays) + 1, 'wrong number of images or ROIs')
        for overlay in plan.overlays:
            if overlay.kind != 'roi':
                row = overlays[overlay.name]
                prop = file_data(row, 'Overlay', overlay.path)
                check(row['ZTYPE'] == 1 and row['ZREGISTRATIONTYPE'] == 1 and row['ZANATOMICAL1'] == anatomy['Z_PK'] and
                      row['ZANATOMICALWORLDTRANSFORM'] == worlds[anatomy['Z_PK']]['Z_PK'] and
                      row['ZREGISTRATIONWORLDTRANSFORM'] == worlds[row['Z_PK']]['Z_PK'],
                      f'bad native header registration for {overlay.name}')
                near(_read_transform(row['ZREGISTRATIONTRANSFORM']), np.eye(4), f'overlay shifted: {overlay.name}')
                near([prop['ZTHRESHOLDMIN'], prop['ZTHRESHOLDMAX']], [overlay.low, overlay.high],
                     f'bad display range for {overlay.name}')
                continue
            row = rois[overlay.name]
            check(row['ZDATASET'] == anatomy['Z_PK'] and row['ZTYPE'] == 3, f'wrong ROI base for {overlay.name}')
            objects = plistlib.loads(row['ZSTRUCTUREDGRID'])['$objects']
            grid = objects[1]
            check(objects[grid['$class'].data]['$classname'] == 'RRStructuredGrid' and grid['scalarType'] == 3 and
                  tuple(grid[f'size{axis}'] for axis in 'XYZ') == plan.shape, f'bad ROI volume for {overlay.name}')
            transform = objects[grid['worldTransform'].data]
            roi_world = np.array(struct.unpack('<16d', objects[transform['transformData'].data])).reshape(4, 4)
            near(roi_world, plan.world, f'bad ROI affine for {overlay.name}')
            data = objects[grid['mutableVoxelData'].data]['NS.data']
            mask = np.frombuffer(data, dtype=np.uint8).reshape(plan.shape, order='F')[::-1, ::-1, :]
            check(np.array_equal(mask, overlay.mask), f'wrong ROI voxels for {overlay.name}')

        def named(entity, expected):
            records = rows(entity)
            result = {r['ZNAME']: r for r in records}
            check(len(records) == len(result) and result.keys() == set(expected), f'incorrect {entity} names')
            return result

        def annotation_position(row, entity, name, trajectory):
            prop = props[row['ZDEFAULTPROPERTY']]
            kind = 'trajectory' if trajectory else 'marker'
            check(row['ZANNOTATIONTYPE'] == int(trajectory) and row['ZTRAJECTORYSHAPE'] == (2 if trajectory else 0)
                  and prop['ZDEFAULTTARGETACTOR'] == row['Z_PK'] and prop['Z56_DEFAULTTARGETACTOR'] == ent[entity],
                  f'bad {kind} properties for {name}')
            position = _read_transform(row['ZPOSITION'])
            near(position[3], [0., 0., 0., 1.], f'bad homogeneous position for {name}')
            return position

        for name, row in named('Trajectory', plan.targets).items():
            check(row['ZTYPE'] == 1 and row['ZISLEAF'] == 1, f'wrong marker type for {name}')
            axes = plan.target_axes.get(name)
            position = annotation_position(row, 'Trajectory', name, axes is not None)
            if axes is None:
                near(position[:3, :3], np.eye(3), f'orientation on point marker {name}')
            else:
                near((plan.world @ position)[:3, :3], axes.T, f'trajectory axes mismatch for {name}')
            near((plan.world @ position)[:3, 3], plan.targets[name], f'target RAS mismatch for {name}')
        grids = named('RectangularGrid', (g.name for g in plan.grids))
        nodes = rows('RectangularGridNode')
        check(len(nodes) == sum(g.size ** 2 for g in plan.grids), 'incorrect grid node count')
        for grid in plan.grids:
            row = grids[grid.name]
            position = annotation_position(row, 'RectangularGrid', grid.name, grid.annotation_type == 'trajectory')
            check((row['ZSIZEX'], row['ZSIZEY']) == (grid.size, grid.size) and
                  row['ZTYPE'] == 2 and row['ZNODETWIST'] == 0 and row['ZCURVATURE'] == 0,
                  f'wrong grid shape for {grid.name}')
            near([row['ZSPACINGX'], row['ZSPACINGY']], [grid.spacing] * 2, f'wrong grid spacing for {grid.name}')
            centre = plan.world @ position
            near(centre[:3, 3], grid.ras, f'wrong grid centre for {grid.name}')
            near(centre[:3, :3], grid.axes.T, f'wrong grid axes for {grid.name}')
            children = {(n['ZINDEXX'], n['ZINDEXY']): n for n in nodes if n['ZPARENT'] == row['Z_PK']}
            check(children.keys() == {(x, y) for x, y, _ in grid.offsets()}, f'missing grid nodes for {grid.name}')
            for x, y, offset in grid.offsets():
                node = children[x, y]
                check(node['ZNAME'] == f'{grid.name} ({x + 1},{y + 1})', f'bad grid node name for {grid.name}')
                check(node['Z51_PARENT'] == ent['RectangularGrid'] and node['ZTYPE'] == 4 and node['ZENABLED'] == 1,
                      f'wrong parent or grid node type for {grid.name}')
                transform = _read_transform(node['ZTRANSFORM'])
                if grid.nodes is None:
                    near(transform, np.eye(4), f'non-planar grid adjustment for {grid.name}')
                flat = _read_transform(node['ZPOSITION'])
                near(flat, _translation(offset), f'wrong flat node offset for {grid.name}')
                result = centre @ transform @ flat
                near(result, grid.node_pose(x, y, offset), f'grid node pose mismatch for {grid.name} ({x},{y})')
        for name, row in named('LandmarkActor', plan.landmarks).items():
            location = plistlib.loads(row['ZLOCATION'])['$objects'][1]
            xyz = [location[f'{axis}Value'] for axis in 'xyz']
            near(nib.affines.apply_affine(plan.world, xyz), plan.landmarks[name], f'landmark RAS mismatch for {name}')
        for entity in ('Session', 'Sample', 'AtlasSpace', 'Reconstruction'):
            check(not rows(entity), f'unexpected {entity} objects')

    if bookmarks is None and sys.platform == 'darwin':
        _bookmarks(list(stored_bookmarks), stored_bookmarks)
    return {'overlays': len(overlays), 'rois': len(rois), 'targets': len(plan.targets),
            'grids': len(grids), 'grid_nodes': len(nodes), 'landmarks': len(plan.landmarks)}


def validate(folder: Path, project: str = DRAFT) -> dict:
    """Round-trip a draft store, images and RAS coordinates against plan.json."""
    folder = Path(folder).resolve(strict=True)
    _require(Path(project).name == project, f'Invalid project filename: {project}')
    return _check_store(folder / project, _load_plan(folder))


def _publish_exclusive(src: Path, dst: Path) -> None:
    """Publish src to dst without overwriting dst, falling back when hard links are unsupported."""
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


def build(folder: Path) -> Path:
    """Validate plan.json and atomically create a new DRAFT.bsproj in folder."""
    folder = Path(folder).resolve(strict=True)
    output = folder / DRAFT
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f'Brainsight v17 project template is missing: {TEMPLATE}')
    plan = _load_plan(folder)
    files = dict.fromkeys([plan.anatomy, *(o.path for o in plan.overlays if o.kind != 'roi')])
    bookmarks = _bookmarks(list(files))
    # Build and verify the store in a hidden staging directory before publishing.
    with tempfile.TemporaryDirectory(prefix='.brainsight-', dir=folder) as temporary:
        staging = Path(temporary) / DRAFT
        with closing(_open_readonly(TEMPLATE)) as template, closing(sqlite3.connect(staging)) as db, db:
            _write_store(db, template, plan, bookmarks)
        _check_store(staging, plan, bookmarks)
        _publish_exclusive(staging, output)  # Publish once, and never overwrite an existing draft.
    return output
