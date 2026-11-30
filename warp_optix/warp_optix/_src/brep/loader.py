# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenUSD ``BrepArray`` prims -> ``BrepPrim`` records for the GPU, all prims of a load at once.

``parse`` flattens the prims' authored arrays into global tables (faces, loops, edge uses, pcurves,
3D edges, NURBS surfaces) with NumPy per prim; every later stage is a Warp kernel over those tables
(loader_kernels.py), on the GPU: periods and bounds, trim loops in UV (pcurve samples, or 3D edges
projected onto their face), trim chords and slabs, and the NURBS faces' flat rational Bezier patches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PLANE, CYLINDER, CONE, SPHERE, TORUS, NURBS = range(6)
KIND_NAMES = ("plane", "cylinder", "cone", "sphere", "torus", "nurbs")
_SURFACE_KINDS = {
    "BrepSurfacePlaneAPI": PLANE,
    "BrepSurfaceCylinderAPI": CYLINDER,
    "BrepSurfaceConeAPI": CONE,
    "BrepSurfaceSphereAPI": SPHERE,
    "BrepSurfaceTorusAPI": TORUS,
    "BrepSurfaceNurbAPI": NURBS,
}
_ANALYTIC_PREFIX = {
    CYLINDER: "brep:surface:cylinder:",
    CONE: "brep:surface:cone:",
    SPHERE: "brep:surface:sphere:",
    TORUS: "brep:surface:torus:",
    PLANE: "brep:surface:plane:",
}

# face_flags bits
FLAG_FLIP = 1  # the outward (solid -> void) side is opposite the surface normal Su x Sv
FLAG_TRIMMED = 2  # the face has trim segments to test
FLAG_SWAP = 4  # the crossing test runs along +u instead of +v (loops wrap around v)
FLAG_SOLID = 8  # exactly one side of the face bounds a solid region (else a sheet face)
FLAG_CLOSED = 16  # a solid face of a prim whose solid faces close up (each edge used twice, see _solids_closed)

TWO_PI = 2.0 * math.pi
# Trimmed faces: sub-patches longer than this many times their width are halved along their length
# (at most ELONGATED_SPLITS times), so trim culling of whole sub-patches and of shell cells
# (proxy._nurbs_keep) can drop the parts of long strips that a trim cuts away.
MAX_TRIMMED_ASPECT = 4.0
ELONGATED_SPLITS = 3


@dataclass
class BrepPrim:
    """One BrepArray prim flattened for the GPU (object space)."""

    path: str
    world: np.ndarray  # 4x4 object-to-world, column-vector convention
    # faces
    face_kind: np.ndarray
    face_origin: np.ndarray
    face_x: np.ndarray
    face_y: np.ndarray
    face_axis: np.ndarray
    face_params: np.ndarray
    face_range: np.ndarray  # (F, 4) umin, umax, vmin, vmax
    face_period: np.ndarray  # (F, 2)
    face_flags: np.ndarray
    face_slab: np.ndarray  # (F, 2) slab base, slab count
    face_slab_map: np.ndarray  # (F, 2) lo, 1 / width  along the slab axis
    slab_start: np.ndarray
    slab_segments: np.ndarray
    segments: np.ndarray  # (S, 4) a.u a.v b.u b.v (swapped for FLAG_SWAP faces)
    segment_bulge: np.ndarray  # (S,) signed chord-to-curve midpoint distance (see _build_trim)
    # primitives
    prim_kind: np.ndarray
    prim_face: np.ndarray
    prim_bounds: np.ndarray  # (P, 6)
    prim_cv: np.ndarray
    prim_degree: np.ndarray  # (P, 2)
    prim_uv: np.ndarray  # (P, 4)
    prim_tol: np.ndarray
    cvs: np.ndarray  # (C, 4) homogeneous
    stats: dict = field(default_factory=dict)
    # Trim chords the slab test drops (no a-extent, no bulge: no vertical ray crosses them), as
    # (face, a, lowest c, highest c) in the faces' (a, c) coordinates: cell classification needs them.
    trim_verticals: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    # Trim cell grids (trim_grid.build_trim_grids), built on first use and cached here.
    trim_grids: tuple | None = field(default=None, repr=False, compare=False)


class _Attribute:
    def __init__(self, value):
        self._value = value

    def __bool__(self) -> bool:
        return self._value is not None

    def HasAuthoredValue(self) -> bool:  # noqa: N802 - mirrors Usd.Attribute
        return self._value is not None

    def Get(self):  # noqa: N802
        return self._value


class PrimSnapshot:
    """A BrepArray prim's authored attributes as plain arrays: picklable, for worker processes."""

    def __init__(self, prim):
        self.path = str(prim.GetPath())
        self.values = {}
        for attribute in prim.GetAuthoredAttributes():
            value = attribute.Get()
            if value is None:
                continue
            if "token" in str(attribute.GetTypeName()):
                self.values[attribute.GetName()] = [str(v) for v in value]
            else:
                self.values[attribute.GetName()] = np.asarray(value)

    def GetAttribute(self, name: str) -> _Attribute:  # noqa: N802 - mirrors Usd.Prim
        return _Attribute(self.values.get(name))

    def GetPath(self) -> str:  # noqa: N802
        return self.path


def local_transform(prim, time=None) -> tuple[np.ndarray, bool]:
    """A prim's local transform (4x4, column vectors) and whether it resets the transform stack.

    Without the omniSolid schema plugin, USD does not know ``BrepArray`` is a ``Gprim`` and
    ``UsdGeom.Xformable`` rejects it, which would drop its own xformOps. Evaluate them directly.
    """
    from pxr import Gf, Usd, UsdGeom  # noqa: PLC0415

    time = Usd.TimeCode.Default() if time is None else time
    xformable = UsdGeom.Xformable(prim)
    if xformable:
        return np.array(xformable.GetLocalTransformation(time), dtype=np.float64).T, xformable.GetResetXformStack()
    order = prim.GetAttribute("xformOpOrder")
    names = order.Get() if order and order.HasAuthoredValue() else []
    matrix = Gf.Matrix4d(1.0)
    reset = False
    for name in names or []:
        if name == "!resetXformStack!":
            reset = True
            continue
        inverse = name.startswith("!invert!")
        attribute = prim.GetAttribute(name[len("!invert!") :] if inverse else name)
        matrix = UsdGeom.XformOp(attribute, inverse).GetOpTransform(time) * matrix
    return np.array(matrix, dtype=np.float64).T, reset


EDGE_NURBS, EDGE_LINE, EDGE_CIRCLE, EDGE_ELLIPSE = range(4)
_EDGE_KINDS = {
    "BrepCurve3dNurbAPI": EDGE_NURBS,
    "BrepCurve3dLineAPI": EDGE_LINE,
    "BrepCurve3dCircleAPI": EDGE_CIRCLE,
    "BrepCurve3dEllipseAPI": EDGE_ELLIPSE,
}


def _get(values: dict, name: str, dtype=np.float64, width: int = 0) -> np.ndarray:
    value = values.get(name)
    if value is None:
        return np.zeros((0, width) if width else 0, dtype=dtype)
    if dtype is str:
        return np.asarray(value, dtype=object)
    array = np.asarray(value, dtype=dtype)
    return array.reshape(-1, width) if width else array.reshape(-1)


def _frames(axis: np.ndarray, ref: np.ndarray):
    a = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    x = ref - np.sum(ref * a, axis=-1, keepdims=True) * a
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return x, np.cross(a, x), a


def _offsets(counts) -> np.ndarray:
    counts = np.asarray(counts, np.int64)
    return np.concatenate([[0], np.cumsum(counts)])


@dataclass
class Batch:
    """Every prim's topology and geometry as global, concatenated tables (host)."""

    paths: list = field(default_factory=list)
    diag: np.ndarray = None  # (prims,)
    prim_faces: np.ndarray = None  # (prims + 1,) face offsets
    # faces
    face_prim: np.ndarray = None
    face_kind: np.ndarray = None
    face_range: np.ndarray = None  # (F, 4) umin, umax, vmin, vmax
    face_rect_trim: np.ndarray = None  # trimType "rectangular"
    face_flags: np.ndarray = None  # FLAG_FLIP | FLAG_SOLID | FLAG_CLOSED
    face_origin: np.ndarray = None
    face_x: np.ndarray = None
    face_y: np.ndarray = None
    face_axis: np.ndarray = None
    face_params: np.ndarray = None  # (F, 2)
    face_nurbs: np.ndarray = None  # NURBS surface index or -1
    face_loops: np.ndarray = None  # (F + 1,) offsets into loops (non-empty loops only)
    # loops (non-empty)
    loop_uses: np.ndarray = None  # (L + 1,) offsets into edge uses
    # edge uses, in loop order
    use_edge: np.ndarray = None  # global edge index
    use_same: np.ndarray = None
    use_pcurve: np.ndarray = None  # global pcurve index or -1
    # pcurves (UV NURBS curves; one record per edge use of a prim, possibly empty)
    pc_count: np.ndarray = None
    pc_order: np.ndarray = None
    pc_cv: np.ndarray = None  # (P + 1,) offsets
    pc_knot: np.ndarray = None  # (P + 1,) offsets
    pc_points: np.ndarray = None  # (C, 2)
    pc_weights: np.ndarray = None
    pc_knots: np.ndarray = None
    # 3D edges
    edge_kind: np.ndarray = None
    edge_range: np.ndarray = None  # (G, 2)
    edge_a: np.ndarray = None  # (G, 3): line origin / circle, ellipse center
    edge_b: np.ndarray = None  # (G, 3): line direction / circle, ellipse x axis (unit)
    edge_c: np.ndarray = None  # (G, 3): circle, ellipse y axis (unit)
    edge_r: np.ndarray = None  # (G, 2): circle radius / ellipse x, y radii
    edge_nurbs: np.ndarray = None  # 3D NURBS curve index or -1
    ec_count: np.ndarray = None
    ec_order: np.ndarray = None
    ec_cv: np.ndarray = None
    ec_knot: np.ndarray = None
    ec_points: np.ndarray = None  # (C, 3)
    ec_weights: np.ndarray = None
    ec_knots: np.ndarray = None
    # NURBS surfaces
    ns_count: np.ndarray = None  # (N, 2)
    ns_order: np.ndarray = None  # (N, 2)
    ns_cv: np.ndarray = None  # (N + 1,)
    ns_uknot: np.ndarray = None  # (N + 1,)
    ns_vknot: np.ndarray = None  # (N + 1,)
    ns_points: np.ndarray = None  # (C, 3)
    ns_weights: np.ndarray = None
    ns_uknots: np.ndarray = None
    ns_vknots: np.ndarray = None


def _closed_solids(kinds, solid, loop_counts, eu_counts, eu_edge) -> bool:
    """loader._solids_closed for one prim, vectorized."""
    faces = np.flatnonzero(solid)
    if not len(faces):
        return False
    loop_off = _offsets(loop_counts)
    eu_off = _offsets(eu_counts)
    first, last = loop_off[faces], loop_off[faces + 1]
    loopless = first == last
    if np.any(loopless & ~np.isin(kinds[faces], (SPHERE, TORUS))):
        return False
    lo, hi = eu_off[first[~loopless]], eu_off[last[~loopless]]
    if not len(lo):
        return True
    take = np.repeat(lo, hi - lo) + (np.arange((hi - lo).sum()) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo))
    counts = np.bincount(eu_edge[take])
    return bool(np.all(counts[counts > 0] % 2 == 0))


def parse(snapshots: list[PrimSnapshot]) -> Batch:
    """Flatten snapshotted BrepArray prims (object space) into a Batch."""
    parts: dict[str, list] = {}

    def add(name, value):
        parts.setdefault(name, []).append(value)

    paths, diags, nfaces = [], [], []
    face_base = loop_base = use_base = edge_base = pc_base = ec_base = ns_base = 0
    for snap in snapshots:
        v = snap.values
        paths.append(snap.path)
        kinds = np.array([_SURFACE_KINDS[str(t)] for t in v.get("face:surfaceType", [])], np.int64)
        nf = len(kinds)
        nfaces.append(nf)
        extent = _get(v, "brep:extent", np.float64, 3)
        diags.append(float(np.linalg.norm(extent.max(axis=0) - extent.min(axis=0))) if len(extent) else 1.0)
        rng = _get(v, "face:range", np.float64, 2).reshape(-1, 4)[:, [0, 2, 1, 3]]
        trim_type = _get(v, "face:trimType", str)
        loop_count = _get(v, "face:loopCount", np.int64)
        eu_count = _get(v, "loop:edgeuseCount", np.int64)
        eu_edge = _get(v, "edgeuse:edgeIndex", np.int64)
        eu_same = np.array([str(t) == "same" for t in v.get("edgeuse:orientationType", [])], bool)
        # Orientation (loader.load_brep_prim): faceuses bounding a solid region.
        region_type = _get(v, "region:type", str)
        region_shells = _get(v, "region:shellCount", np.int64)
        shell_fu = _get(v, "shell:faceuseCount", np.int64)
        fu_face = _get(v, "faceuse:faceIndex", np.int64)
        fu_same = np.array([str(t) == "same" for t in v.get("faceuse:orientationType", [])], bool)
        shell_solid = (
            np.repeat(region_type == "solidRegion", region_shells) if len(region_shells) else np.zeros(0, bool)
        )
        fu_solid = np.repeat(shell_solid, shell_fu[: len(shell_solid)]) if len(shell_solid) else np.zeros(0, bool)
        fu_solid = np.concatenate([fu_solid, np.zeros(max(0, len(fu_face) - len(fu_solid)), bool)])[: len(fu_face)]
        flip = np.zeros(nf, bool)
        solid_sides = np.zeros(nf, np.int64)
        sf, ss = fu_face[fu_solid], fu_same[fu_solid]
        if len(sf):
            last = len(sf) - 1 - np.unique(sf[::-1], return_index=True)[1]  # the last solid faceuse wins
            flip[sf[last]] = ss[last]
            np.add.at(solid_sides, sf, 1)
        flags = np.where(flip, FLAG_FLIP, 0) | np.where(solid_sides == 1, FLAG_SOLID, 0)
        if _closed_solids(kinds, solid_sides == 1, loop_count, eu_count, eu_edge):
            flags |= np.where(solid_sides == 1, FLAG_CLOSED, 0)
        add("face_kind", kinds)
        add("face_prim", np.full(nf, len(paths) - 1))
        add("face_range", rng.astype(np.float64))
        add("face_rect_trim", trim_type == "rectangular")
        add("face_flags", flags.astype(np.int32))
        # Surfaces: analytic frames and params, NURBS records, in order of use per kind.
        # NURBS faces keep Surface's default frame (the device reads none of it).
        origin = np.zeros((nf, 3))
        x = np.tile([1.0, 0.0, 0.0], (nf, 1))
        y = np.tile([0.0, 1.0, 0.0], (nf, 1))
        axis = np.tile([0.0, 0.0, 1.0], (nf, 1))
        params = np.zeros((nf, 2))
        nurbs = np.full(nf, -1, np.int64)
        for kind, prefix in _ANALYTIC_PREFIX.items():
            faces = np.flatnonzero(kinds == kind)
            if not len(faces):
                continue
            o = _get(v, prefix + ("center" if kind == SPHERE else "origin"), np.float64, 3)
            fx, fy, fa = _frames(
                _get(v, prefix + "axis", np.float64, 3), _get(v, prefix + "refDirection", np.float64, 3)
            )
            origin[faces], x[faces], y[faces], axis[faces] = (
                o[: len(faces)],
                fx[: len(faces)],
                fy[: len(faces)],
                fa[: len(faces)],
            )
            if kind == CONE:
                params[faces, 0] = _get(v, prefix + "radius")[: len(faces)]
                # math.tan as the reference loader (NumPy's vectorized tan can differ in the last bit)
                params[faces, 1] = [math.tan(float(t)) for t in _get(v, prefix + "semiAngle")[: len(faces)]]
            elif kind == TORUS:
                params[faces, 0] = _get(v, prefix + "majorRadius")[: len(faces)]
                params[faces, 1] = _get(v, prefix + "minorRadius")[: len(faces)]
            elif kind != PLANE:
                params[faces, 0] = _get(v, prefix + "radius")[: len(faces)]
        nb = "brep:surface:nurb:"
        nfaces_n = np.flatnonzero(kinds == NURBS)
        if len(nfaces_n):
            counts = np.stack([_get(v, nb + "uVertexCount", np.int64), _get(v, nb + "vVertexCount", np.int64)], 1)
            orders = np.stack([_get(v, nb + "uOrder", np.int64), _get(v, nb + "vOrder", np.int64)], 1)
            cvs = _get(v, nb + "controlVertices", np.float64, 3)
            w = _get(v, nb + "weights")
            if len(w) != len(cvs):
                w = np.ones(len(cvs))
            nurbs[nfaces_n] = ns_base + np.arange(len(nfaces_n))
            ns_base += len(counts)
            add("ns_count", counts)
            add("ns_order", orders)
            add("ns_points", cvs)
            add("ns_weights", w)
            add("ns_uknots", _get(v, nb + "uKnots"))
            add("ns_vknots", _get(v, nb + "vKnots"))
            add("ns_ncv", counts[:, 0] * counts[:, 1])
            add("ns_nuk", counts[:, 0] + orders[:, 0])
            add("ns_nvk", counts[:, 1] + orders[:, 1])
        add("face_origin", origin)
        add("face_x", x)
        add("face_y", y)
        add("face_axis", axis)
        add("face_params", params)
        add("face_nurbs", nurbs)
        # Loops (non-empty ones, as load_brep_prim keeps them) and edge uses.
        nonempty = eu_count > 0
        loop_face = np.repeat(np.arange(nf), loop_count)
        add("face_nloops", np.bincount(loop_face[nonempty], minlength=nf))
        add("loop_nuses", eu_count[nonempty])
        eu_off = _offsets(eu_count)
        keep = np.repeat(nonempty, eu_count)
        add("use_edge", eu_edge[keep] + edge_base)
        add("use_same", eu_same[keep])
        # pcurves: one record per edge use of the prim
        uvb = "brep:curveUv:nurb:"
        uv_counts = _get(v, uvb + "vertexCount", np.int64)
        if len(uv_counts):
            uv_orders = _get(v, uvb + "order", np.int64)
            valid = (uv_counts > 0) & (uv_orders > 0)
            pc = np.where(valid, np.arange(len(uv_counts)) + pc_base, -1)
            add(
                "use_pcurve",
                pc[np.arange(len(eu_edge))[keep]] if len(pc) >= len(eu_edge) else np.full(int(keep.sum()), -1),
            )
            w = _get(v, uvb + "weights")
            cvs = _get(v, uvb + "controlVertices", np.float64, 2)
            add("pc_count", uv_counts)
            add("pc_order", uv_orders)
            add("pc_points", cvs)
            add("pc_weights", w if len(w) == len(cvs) else np.ones(len(cvs)))
            add("pc_knots", _get(v, uvb + "knots"))
            add("pc_nknot", uv_counts + uv_orders)
            pc_base += len(uv_counts)
        else:
            add("use_pcurve", np.full(int(keep.sum()), -1))
        del eu_off
        # 3D edges
        ekind = np.array([_EDGE_KINDS[str(t)] for t in v.get("edge:curveType", [])], np.int64)
        ng = len(ekind)
        erange = _get(v, "edge:range", np.float64, 2)
        ea, eb, ec = (np.zeros((ng, 3)) for _ in range(3))
        er = np.zeros((ng, 2))
        enurbs = np.full(ng, -1, np.int64)
        lb, cb, eb_ = (
            "brep:edge3dLine:curve3d:line:",
            "brep:edge3dCircle:curve3d:circle:",
            "brep:edge3dEllipse:curve3d:ellipse:",
        )
        idx = np.flatnonzero(ekind == EDGE_LINE)
        if len(idx):
            ea[idx] = _get(v, lb + "origin", np.float64, 3)[: len(idx)]
            eb[idx] = _get(v, lb + "direction", np.float64, 3)[: len(idx)]
        for kind, base in ((EDGE_CIRCLE, cb), (EDGE_ELLIPSE, eb_)):
            idx = np.flatnonzero(ekind == kind)
            if not len(idx):
                continue
            fx, fy, _ = _frames(_get(v, base + "axis", np.float64, 3), _get(v, base + "refDirection", np.float64, 3))
            ea[idx] = _get(v, base + "center", np.float64, 3)[: len(idx)]
            eb[idx], ec[idx] = fx[: len(idx)], fy[: len(idx)]
            if kind == EDGE_CIRCLE:
                er[idx, 0] = _get(v, base + "radius")[: len(idx)]
            else:
                er[idx, 0] = _get(v, base + "xRadius")[: len(idx)]
                er[idx, 1] = _get(v, base + "yRadius")[: len(idx)]
        idx = np.flatnonzero(ekind == EDGE_NURBS)
        if len(idx):
            enb = "brep:edge3dNurb:curve3d:nurb:"
            ecount = _get(v, enb + "vertexCount", np.int64)
            eorder = _get(v, enb + "order", np.int64)
            cvs = _get(v, enb + "controlVertices", np.float64, 3)
            w = _get(v, enb + "weights")
            enurbs[idx] = ec_base + np.arange(len(idx))
            ec_base += len(ecount)
            add("ec_count", ecount)
            add("ec_order", eorder)
            add("ec_points", cvs)
            add("ec_weights", w if len(w) == len(cvs) else np.ones(len(cvs)))
            add("ec_knots", _get(v, enb + "knots"))
            add("ec_nknot", ecount + eorder)
        add("edge_kind", ekind)
        add("edge_range", erange.reshape(-1, 2)[:ng] if ng else np.zeros((0, 2)))
        add("edge_a", ea)
        add("edge_b", eb)
        add("edge_c", ec)
        add("edge_r", er)
        add("edge_nurbs", enurbs)
        face_base += nf
        edge_base += ng
        loop_base += int(nonempty.sum())
        use_base += int(keep.sum())

    def cat(name, empty):
        values = parts.get(name)
        return np.concatenate(values) if values else empty

    b = Batch(paths=paths, diag=np.array(diags), prim_faces=_offsets(nfaces))
    b.face_prim = cat("face_prim", np.zeros(0, np.int64))
    b.face_kind = cat("face_kind", np.zeros(0, np.int64))
    b.face_range = cat("face_range", np.zeros((0, 4)))
    b.face_rect_trim = cat("face_rect_trim", np.zeros(0, bool))
    b.face_flags = cat("face_flags", np.zeros(0, np.int32))
    for name in ("face_origin", "face_x", "face_y", "face_axis"):
        setattr(b, name, cat(name, np.zeros((0, 3))))
    b.face_params = cat("face_params", np.zeros((0, 2)))
    b.face_nurbs = cat("face_nurbs", np.zeros(0, np.int64))
    b.face_loops = _offsets(cat("face_nloops", np.zeros(0, np.int64)))
    b.loop_uses = _offsets(cat("loop_nuses", np.zeros(0, np.int64)))
    b.use_edge = cat("use_edge", np.zeros(0, np.int64))
    b.use_same = cat("use_same", np.zeros(0, bool))
    b.use_pcurve = cat("use_pcurve", np.zeros(0, np.int64))
    b.pc_count = cat("pc_count", np.zeros(0, np.int64))
    b.pc_order = cat("pc_order", np.zeros(0, np.int64))
    b.pc_cv = _offsets(b.pc_count)
    b.pc_knot = _offsets(cat("pc_nknot", np.zeros(0, np.int64)))
    b.pc_points = cat("pc_points", np.zeros((0, 2)))
    b.pc_weights = cat("pc_weights", np.zeros(0))
    b.pc_knots = cat("pc_knots", np.zeros(0))
    b.edge_kind = cat("edge_kind", np.zeros(0, np.int64))
    b.edge_range = cat("edge_range", np.zeros((0, 2)))
    for name in ("edge_a", "edge_b", "edge_c"):
        setattr(b, name, cat(name, np.zeros((0, 3))))
    b.edge_r = cat("edge_r", np.zeros((0, 2)))
    b.edge_nurbs = cat("edge_nurbs", np.zeros(0, np.int64))
    b.ec_count = cat("ec_count", np.zeros(0, np.int64))
    b.ec_order = cat("ec_order", np.zeros(0, np.int64))
    b.ec_cv = _offsets(b.ec_count)
    b.ec_knot = _offsets(cat("ec_nknot", np.zeros(0, np.int64)))
    b.ec_points = cat("ec_points", np.zeros((0, 3)))
    b.ec_weights = cat("ec_weights", np.zeros(0))
    b.ec_knots = cat("ec_knots", np.zeros(0))
    b.ns_count = cat("ns_count", np.zeros((0, 2), np.int64))
    b.ns_order = cat("ns_order", np.zeros((0, 2), np.int64))
    b.ns_cv = _offsets(cat("ns_ncv", np.zeros(0, np.int64)))
    b.ns_uknot = _offsets(cat("ns_nuk", np.zeros(0, np.int64)))
    b.ns_vknot = _offsets(cat("ns_nvk", np.zeros(0, np.int64)))
    b.ns_points = cat("ns_points", np.zeros((0, 3)))
    b.ns_weights = cat("ns_weights", np.zeros(0))
    b.ns_uknots = cat("ns_uknots", np.zeros(0))
    b.ns_vknots = cat("ns_vknots", np.zeros(0))
    return b


# ---------------------------------------------------------------------------------------------
# GPU stages
# ---------------------------------------------------------------------------------------------


def _spans(knots: np.ndarray, knot_off: np.ndarray, counts: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """NurbsCurve.spans of many curves: the increasing knot intervals of each domain, at least 1."""
    p = orders - 1
    length = np.maximum(counts - p, 0)
    owner = np.repeat(np.arange(len(counts)), length)
    j = np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length) + np.repeat(knot_off + p, length)
    inc = knots[j + 1] > knots[j] if len(j) else np.zeros(0, bool)
    return np.maximum(1, np.bincount(owner, weights=inc, minlength=len(counts)).astype(np.int64))


class Device:
    """The batch's tables on a Warp device, as the kernels' structs."""

    def __init__(self, b: Batch, device):
        import warp as wp  # noqa: PLC0415

        from . import loader_kernels as K  # noqa: PLC0415

        self.wp, self.K, self.device = wp, K, device

        def arr(values, dtype, empty_shape=(1,)):
            values = np.ascontiguousarray(values)
            if values.size == 0:
                return wp.zeros(empty_shape, dtype=dtype, device=device)
            return wp.array(values, dtype=dtype, device=device)

        self.arr = arr
        n = K.Nurbs()
        n.counts = arr(b.ns_count.astype(np.int32), wp.int32, (1, 2))
        n.orders = arr(b.ns_order.astype(np.int32), wp.int32, (1, 2))
        n.uk_off = arr(b.ns_uknot[:-1].astype(np.int32), wp.int32)
        n.vk_off = arr(b.ns_vknot[:-1].astype(np.int32), wp.int32)
        n.cv_off = arr(b.ns_cv[:-1].astype(np.int32), wp.int32)
        n.uknots = arr(b.ns_uknots, wp.float64)
        n.vknots = arr(b.ns_vknots, wp.float64)
        n.points = arr(b.ns_points, wp.vec3d)
        n.weights = arr(b.ns_weights, wp.float64)
        self.nurbs = n

        def curves(count, order, cv, knot, points, weights, knots, dim):
            c = K.Curves()
            c.count = arr(count.astype(np.int32), wp.int32)
            c.order = arr(order.astype(np.int32), wp.int32)
            c.cv_off = arr(cv[:-1].astype(np.int32), wp.int32)
            c.knot_off = arr(knot[:-1].astype(np.int32), wp.int32)
            c.points = arr(points, wp.float64, (1, dim))
            c.weights = arr(weights, wp.float64)
            c.knots = arr(knots, wp.float64)
            return c

        for name, orders in (("pcurve", b.pc_order), ("3D edge", b.ec_order)):
            if len(orders) and int(orders.max()) > K.MAX_CURVE_ORDER:
                raise ValueError(f"{name} order {int(orders.max())} > {K.MAX_CURVE_ORDER} is not supported")
        if len(b.ns_order) and int(b.ns_order.max()) > 8:
            raise ValueError(f"NURBS surface order {int(b.ns_order.max())} > 8 is not supported")
        self.pcurves = curves(b.pc_count, b.pc_order, b.pc_cv, b.pc_knot, b.pc_points, b.pc_weights, b.pc_knots, 2)
        self.curves3 = curves(b.ec_count, b.ec_order, b.ec_cv, b.ec_knot, b.ec_points, b.ec_weights, b.ec_knots, 3)
        e = K.Edges()
        e.kind = arr(b.edge_kind.astype(np.int32), wp.int32)
        e.rng = arr(b.edge_range, wp.vec2d)
        e.a = arr(b.edge_a, wp.vec3d)
        e.b = arr(b.edge_b, wp.vec3d)
        e.c = arr(b.edge_c, wp.vec3d)
        e.r = arr(b.edge_r, wp.vec2d)
        e.nurbs = arr(b.edge_nurbs.astype(np.int32), wp.int32)
        self.edges = e
        f = K.Faces()
        f.kind = arr(b.face_kind.astype(np.int32), wp.int32)
        f.nurbs = arr(np.maximum(b.face_nurbs, 0).astype(np.int32), wp.int32)
        f.origin = arr(b.face_origin, wp.vec3d)
        f.x = arr(b.face_x, wp.vec3d)
        f.y = arr(b.face_y, wp.vec3d)
        f.axis = arr(b.face_axis, wp.vec3d)
        f.params = arr(b.face_params, wp.vec2d)
        f.rng = arr(b.face_range, wp.vec4d)
        f.period = wp.zeros(max(len(b.face_kind), 1), dtype=wp.vec2d, device=device)
        self.faces = f


def face_periods_and_bounds(b: Batch, d: Device):
    """Surface.periods of every face, and Surface.bounds of the analytic ones (kernels of
    loader_kernels, all prims at once): (periods (F, 2), analytic lo (F, 3), hi (F, 3))."""
    LK = d.K

    wp = d.wp
    nf = len(b.face_kind)
    periods = np.zeros((nf, 2))
    periods[np.isin(b.face_kind, (CYLINDER, CONE, SPHERE))] = (2.0 * math.pi, 0.0)
    periods[b.face_kind == TORUS] = (2.0 * math.pi, 2.0 * math.pi)
    nf_nurbs = np.flatnonzero(b.face_kind == NURBS)
    if len(nf_nurbs):
        s = b.face_nurbs[nf_nurbs]
        out = wp.empty(len(s), dtype=wp.vec2d, device=d.device)
        wp.launch(
            LK.nurbs_periods,
            len(s),
            [
                d.arr(b.ns_count[s].astype(np.int32), wp.int32),
                d.arr(b.ns_order[s].astype(np.int32), wp.int32),
                d.arr(b.ns_uknot[s].astype(np.int32), wp.int32),
                d.arr(b.ns_vknot[s].astype(np.int32), wp.int32),
                d.arr(b.ns_cv[s].astype(np.int32), wp.int32),
                d.nurbs.uknots,
                d.nurbs.vknots,
                d.nurbs.points,
                d.nurbs.weights,
            ],
            outputs=[out],
            device=d.device,
        )
        periods[nf_nurbs] = out.numpy()
    d.faces.period = d.arr(periods, wp.vec2d)
    lo = np.zeros((nf, 3))
    hi = np.zeros((nf, 3))
    analytic = np.flatnonzero(b.face_kind != NURBS)
    if len(analytic):
        lo_d = wp.empty(len(analytic), dtype=wp.vec3d, device=d.device)
        hi_d = wp.empty(len(analytic), dtype=wp.vec3d, device=d.device)
        wp.launch(
            LK.analytic_bounds,
            len(analytic),
            [
                d.arr(b.face_kind[analytic].astype(np.int32), wp.int32),
                d.arr(b.face_origin[analytic], wp.vec3d),
                d.arr(b.face_x[analytic], wp.vec3d),
                d.arr(b.face_y[analytic], wp.vec3d),
                d.arr(b.face_axis[analytic], wp.vec3d),
                d.arr(b.face_params[analytic], wp.vec2d),
                d.arr(b.face_range[analytic], wp.vec4d),
                24,
            ],
            outputs=[lo_d, hi_d],
            device=d.device,
        )
        lo[analytic], hi[analytic] = lo_d.numpy(), hi_d.numpy()
    return periods, lo, hi


@dataclass
class Loops:
    """Trim loops in UV on the device: ``poly`` holds each loop's dense polyline."""

    faces: np.ndarray  # faces with loops, in face order
    face_loop: np.ndarray  # (len(faces) + 1,) offsets into loops
    loop_face: np.ndarray
    loop_points: np.ndarray  # (L, 2) first point, count
    loop_open: np.ndarray
    loop_box: np.ndarray  # (L, 4)
    poly: object  # wp.array of vec2d
    projected_uses: int = 0


def trim_loops(b: Batch, d: Device, periods: np.ndarray, samples_per_span: int = 6) -> Loops:
    """loader._face_loops_uv of every face with trim loops, all prims at once."""
    wp, K = d.wp, d.K
    nloops = np.diff(b.face_loops)
    faces = np.flatnonzero((nloops > 0) & ~(b.face_rect_trim & (nloops <= 1)))
    loops = (
        np.concatenate([np.arange(b.face_loops[f], b.face_loops[f + 1]) for f in faces])
        if len(faces)
        else np.zeros(0, np.int64)
    )
    loop_face = np.repeat(faces, nloops[faces])
    face_loop = _offsets(nloops[faces])
    lu0, lu1 = b.loop_uses[loops], b.loop_uses[loops + 1]
    uses = np.repeat(lu0, lu1 - lu0) + (
        np.arange((lu1 - lu0).sum()) - np.repeat(np.cumsum(lu1 - lu0) - (lu1 - lu0), lu1 - lu0)
    )
    use_loop = np.repeat(np.arange(len(loops)), lu1 - lu0)
    use_face = loop_face[use_loop]
    periodic = np.any(periods[use_face] != 0.0, axis=1)
    pc = b.use_pcurve[uses]
    has_pc = pc >= 0
    pcs = np.maximum(pc, 0)
    pc_order = b.pc_order if len(b.pc_order) else np.zeros(1, np.int64)
    pc_count = b.pc_count if len(b.pc_count) else np.zeros(1, np.int64)
    order = np.where(has_pc, pc_order[pcs], 0)
    count = np.where(has_pc, pc_count[pcs], 0)
    mode = np.where(has_pc, np.where((order == 2) & ~periodic, K.MODE_CORNERS, K.MODE_PCURVE), K.MODE_PROJECTED)
    length = np.zeros(len(uses), np.int64)
    domain = np.zeros((len(uses), 2))
    src = np.zeros(len(uses), np.int64)
    sel = mode == K.MODE_CORNERS
    length[sel] = 2 * count[sel] - 1
    src[sel] = pc[sel]
    sel = mode == K.MODE_PCURVE
    if sel.any():
        c = pc[sel]
        spans = _spans(b.pc_knots, b.pc_knot[c], b.pc_count[c], b.pc_order[c])
        length[sel] = 2 * np.maximum(8, samples_per_span * spans * (b.pc_order[c] - 1)) + 1
        domain[sel, 0] = b.pc_knots[b.pc_knot[c] + b.pc_order[c] - 1]
        domain[sel, 1] = b.pc_knots[b.pc_knot[c] + b.pc_count[c]]
        src[sel] = c
    sel = mode == K.MODE_PROJECTED
    if sel.any():
        g = b.use_edge[uses[sel]]
        kind = b.edge_kind[g]
        t0, t1 = b.edge_range[g, 0], b.edge_range[g, 1]
        n = np.zeros(len(g), np.int64)
        nb = kind == EDGE_NURBS
        if nb.any():
            c = b.edge_nurbs[g[nb]]
            spans = _spans(b.ec_knots, b.ec_knot[c], b.ec_count[c], b.ec_order[c])
            n[nb] = 2 * np.maximum(8, samples_per_span * spans * (b.ec_order[c] - 1)) + 1
        n[kind == EDGE_LINE] = 33
        arc = (kind == EDGE_CIRCLE) | (kind == EDGE_ELLIPSE)
        n[arc] = (
            2
            * np.maximum(
                8, np.ceil(np.abs(t1[arc] - t0[arc]) / (2.0 * math.pi) * 8 * samples_per_span).astype(np.int64)
            )
            + 1
        )
        length[sel] = n
        domain[sel] = np.stack([t0, t1], 1)
        src[sel] = g
    # Layout: each loop's pieces in order with one joining slot between consecutive pieces.
    first_in_loop = np.r_[True, use_loop[1:] != use_loop[:-1]] if len(uses) else np.zeros(0, bool)
    slots = length + np.where(first_in_loop, 0, 1)
    slot_end = np.cumsum(slots)
    use_first = slot_end - length
    total = int(slot_end[-1]) if len(slot_end) else 0
    gaps = (use_first - 1)[~first_in_loop]
    loop_points = (
        np.stack(
            [use_first[first_in_loop], np.bincount(use_loop, weights=slots, minlength=len(loops)).astype(np.int64)], 1
        )
        if len(loops)
        else np.zeros((0, 2), np.int64)
    )
    point_use = np.full(max(total, 1), -1, np.int64)
    point_use[
        np.repeat(use_first, length) + (np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length))
    ] = np.repeat(np.arange(len(uses)), length)
    arr = d.arr
    i32 = np.int32
    n_slots = max(total, 1)
    poly = wp.empty(n_slots, dtype=wp.vec2d, device=d.device)
    use_first_d = arr(use_first.astype(i32), wp.int32)
    use_len_d = arr(length.astype(i32), wp.int32)
    use_face_d = arr(use_face.astype(i32), wp.int32)
    point_use_d = arr(point_use.astype(i32), wp.int32)
    if total:
        wp.launch(
            K.use_points,
            total,
            [
                use_first_d,
                use_len_d,
                arr(mode.astype(i32), wp.int32),
                arr(src.astype(i32), wp.int32),
                arr(b.use_same[uses].astype(i32), wp.int32),
                use_face_d,
                arr(domain, wp.vec2d),
                point_use_d,
                d.faces,
                d.nurbs,
                d.pcurves,
                d.edges,
                d.curves3,
                poly,
            ],
            device=d.device,
        )
    projected = np.flatnonzero(mode == K.MODE_PROJECTED)
    degenerate_h = np.zeros((max(len(uses), 1), 2), np.int32)
    if len(projected):
        deg_p = wp.zeros(len(projected), dtype=wp.vec2i, device=d.device)
        wp.launch(
            K.fill_nan_pieces,
            len(projected),
            [
                arr(use_first[projected].astype(i32), wp.int32),
                arr(length[projected].astype(i32), wp.int32),
                poly,
                deg_p,
            ],
            device=d.device,
        )
        degenerate_h[projected] = deg_p.numpy()
    degenerate = arr(degenerate_h, wp.vec2i)
    if total:
        # Unwrap: integer period jumps per point, scanned over the whole buffer, differenced per piece.
        steps_u = wp.zeros(n_slots, dtype=wp.int32, device=d.device)
        steps_v = wp.zeros(n_slots, dtype=wp.int32, device=d.device)
        wp.launch(
            K.unwrap_steps,
            total,
            [point_use_d, use_first_d, use_face_d, d.faces, poly, steps_u, steps_v],
            device=d.device,
        )
        acc_u = wp.empty(n_slots, dtype=wp.int32, device=d.device)
        acc_v = wp.empty(n_slots, dtype=wp.int32, device=d.device)
        wp.utils.array_scan(steps_u, acc_u, inclusive=True)
        wp.utils.array_scan(steps_v, acc_v, inclusive=True)
        wp.launch(
            K.unwrap_apply, total, [point_use_d, use_first_d, use_face_d, d.faces, acc_u, acc_v, poly], device=d.device
        )
    # Placement of each piece (per face, sequential over its pieces), then the joins.
    shift = wp.zeros(max(len(uses), 1), dtype=wp.vec4d, device=d.device)
    if len(faces):
        face_uses = np.stack([np.searchsorted(use_face, faces, "left"), np.searchsorted(use_face, faces, "right")], 1)
        wp.launch(
            K.chain_pieces,
            len(faces),
            [
                arr(face_uses.astype(i32), wp.vec2i),
                arr(use_loop.astype(i32), wp.int32),
                use_first_d,
                use_len_d,
                arr(b.use_edge[uses].astype(i32), wp.int32),
                arr((mode == K.MODE_PROJECTED).astype(i32), wp.int32),
                degenerate,
                arr(faces.astype(i32), wp.int32),
                d.faces,
                poly,
                shift,
                wp.zeros(max(len(uses), 1), dtype=wp.float64, device=d.device),
            ],
            device=d.device,
        )
    if total:
        wp.launch(K.apply_shifts, total, [point_use_d, shift, poly], device=d.device)
    if len(gaps):
        wp.launch(K.join_pieces, len(gaps), [arr(gaps.astype(i32), wp.int32), poly], device=d.device)
    loop_open = wp.zeros(max(len(loops), 1), dtype=wp.int32, device=d.device)
    loop_box = wp.zeros(max(len(loops), 1), dtype=wp.vec4d, device=d.device)
    if len(loops):
        has_nan = np.zeros(len(loops), np.int32)
        if len(projected):
            has_nan[use_loop[projected]] = 1
        wp.launch(
            K.close_loops,
            len(loops),
            [
                arr(loop_face.astype(i32), wp.int32),
                arr(loop_points.astype(i32), wp.vec2i),
                arr(has_nan, wp.int32),
                d.faces,
                d.nurbs,
                poly,
                loop_open,
                loop_box,
            ],
            device=d.device,
        )
    return Loops(
        faces=faces,
        face_loop=face_loop,
        loop_face=loop_face,
        loop_points=loop_points,
        loop_open=loop_open.numpy()[: len(loops)].astype(bool),
        loop_box=loop_box.numpy()[: len(loops)],
        poly=poly,
        projected_uses=len(projected),
    )


@dataclass
class Trims:
    """Trim chords and slabs of the trimmed faces (host copies, per face in face order)."""

    trimmed: np.ndarray  # face ids with FLAG_TRIMMED
    swap: np.ndarray  # per face (F,)
    seg_range: np.ndarray  # (T, 2) per trimmed face: its kept chords [first, end) in ``segments``
    segments: np.ndarray  # (S, 4) kept chords of all faces with loops
    bulges: np.ndarray
    lo_scale: np.ndarray  # (T, 2)
    slab_start: np.ndarray  # (T, num_slabs + 1), per face from 0
    members: np.ndarray  # chord index within its face, per trimmed face's slabs in order
    member_range: np.ndarray  # (T, 2)
    verticals: np.ndarray  # (V, 4): global face, a, lowest c, highest c (trimmed faces only)
    kept_seg: object = None  # the kept chords on the device (wp.array vec4d, as ``segments``)
    kept_bulge: object = None


def _scan(wp, values, device, inclusive=True):
    out = wp.empty(len(values), dtype=values.dtype, device=device)
    wp.utils.array_scan(values, out, inclusive=inclusive)
    return out


def trims(b: Batch, d: Device, loops: Loops, periods: np.ndarray, num_slabs: int = 128) -> Trims:
    """loader._build_trim and _trims_range of every face with loops, all prims at once."""
    wp, K, arr = d.wp, d.K, d.arr
    i32 = np.int32
    nf = len(b.face_kind)
    lf = loops.loop_face
    box = loops.loop_box
    pu, pv = periods[lf, 0], periods[lf, 1]
    is_open = loops.loop_open
    wide_v = is_open & (pv != 0) & (box[:, 3] - box[:, 2] > 0.5 * pv)
    wide_u = is_open & (pu != 0) & (box[:, 1] - box[:, 0] > 0.5 * pu)
    open_in_v = np.bincount(lf, weights=wide_v, minlength=nf) > 0
    open_in_u = np.bincount(lf, weights=wide_u, minlength=nf) > 0
    swap = open_in_v & ~open_in_u
    # Polys: per face its closed loops, then its open ones (each in loop order).
    order = np.lexsort((np.arange(len(lf)), is_open, lf))
    poly_first = loops.loop_points[order, 0]
    poly_len = loops.loop_points[order, 1]
    poly_closed = ~is_open[order]
    poly_face = lf[order]
    per_copy = np.where(poly_closed, (poly_len + 1) // 2, (poly_len - 1) // 2)
    copies = np.where(periods[poly_face, 0] != 0, 3, 1) * np.where(periods[poly_face, 1] != 0, 3, 1)
    poly_chords = _offsets(per_copy * copies)
    total = int(poly_chords[-1])
    rng = b.face_range
    lo_hi = np.where(swap[:, None], rng[:, 2:4], rng[:, 0:2])
    n_polys = len(poly_first)
    pc_d = arr(poly_chords.astype(i32), wp.int32)
    poly_face_d = arr(poly_face.astype(i32), wp.int32)
    swap_d = arr(swap.astype(i32), wp.int32)
    lo_hi_d = arr(lo_hi, wp.vec2d)
    seg = wp.empty(max(total, 1), dtype=wp.vec4d, device=d.device)
    bulge = wp.empty(max(total, 1), dtype=wp.float64, device=d.device)
    span = wp.empty(max(total, 1), dtype=wp.vec2d, device=d.device)
    state = wp.zeros(max(total, 1), dtype=wp.int32, device=d.device)
    if total:
        wp.launch(
            K.chords,
            total,
            [
                pc_d,
                n_polys,
                arr(np.maximum(per_copy, 1).astype(i32), wp.int32),
                arr(poly_first.astype(i32), wp.int32),
                arr(poly_len.astype(i32), wp.int32),
                arr(poly_closed.astype(i32), wp.int32),
                poly_face_d,
                d.faces.period,
                swap_d,
                lo_hi_d,
                loops.poly,
                seg,
                bulge,
                span,
                state,
            ],
            device=d.device,
        )
    flag = wp.empty(max(total, 1), dtype=wp.int32, device=d.device)
    wp.launch(K.flag_state, max(total, 1), [state, 1, flag], device=d.device)
    keep_scan = _scan(wp, flag, d.device)
    wp.launch(K.flag_state, max(total, 1), [state, 2, flag], device=d.device)
    vert_scan = _scan(wp, flag, d.device)
    n_kept = int(keep_scan.numpy()[-1]) if total else 0
    n_vert = int(vert_scan.numpy()[-1]) if total else 0
    kept_seg = wp.empty(max(n_kept, 1), dtype=wp.vec4d, device=d.device)
    kept_bulge = wp.empty(max(n_kept, 1), dtype=wp.float64, device=d.device)
    kept_span = wp.empty(max(n_kept, 1), dtype=wp.vec2d, device=d.device)
    kept_face = wp.empty(max(n_kept, 1), dtype=wp.int32, device=d.device)
    vertical = wp.empty(max(n_vert, 1), dtype=wp.vec4d, device=d.device)
    if total:
        wp.launch(
            K.compact_chords,
            total,
            [
                state,
                keep_scan,
                vert_scan,
                pc_d,
                n_polys,
                poly_face_d,
                seg,
                bulge,
                span,
                kept_seg,
                kept_bulge,
                kept_span,
                kept_face,
                vertical,
            ],
            device=d.device,
        )
    off_side = wp.zeros(max(nf, 1), dtype=wp.int32, device=d.device)
    if n_kept:
        wp.launch(
            K.range_test, n_kept, [kept_seg, kept_bulge, kept_face, swap_d, d.faces.rng, off_side], device=d.device
        )
    # Kept chords per face: the keep scan at each face's first and end chord.
    faces = loops.faces
    face_first_poly = np.searchsorted(poly_face, faces, "left")
    face_end_poly = np.searchsorted(poly_face, faces, "right")
    bounds = np.concatenate([poly_chords[face_first_poly], poly_chords[face_end_poly]]).astype(i32)
    gathered = wp.empty(max(len(bounds), 1), dtype=wp.int32, device=d.device)
    if len(bounds):
        wp.launch(K.gather_int, len(bounds), [keep_scan, arr(bounds, wp.int32), gathered], device=d.device)
    g = gathered.numpy()[: len(bounds)]
    kept_first, kept_end = g[: len(faces)], g[len(faces) :]
    count = kept_end - kept_first
    off = off_side.numpy()[faces] if len(faces) else np.zeros(0, i32)
    is_trimmed = (count > 0) & (off != 0)
    trimmed = faces[is_trimmed]
    rank = np.full(nf, -1, np.int64)
    rank[trimmed] = np.arange(len(trimmed))
    rank_d = arr(rank.astype(i32), wp.int32)
    first_slab = wp.empty(max(n_kept, 1), dtype=wp.int32, device=d.device)
    reps = wp.zeros(max(n_kept, 1), dtype=wp.int32, device=d.device)
    if n_kept:
        wp.launch(
            K.slab_reps, n_kept, [kept_span, kept_face, lo_hi_d, rank_d, num_slabs, first_slab, reps], device=d.device
        )
    rep_incl = _scan(wp, reps, d.device)
    n_pairs = int(rep_incl.numpy()[-1]) if n_kept else 0
    rep_scan = arr(np.concatenate([[0], rep_incl.numpy()[:n_kept]]).astype(i32), wp.int32)
    keys = wp.empty(max(2 * n_pairs, 2), dtype=wp.int32, device=d.device)
    values = wp.empty(max(2 * n_pairs, 2), dtype=wp.int32, device=d.device)
    histogram = wp.zeros(max(len(trimmed) * num_slabs, 1), dtype=wp.int32, device=d.device)
    if n_pairs:
        wp.launch(
            K.slab_pairs,
            n_pairs,
            [rep_scan, n_kept, first_slab, kept_face, rank_d, num_slabs, keys, values, histogram],
            device=d.device,
        )
        wp.utils.radix_sort_pairs(keys, values, n_pairs)
    hist = histogram.numpy()[: len(trimmed) * num_slabs].reshape(len(trimmed), num_slabs)
    slab_start = np.concatenate([np.zeros((len(trimmed), 1), np.int64), np.cumsum(hist, axis=1)], 1)
    member_end = np.cumsum(slab_start[:, -1])
    member_range = np.stack([member_end - slab_start[:, -1], member_end], 1)
    chord = values.numpy()[:n_pairs].astype(np.int64)
    member_face_first = np.repeat(kept_first[is_trimmed], slab_start[:, -1])
    members = chord - member_face_first
    lo = lo_hi[trimmed, 0]
    width = np.maximum(lo_hi[trimmed, 1] - lo, 1e-12)
    verts = vertical.numpy()[:n_vert]
    verts = verts[rank[verts[:, 0].astype(np.int64)] >= 0] if len(verts) else np.zeros((0, 4))
    return Trims(
        trimmed=trimmed,
        swap=swap,
        seg_range=np.stack([kept_first[is_trimmed], kept_end[is_trimmed]], 1),
        segments=kept_seg.numpy()[:n_kept],
        bulges=kept_bulge.numpy()[:n_kept],
        lo_scale=np.stack([lo, num_slabs / width], 1),
        slab_start=slab_start,
        members=members,
        member_range=member_range,
        verticals=verts,
        kept_seg=kept_seg,
        kept_bulge=kept_bulge,
    )


@dataclass
class Patches:
    """The NURBS faces' primitives, in face order (host)."""

    face: np.ndarray
    rect: np.ndarray
    degree: np.ndarray
    bounds: np.ndarray  # (N, 6)
    tol: np.ndarray
    cv_first: np.ndarray
    cvs: np.ndarray  # (C, 4) homogeneous
    culled: np.ndarray  # per face (F,)


def patches(b: Batch, d: Device, periods: np.ndarray, tr: Trims, flat_tol: float = 2e-3, max_depth: int = 6) -> Patches:
    """bezier_subpatches, split_elongated, the range and trim culls, to_bicubic and the records of
    every NURBS face, all prims at once: subdivision level by level, leaves sorted back into the
    reference's depth-first order."""
    wp, K, arr = d.wp, d.K, d.arr
    i32 = np.int32
    nf = len(b.face_kind)
    faces = np.flatnonzero(b.face_kind == NURBS)
    span_surface, span_knots, span_face = [], [], []
    for f in faces:
        s_ = b.face_nurbs[f]
        ku, kv = b.ns_order[s_]
        nu, nv = b.ns_count[s_]
        uk = b.ns_uknots[b.ns_uknot[s_] : b.ns_uknot[s_ + 1]]
        vk = b.ns_vknots[b.ns_vknot[s_] : b.ns_vknot[s_ + 1]]
        su = np.flatnonzero(uk[ku - 1 : nu] < uk[ku : nu + 1]) + ku - 1
        sv = np.flatnonzero(vk[kv - 1 : nv] < vk[kv : nv + 1]) + kv - 1
        grid = np.stack(np.meshgrid(su, sv, indexing="ij"), -1).reshape(-1, 2)
        span_knots.append(grid)
        span_surface.append(np.full(len(grid), s_))
        span_face.append(np.full(len(grid), f))
    empty = Patches(
        np.zeros(0, np.int64),
        np.zeros((0, 4)),
        np.zeros((0, 2), np.int64),
        np.zeros((0, 6)),
        np.zeros(0),
        np.zeros(0, np.int64),
        np.zeros((0, 4)),
        np.zeros(nf, np.int64),
    )
    if not faces.size:
        return empty
    span_knots = np.concatenate(span_knots)
    span_surface = np.concatenate(span_surface)
    span_face = np.concatenate(span_face)
    n_spans = len(span_face)
    if not n_spans:
        return empty
    span_face_d = arr(span_face.astype(i32), wp.int32)
    span_prim_d = arr(b.face_prim[span_face].astype(i32), wp.int32)
    tol_d = arr(flat_tol * b.diag, wp.float64)

    def nodes(n):
        x = K.Nodes()
        x.nets = wp.empty(max(n, 1) * K.NET, dtype=wp.vec4d, device=d.device)
        x.span = wp.empty(max(n, 1), dtype=wp.int32, device=d.device)
        x.rect = wp.empty(max(n, 1), dtype=wp.vec4d, device=d.device)
        x.size = wp.empty(max(n, 1), dtype=wp.vec2i, device=d.device)
        x.key = wp.empty(max(n, 1), dtype=wp.int32, device=d.device)
        x.depth = wp.empty(max(n, 1), dtype=wp.int32, device=d.device)
        return x

    level = nodes(n_spans)
    wp.launch(
        K.root_nets,
        n_spans,
        [arr(span_surface.astype(i32), wp.int32), arr(span_knots.astype(i32), wp.vec2i), d.nurbs, level],
        device=d.device,
    )
    levels = []  # (nodes, count, split flags, leaf scan, leaves)
    count = n_spans
    while count:
        split = wp.empty(count, dtype=wp.int32, device=d.device)
        axis = wp.empty(count, dtype=wp.int32, device=d.device)
        wp.launch(K.decide_nodes, count, [level, tol_d, span_prim_d, max_depth, split, axis], device=d.device)
        split_scan = _scan(wp, split, d.device)
        n_split = int(split_scan.numpy()[-1])
        leaf = wp.empty(count, dtype=wp.int32, device=d.device)
        wp.launch(K.flag_state, count, [split, 0, leaf], device=d.device)
        leaf_scan = _scan(wp, leaf, d.device)
        levels.append((level, count, split, leaf_scan, count - n_split))
        if not n_split:
            break
        child = nodes(2 * n_split)
        wp.launch(K.split_nodes, count, [level, split, split_scan, axis, max_depth, child], device=d.device)
        level, count = child, 2 * n_split
    n_leaves = sum(lv[4] for lv in levels)
    leaves = nodes(n_leaves)
    sort_key = wp.empty(2 * max(n_leaves, 1), dtype=wp.int64, device=d.device)
    sort_value = wp.empty(2 * max(n_leaves, 1), dtype=wp.int32, device=d.device)
    base = 0
    for lv, cnt, split, leaf_scan, n_leaf in levels:
        if n_leaf:
            wp.launch(
                K.collect_leaves,
                cnt,
                [lv, split, leaf_scan, base, max_depth, leaves, sort_key, sort_value],
                device=d.device,
            )
        base += n_leaf
    wp.utils.radix_sort_pairs(sort_key, sort_value, n_leaves)
    trimmed = np.zeros(nf, np.int32)
    trimmed[tr.trimmed] = 1
    halv = wp.empty(max(n_leaves, 1), dtype=wp.int32, device=d.device)
    pieces = wp.empty(max(n_leaves, 1), dtype=wp.int32, device=d.device)
    wp.launch(
        K.leaf_halvings,
        n_leaves,
        [
            leaves,
            sort_value,
            span_face_d,
            arr(trimmed, wp.int32),
            float(MAX_TRIMMED_ASPECT),
            int(ELONGATED_SPLITS),
            pieces,
            halv,
        ],
        device=d.device,
    )
    piece_incl = _scan(wp, pieces, d.device)
    n_pieces = int(piece_incl.numpy()[n_leaves - 1])
    piece_scan = arr(np.concatenate([[0], piece_incl.numpy()[:n_leaves]]).astype(i32), wp.int32)
    # Trim culls: NURBS trimmed, non-periodic faces, against their kept chords.
    cull = np.zeros((nf, 2), np.int32)
    rank = {int(f): k for k, f in enumerate(tr.trimmed)}
    for f in faces:
        k = rank.get(int(f))
        if k is not None and not np.any(periods[f]):
            cull[f] = tr.seg_range[k]
    keep = wp.empty(max(n_pieces, 1), dtype=wp.int32, device=d.device)
    cv_count = wp.empty(max(n_pieces, 1), dtype=wp.int32, device=d.device)
    culled = wp.zeros(max(nf, 1), dtype=wp.int32, device=d.device)
    error = wp.zeros(1, dtype=wp.int32, device=d.device)
    dummy = wp.empty(1, dtype=wp.int32, device=d.device)
    common = [
        leaves,
        sort_value,
        piece_scan,
        n_leaves,
        halv,
        span_face_d,
        span_prim_d,
        d.faces.rng,
        arr(cull, wp.vec2i),
        arr(tr.swap.astype(i32), wp.int32),
        tr.kept_seg,
        tr.kept_bulge,
        arr(b.diag, wp.float64),
    ]
    out_face = wp.empty(1, dtype=wp.int32, device=d.device)
    out_rect = wp.empty(1, dtype=wp.vec4d, device=d.device)
    out_degree = wp.empty(1, dtype=wp.vec2i, device=d.device)
    out_bounds = wp.empty(1, dtype=wp.vec3d, device=d.device)
    out_tol = wp.empty(1, dtype=wp.float64, device=d.device)
    out_cv = wp.empty(1, dtype=wp.vec4d, device=d.device)
    if n_pieces:
        wp.launch(
            K.emit_pieces,
            n_pieces,
            [
                *common,
                0,
                keep,
                cv_count,
                dummy,
                dummy,
                out_face,
                out_rect,
                out_degree,
                out_bounds,
                out_tol,
                out_cv,
                culled,
                error,
            ],
            device=d.device,
        )
    keep_scan = _scan(wp, keep, d.device)
    cv_scan = _scan(wp, cv_count, d.device)
    n_out = int(keep_scan.numpy()[-1]) if n_pieces else 0
    n_cv = int(cv_scan.numpy()[-1]) if n_pieces else 0
    out_face = wp.empty(max(n_out, 1), dtype=wp.int32, device=d.device)
    out_rect = wp.empty(max(n_out, 1), dtype=wp.vec4d, device=d.device)
    out_degree = wp.empty(max(n_out, 1), dtype=wp.vec2i, device=d.device)
    out_bounds = wp.empty(max(2 * n_out, 1), dtype=wp.vec3d, device=d.device)
    out_tol = wp.empty(max(n_out, 1), dtype=wp.float64, device=d.device)
    out_cv = wp.empty(max(n_cv, 1), dtype=wp.vec4d, device=d.device)
    if n_pieces:
        wp.launch(
            K.emit_pieces,
            n_pieces,
            [
                *common,
                1,
                keep,
                cv_count,
                keep_scan,
                cv_scan,
                out_face,
                out_rect,
                out_degree,
                out_bounds,
                out_tol,
                out_cv,
                wp.zeros(max(nf, 1), dtype=wp.int32, device=d.device),
                error,
            ],
            device=d.device,
        )
    if error.numpy()[0]:
        raise ValueError("non-positive NURBS weights break the convex-hull bounds")
    degree = out_degree.numpy()[:n_out].astype(np.int64)
    sizes = (degree[:, 0] + 1) * (degree[:, 1] + 1)
    return Patches(
        face=out_face.numpy()[:n_out].astype(np.int64),
        rect=out_rect.numpy()[:n_out],
        degree=degree,
        bounds=out_bounds.numpy()[: 2 * n_out].reshape(n_out, 6),
        tol=out_tol.numpy()[:n_out],
        cv_first=np.cumsum(sizes) - sizes,
        cvs=out_cv.numpy()[:n_cv],
        culled=culled.numpy()[:nf].astype(np.int64),
    )


def plane_bounds(b: Batch, d: Device, loops: Loops, tr: Trims, lo: np.ndarray, hi: np.ndarray) -> None:
    """Trimmed planes' boxes from their trim loops (in place in ``lo``, ``hi``)."""
    wp, K, arr = d.wp, d.K, d.arr
    planes = tr.trimmed[b.face_kind[tr.trimmed] == PLANE]
    if not len(planes):
        return
    k = np.searchsorted(loops.faces, planes)
    face_loops = np.stack([loops.face_loop[k], loops.face_loop[k + 1]], 1)
    rank = np.searchsorted(tr.trimmed, planes)
    lo_d = arr(lo[planes], wp.vec3d)
    hi_d = arr(hi[planes], wp.vec3d)
    wp.launch(
        K.plane_outlines,
        len(planes),
        [
            arr(planes.astype(np.int32), wp.int32),
            arr(face_loops.astype(np.int32), wp.vec2i),
            arr(loops.loop_points.astype(np.int32), wp.vec2i),
            loops.poly,
            arr(tr.seg_range[rank].astype(np.int32), wp.vec2i),
            tr.kept_bulge,
            d.faces,
            lo_d,
            hi_d,
        ],
        device=d.device,
    )
    lo[planes], hi[planes] = lo_d.numpy(), hi_d.numpy()


def assemble(b: Batch, periods, lo, hi, loops: Loops, tr: Trims, pt: Patches, num_slabs: int = 128) -> list:
    """One BrepPrim per prim (object space) from the batch-wide results."""
    nf = len(b.face_kind)
    flags = b.face_flags.astype(np.int32).copy()
    flags[tr.trimmed] |= FLAG_TRIMMED
    flags[tr.trimmed[tr.swap[tr.trimmed]]] |= FLAG_SWAP
    rank = np.full(nf, -1, np.int64)
    rank[tr.trimmed] = np.arange(len(tr.trimmed))
    seg_count = tr.seg_range[:, 1] - tr.seg_range[:, 0]
    member_count = tr.member_range[:, 1] - tr.member_range[:, 0]
    # Primitive records: per face, an analytic face's one or a NURBS face's patches, in face order.
    analytic = np.flatnonzero(b.face_kind != NURBS)
    rec_face = np.concatenate([analytic, pt.face])
    rec_sub = np.concatenate([np.zeros(len(analytic), np.int64), np.arange(len(pt.face))])
    order = np.lexsort((rec_sub, rec_face))
    na = len(analytic)
    out = []
    v_face = tr.verticals[:, 0].astype(np.int64) if len(tr.verticals) else np.zeros(0, np.int64)
    # Edge uses with a pcurve, per prim (each loop's uses lie in its face's prim).
    use_face = np.repeat(np.repeat(np.arange(nf), np.diff(b.face_loops)), np.diff(b.loop_uses))
    pc_uses = np.bincount(b.face_prim[use_face], weights=b.use_pcurve >= 0, minlength=len(b.paths)).astype(np.int64)
    rec_prim = b.face_prim[rec_face[order]]
    rec_bounds_prim = np.searchsorted(rec_prim, np.arange(len(b.paths) + 1))
    for i, path in enumerate(b.paths):
        f0, f1 = b.prim_faces[i], b.prim_faces[i + 1]
        faces = np.arange(f0, f1)
        tf = faces[rank[faces] >= 0]
        tk = rank[tf]
        face_slab = np.zeros((f1 - f0, 2), np.int32)
        face_slab[tf - f0] = np.stack([np.arange(len(tf)) * num_slabs, np.full(len(tf), num_slabs)], 1)
        face_slab_map = np.zeros((f1 - f0, 2))
        face_slab_map[tf - f0] = tr.lo_scale[tk]
        seg_base = np.cumsum(seg_count[tk]) - seg_count[tk]
        mem_base = np.cumsum(member_count[tk]) - member_count[tk]
        segs = [tr.segments[a:e] for a, e in tr.seg_range[tk]]
        bul = [tr.bulges[a:e] for a, e in tr.seg_range[tk]]
        mem = [tr.members[a:e] + sb for (a, e), sb in zip(tr.member_range[tk], seg_base, strict=True)]
        starts = [tr.slab_start[k, 1:] + mb for k, mb in zip(tk, mem_base, strict=True)]
        verts = tr.verticals[(v_face >= f0) & (v_face < f1)].copy()
        verts[:, 0] -= f0
        sel = order[rec_bounds_prim[i] : rec_bounds_prim[i + 1]]
        is_patch = sel >= na
        pk = sel[is_patch] - na
        kinds = np.where(is_patch, NURBS, b.face_kind[rec_face[sel]])
        bounds = np.zeros((len(sel), 6))
        uv = np.zeros((len(sel), 4))
        degree = np.zeros((len(sel), 2), np.int64)
        tol = np.zeros(len(sel))
        prim_cv = np.zeros(len(sel), np.int64)
        af = rec_face[sel[~is_patch]]
        bounds[~is_patch] = np.concatenate([lo[af], hi[af]], 1)
        uv[~is_patch] = b.face_range[af]
        bounds[is_patch] = pt.bounds[pk]
        uv[is_patch] = pt.rect[pk]
        degree[is_patch] = pt.degree[pk]
        tol[is_patch] = pt.tol[pk]
        sizes = (pt.degree[pk, 0] + 1) * (pt.degree[pk, 1] + 1)
        prim_cv[is_patch] = np.cumsum(sizes) - sizes
        cvs = (
            np.concatenate([pt.cvs[a : a + n] for a, n in zip(pt.cv_first[pk], sizes, strict=True)])
            if len(pk)
            else np.zeros((0, 4))
        )
        kinds_list = b.face_kind[f0:f1].tolist()
        stats = {
            "faces": int(f1 - f0),
            "primitives": int(len(sel)),
            "nurbs_subpatches": int(is_patch.sum()),
            "culled_nurbs_subpatches": int(pt.culled[f0:f1].sum()),
            "trim_segments": int(seg_count[tk].sum()),
            "face_kinds": {KIND_NAMES[k]: kinds_list.count(k) for k in set(kinds_list)},
            "pcurve_edgeuses": int(pc_uses[i]),
            "owned": (0, int(f1 - f0)),
        }
        out.append(
            BrepPrim(
                path=path,
                world=np.eye(4),
                face_kind=b.face_kind[f0:f1].astype(np.int32),
                face_origin=b.face_origin[f0:f1],
                face_x=b.face_x[f0:f1],
                face_y=b.face_y[f0:f1],
                face_axis=b.face_axis[f0:f1],
                face_params=b.face_params[f0:f1],
                face_range=b.face_range[f0:f1],
                face_period=periods[f0:f1],
                face_flags=flags[f0:f1],
                face_slab=face_slab,
                face_slab_map=face_slab_map,
                slab_start=np.concatenate([[0], *starts]).astype(np.int32) if starts else np.zeros(1, np.int32),
                slab_segments=np.concatenate(mem).astype(np.int32) if mem else np.zeros(0, np.int32),
                segments=(np.concatenate(segs) if segs else np.zeros((0, 4))).astype(np.float32),
                segment_bulge=(np.concatenate(bul) if bul else np.zeros(0)).astype(np.float32),
                trim_verticals=verts,
                prim_kind=kinds.astype(np.int32),
                prim_face=(rec_face[sel] - f0).astype(np.int32),
                prim_bounds=bounds,
                prim_cv=prim_cv.astype(np.int32),
                prim_degree=degree.astype(np.int32).reshape(-1, 2),
                prim_uv=uv,
                prim_tol=tol,
                cvs=cvs,
                stats=stats,
            )
        )
    return out


def _load(
    snapshots: list,
    device=None,
    *,
    flat_tol: float = 2e-3,
    max_depth: int = 6,
    num_slabs: int = 128,
    samples_per_span: int = 6,
) -> list:
    """BrepPrims (object space) of snapshotted BrepArray prims, every stage on ``device``.

    ``flat_tol`` (relative to each prim's extent) bounds how far NURBS sub-patch control points may
    deviate from flat; ``num_slabs`` buckets each face's trim chords; trim curves are sampled with
    ``samples_per_span`` points per knot span and degree."""
    import warp as wp  # noqa: PLC0415

    device = wp.get_device(device)
    b = parse(snapshots)
    if not len(b.face_kind):
        return assemble(b, np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0, 3)), None, None, None)
    d = Device(b, device)
    periods, lo, hi = face_periods_and_bounds(b, d)
    loops = trim_loops(b, d, periods, samples_per_span)
    tr = trims(b, d, loops, periods, num_slabs)
    plane_bounds(b, d, loops, tr, lo, hi)
    pt = patches(b, d, periods, tr, flat_tol, max_depth)
    return assemble(b, periods, lo, hi, loops, tr, pt, num_slabs)


def load_brep_prims(prims, *, device=None, **options) -> list[BrepPrim]:
    """Load BrepArray prims (in object space), all at once on ``device`` (default: Warp's)
    (``options``: flat_tol, max_depth, num_slabs, samples_per_span; see _load)."""
    return _load([PrimSnapshot(prim) for prim in prims], device, **options)


def load_brep_prim(prim, world: np.ndarray, **options) -> BrepPrim:
    """Load one BrepArray prim (see load_brep_prims) placed by ``world`` (4x4, column vectors)."""
    import dataclasses  # noqa: PLC0415

    (loaded,) = load_brep_prims([prim], **options)
    return dataclasses.replace(loaded, world=np.asarray(world, dtype=np.float64))


def evaluate_faces(prim, faces, uv, device=None) -> np.ndarray:
    """Surface points of BrepArray ``prim``'s faces ``faces`` (N,) at parameters ``uv`` (N, 2): (N, 3),
    object space, as the loader evaluates them."""
    import warp as wp  # noqa: PLC0415

    device = wp.get_device(device)
    b = parse([PrimSnapshot(prim)])
    d = Device(b, device)
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    out = wp.empty(max(len(uv), 1), dtype=wp.vec3d, device=device)
    if len(uv):
        wp.launch(
            d.K.evaluate_faces,
            len(uv),
            [d.faces, d.nurbs, d.arr(np.asarray(faces, np.int32), wp.int32), d.arr(uv, wp.vec2d), out],
            device=device,
        )
    return out.numpy()[: len(uv)]


def load_stage(path: str, **options) -> list[BrepPrim]:
    """Load every ``BrepArray`` prim of a USD stage with its world transform.

    Instance proxies of one prototype share the loaded arrays (only ``world`` differs), so callers
    can build one acceleration structure per prototype: group placements by ``prim.face_kind``.
    """
    import dataclasses  # noqa: PLC0415

    from pxr import Usd, UsdGeom  # noqa: PLC0415

    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    predicate = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)
    unique: dict[str, int] = {}
    sources, placements = [], []
    for prim in stage.Traverse(predicate):
        if prim.GetTypeName() != "BrepArray":
            continue
        local, reset = local_transform(prim)
        parent = np.array(cache.GetLocalToWorldTransform(prim.GetParent()), dtype=np.float64).T
        world = local if reset else parent @ local
        key = str(prim.GetPrimInPrototype().GetPath()) if prim.IsInstanceProxy() else str(prim.GetPath())
        if key not in unique:
            unique[key] = len(sources)
            sources.append(prim)
        placements.append((unique[key], world, str(prim.GetPath())))
    loaded = load_brep_prims(sources, **options)
    return [dataclasses.replace(loaded[i], world=world, path=path) for i, world, path in placements]
