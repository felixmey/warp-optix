# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental BRep (OpenUSD ``BrepArray``) support: loader and path tracer integration."""

import math

import numpy as np
import pytest
import warp as wp

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402
from warp_optix._src.brep import loader  # noqa: E402

pytestmark = pytest.mark.usd


def _write_sphere_brep(path, radius=1.0, trimmed=False, emissive=False, translate=None):
    """A one-face solid: a full sphere, optionally trimmed to its upper half by a seam/pole loop.

    Written attribute by attribute, as the schema plugin is not needed to read or render it.
    """
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = stage.DefinePrim("/Ball", "BrepArray")
    if translate is not None:
        op = prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3)
        op.Set(Gf.Vec3d(*translate))
        prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).Set(
            ["xformOp:translate"]
        )

    def attr(name, type_name, value):
        prim.CreateAttribute(name, type_name, custom=False, variability=Sdf.VariabilityUniform).Set(value)

    t = Sdf.ValueTypeNames
    attr("brep:extent", t.Double3Array, [Gf.Vec3d(-radius), Gf.Vec3d(radius)])
    attr("brep:regionCount", t.UIntArray, [2])
    attr("region:type", t.TokenArray, ["voidRegion", "solidRegion"])
    attr("region:shellCount", t.UIntArray, [1, 1])
    attr("shell:faceuseCount", t.UIntArray, [1, 1])
    attr("faceuse:faceIndex", t.UIntArray, [0, 0])
    # The void side of the face is its normal side: the surface normal points out of the solid.
    attr("faceuse:orientationType", t.TokenArray, ["same", "opposite"])
    attr("face:surfaceType", t.TokenArray, ["BrepSurfaceSphereAPI"])
    attr("face:range", t.Double2Array, [Gf.Vec2d(0.0, -math.pi / 2), Gf.Vec2d(2 * math.pi, math.pi / 2)])
    attr("brep:surface:sphere:center", t.Point3dArray, [Gf.Vec3d(0.0)])
    attr("brep:surface:sphere:axis", t.Vector3dArray, [Gf.Vec3d(0.0, 1.0, 0.0)])
    attr("brep:surface:sphere:refDirection", t.Vector3dArray, [Gf.Vec3d(1.0, 0.0, 0.0)])
    attr("brep:surface:sphere:radius", t.DoubleArray, [radius])
    if not trimmed:
        attr("face:trimType", t.TokenArray, ["rectangular"])
        attr("face:loopCount", t.UIntArray, [0])
    else:
        # Upper hemisphere: the equator circle, then the seam up to the pole and back down.
        attr("face:trimType", t.TokenArray, ["general"])
        attr("face:loopCount", t.UIntArray, [1])
        attr("loop:edgeuseCount", t.UIntArray, [3])
        attr("edgeuse:edgeIndex", t.UIntArray, [0, 1, 1])
        attr("edgeuse:orientationType", t.TokenArray, ["same", "same", "opposite"])
        attr("edge:curveType", t.TokenArray, ["BrepCurve3dCircleAPI", "BrepCurve3dLineAPI"])
        attr("edge:range", t.DoubleArray, [0.0, 2 * math.pi, 0.0, radius])
        attr("brep:edge3dCircle:curve3d:circle:center", t.Point3dArray, [Gf.Vec3d(0.0)])
        attr("brep:edge3dCircle:curve3d:circle:axis", t.Vector3dArray, [Gf.Vec3d(0.0, 1.0, 0.0)])
        attr("brep:edge3dCircle:curve3d:circle:refDirection", t.Vector3dArray, [Gf.Vec3d(1.0, 0.0, 0.0)])
        attr("brep:edge3dCircle:curve3d:circle:radius", t.DoubleArray, [radius])
        # The seam is not a straight line on the sphere; a quarter circle in the xy plane is.
        attr("edge:curveType", t.TokenArray, ["BrepCurve3dCircleAPI", "BrepCurve3dCircleAPI"])
        attr("edge:range", t.DoubleArray, [0.0, 2 * math.pi, 0.0, math.pi / 2])
        attr("brep:edge3dCircle:curve3d:circle:center", t.Point3dArray, [Gf.Vec3d(0.0)] * 2)
        attr("brep:edge3dCircle:curve3d:circle:axis", t.Vector3dArray, [Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1)])
        attr("brep:edge3dCircle:curve3d:circle:refDirection", t.Vector3dArray, [Gf.Vec3d(1, 0, 0), Gf.Vec3d(1, 0, 0)])
        attr("brep:edge3dCircle:curve3d:circle:radius", t.DoubleArray, [radius, radius])
    if emissive:
        material = UsdShade.Material.Define(stage, "/Looks/Glow")
        shader = UsdShade.Shader.Define(stage, "/Looks/Glow/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    stage.GetRootLayer().Save()
    return stage


def _inside(prim, face, u, v):
    """The device trim test (range check plus crossing count), evaluated on the host."""
    umin, umax, vmin, vmax = prim.face_range[face]
    pu, pv = prim.face_period[face]
    if pu:
        u = umin + np.mod(u - umin, pu)
    if not (umin <= u <= umax and vmin <= v <= vmax):
        return False
    if not prim.face_flags[face] & loader.FLAG_TRIMMED:
        return True
    a, b = (v, u) if prim.face_flags[face] & loader.FLAG_SWAP else (u, v)
    base, count = prim.face_slab[face]
    lo, scale = prim.face_slab_map[face]
    slab = base + int(np.clip(np.floor((a - lo) * scale), 0, count - 1))
    members = prim.slab_segments[prim.slab_start[slab] : prim.slab_start[slab + 1]]
    segs, bulge = prim.segments[members], prim.segment_bulge[members]
    straddle = segs[(segs[:, 0] <= a) != (segs[:, 2] <= a)]
    t = (a - straddle[:, 0]) / (straddle[:, 2] - straddle[:, 0])
    count = np.count_nonzero(straddle[:, 1] + t * (straddle[:, 3] - straddle[:, 1]) > b)
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    length2 = np.maximum(dx * dx + dy * dy, 1e-300)
    along = ((a - segs[:, 0]) * dx + (b - segs[:, 1]) * dy) / length2
    side = ((b - segs[:, 1]) * dx - (a - segs[:, 0]) * dy) / np.sqrt(length2)
    arc = 4.0 * bulge * along * (1.0 - along)
    flips = (
        (bulge != 0)
        & (along > 0)
        & (along < 1)
        & (((bulge > 0) & (side > 0) & (side < arc)) | ((bulge < 0) & (side < 0) & (side > arc)))
    )
    return (count + np.count_nonzero(flips)) % 2 == 1


def test_loader_reads_surfaces_orientation_and_seam_trims(tmp_path):
    stage = _write_sphere_brep(tmp_path / "half.usda", radius=2.0, trimmed=True)
    prim = loader.load_brep_prim(stage.GetPrimAtPath("/Ball"), np.eye(4))

    assert list(prim.face_kind) == [loader.SPHERE]
    surface = prim.surfaces[0]
    np.testing.assert_allclose(surface.evaluate(np.array([0.0]), np.array([0.0])), [[2.0, 0.0, 0.0]], atol=1e-12)
    # Outward normal: the solid region's faceuse is "opposite", so the normal is not flipped.
    assert prim.face_flags[0] & loader.FLAG_SOLID
    assert not prim.face_flags[0] & loader.FLAG_FLIP
    # The loop runs along the equator and twice along the seam through the pole, with no UV
    # trim curves: projecting it must place the two seam uses a period apart and close the loop
    # through the pole, leaving exactly the upper hemisphere.
    for u in np.linspace(0.05, 2 * math.pi - 0.05, 9):
        assert _inside(prim, 0, u, 0.6)
        assert not _inside(prim, 0, u, -0.6)
    # The bounds cover the full sphere face range (conservatively padded).
    bounds = prim.prim_bounds[0]
    assert np.all(bounds[:3] <= -2.0) and np.all(bounds[3:] >= 2.0)
    assert np.all(bounds[:3] > -2.1) and np.all(bounds[3:] < 2.1)


def test_loader_flags_closed_solids(tmp_path):
    """A solid is closed when each edge of its faces' loops is used twice; a loopless sphere face
    closes up by itself. The half sphere's equator edge bounds only one face: an open "solid"."""
    whole = _write_sphere_brep(tmp_path / "whole.usda")
    half = _write_sphere_brep(tmp_path / "half.usda", trimmed=True)
    whole_prim = loader.load_brep_prim(whole.GetPrimAtPath("/Ball"), np.eye(4))
    half_prim = loader.load_brep_prim(half.GetPrimAtPath("/Ball"), np.eye(4))
    assert whole_prim.face_flags[0] & loader.FLAG_CLOSED
    assert half_prim.face_flags[0] & loader.FLAG_SOLID
    assert not half_prim.face_flags[0] & loader.FLAG_CLOSED


def test_brep_xform_ops_apply_without_the_schema_plugin():
    stage = Usd.Stage.CreateInMemory()
    xform = UsdGeom.Xform.Define(stage, "/X")
    xform.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(10.0, 20.0, 30.0))
    xform.AddScaleOp().Set(Gf.Vec3f(1.0, 2.0, 3.0))
    xform.AddTranslateOp(opSuffix="pivot").Set(Gf.Vec3d(0.5, 0.0, 0.0))
    xform.AddTranslateOp(opSuffix="pivot", isInverseOp=True)
    brep = stage.DefinePrim("/B", "BrepArray")
    for attribute in xform.GetPrim().GetAuthoredAttributes():
        brep.CreateAttribute(attribute.GetName(), attribute.GetTypeName()).Set(attribute.Get())
    assert not UsdGeom.Xformable(brep)  # unknown type without the plugin
    local, reset = loader.local_transform(brep)
    np.testing.assert_allclose(local, np.array(xform.GetLocalTransformation()).T, atol=1e-12)
    assert not reset


def _silhouette(api):
    """Coverage and horizontal centroid (in pixels) of the bright pixels."""
    for _ in range(4):
        api.render_frame()
    image = np.asarray(api.get_frame()[..., :3], dtype=np.float64)
    luminance = image.mean(axis=-1)
    mask = luminance > 0.5 * luminance.max()
    return float(mask.mean()), float(np.nonzero(mask)[1].mean())


@pytest.mark.gpu
@pytest.mark.render
def test_path_tracer_renders_brep_like_the_tessellated_sphere(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    # The BrepArray's own xformOp places it, as USD does once the schema is known.
    _write_sphere_brep(tmp_path / "ball.usda", emissive=True, translate=(0.6, 0.0, 0.0))

    def new_api():
        api = PathTracer(width=96, height=96, denoiser="none", enable_set=False, backface_culling=False)
        api.initialize()
        return api

    api = new_api()
    try:
        assert api.scene.load_from_usd(str(tmp_path / "ball.usda"))
        assert api.scene.brep_count == 1
        api.build_scene()
        api.set_environment_color((0.0, 0.0, 0.0))
        api.set_camera_look_at((0.0, 0.0, 4.0), (0.0, 0.0, 0.0))
        brep_coverage, brep_x = _silhouette(api)
    finally:
        api.close()

    api = new_api()
    try:
        glow = api.create_emissive_material((1.0, 1.0, 1.0), intensity=1.0)
        api.scene.add_sphere((0.6, 0.0, 0.0), 1.0, 256, glow)
        api.build_scene()
        api.set_environment_color((0.0, 0.0, 0.0))
        api.set_camera_look_at((0.0, 0.0, 4.0), (0.0, 0.0, 0.0))
        mesh_coverage, mesh_x = _silhouette(api)
    finally:
        api.close()

    assert brep_coverage > 0.05
    assert abs(brep_coverage - mesh_coverage) < 0.03 * mesh_coverage
    assert abs(brep_x - mesh_x) < 0.5  # pixels
    assert abs(brep_x - 48.0) > 5.0  # and the translation did move it off center


def _write_nurbs_dome(path):
    """One untrimmed bicubic NURBS face: a dome over [-1, 1]^2, emissive."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = stage.DefinePrim("/Dome", "BrepArray")
    t = Sdf.ValueTypeNames

    def attr(name, type_name, value):
        prim.CreateAttribute(name, type_name, custom=False, variability=Sdf.VariabilityUniform).Set(value)

    grid = np.linspace(-1.0, 1.0, 4)
    heights = np.array([[0.0, 0.3, 0.3, 0.0], [0.3, 1.2, 1.2, 0.3], [0.3, 1.2, 1.2, 0.3], [0.0, 0.3, 0.3, 0.0]])
    cvs = [Gf.Vec3d(float(grid[i]), float(heights[i, j]), float(grid[j])) for i in range(4) for j in range(4)]
    attr("brep:extent", t.Double3Array, [Gf.Vec3d(-1.0, 0.0, -1.0), Gf.Vec3d(1.0, 1.2, 1.0)])
    attr("brep:regionCount", t.UIntArray, [1])
    attr("region:type", t.TokenArray, ["voidRegion"])
    attr("region:shellCount", t.UIntArray, [1])
    attr("shell:faceuseCount", t.UIntArray, [2])
    attr("faceuse:faceIndex", t.UIntArray, [0, 0])
    attr("faceuse:orientationType", t.TokenArray, ["same", "opposite"])
    attr("face:surfaceType", t.TokenArray, ["BrepSurfaceNurbAPI"])
    attr("face:trimType", t.TokenArray, ["rectangular"])
    attr("face:loopCount", t.UIntArray, [0])
    attr("face:range", t.Double2Array, [Gf.Vec2d(0.0, 0.0), Gf.Vec2d(1.0, 1.0)])
    attr("brep:surface:nurb:controlVertices", t.Point3dArray, cvs)
    attr("brep:surface:nurb:weights", t.DoubleArray, [1.0] * 16)
    attr("brep:surface:nurb:uVertexCount", t.UIntArray, [4])
    attr("brep:surface:nurb:vVertexCount", t.UIntArray, [4])
    attr("brep:surface:nurb:uOrder", t.UIntArray, [4])
    attr("brep:surface:nurb:vOrder", t.UIntArray, [4])
    attr("brep:surface:nurb:uKnots", t.DoubleArray, [0.0] * 4 + [1.0] * 4)
    attr("brep:surface:nurb:vKnots", t.DoubleArray, [0.0] * 4 + [1.0] * 4)
    material = UsdShade.Material.Define(stage, "/Looks/Glow")
    shader = UsdShade.Shader.Define(stage, "/Looks/Glow/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    stage.GetRootLayer().Save()


def _bicubic(pw, s, t):
    """Reference: a bicubic rational Bezier patch, (4, 4, 4) homogeneous control points, at (s, t)."""

    def bernstein(x):
        y = 1.0 - x
        return np.stack([y**3, 3 * x * y**2, 3 * x**2 * y, x**3], axis=-1)

    h = np.einsum("ni,nj,ijk->nk", bernstein(s), bernstein(t), pw)
    return h[:, :3] / h[:, 3:]


def test_shell_proxies_enclose_bicubic_patches(tmp_path):
    from warp_optix._src.brep import proxy  # noqa: PLC0415

    _write_nurbs_dome(tmp_path / "dome.usda")
    (prim,) = loader.load_stage(str(tmp_path / "dome.usda"))
    shells = proxy.build_proxy(prim)
    assert len(shells.patches) == len(prim.prim_kind) > 0
    assert len(shells.indices) == len(shells.tri_prim) == len(shells.patches) * len(proxy.SHELL_TRIANGLES)
    m = proxy.GRID + 1
    layers = shells.points.reshape(len(shells.patches), 2, m, m, 3)  # outer, inner
    rng = np.random.default_rng(0)
    for k, p in enumerate(shells.patches):
        pw = prim.cvs[prim.prim_cv[p] : prim.prim_cv[p] + 16].reshape(4, 4, 4)
        outer, inner = layers[k, 0].astype(np.float64), layers[k, 1].astype(np.float64)
        # The surface lies between the layers: on the segment joining the layers' points at its
        # parameters (each layer interpolated like the shell's triangles; the layers are offset
        # asymmetrically, by the surface's deviation on each side).
        s, t = rng.uniform(0.0, 1.0, 200), rng.uniform(0.0, 1.0, 200)
        cells = proxy.GRID / (1.0 + 2.0 * proxy.MARGIN)
        gs, gt = (s + proxy.MARGIN) * cells, (t + proxy.MARGIN) * cells
        i, j = np.minimum(gs.astype(int), proxy.GRID - 1), np.minimum(gt.astype(int), proxy.GRID - 1)
        a, b = (gs - i)[:, None], (gt - j)[:, None]

        def linear(layer, i=i, j=j, a=a, b=b):
            p00, p10, p01, p11 = layer[i, j], layer[i + 1, j], layer[i, j + 1], layer[i + 1, j + 1]
            return np.where(a >= b, p00 + a * (p10 - p00) + b * (p11 - p10), p00 + b * (p01 - p00) + a * (p11 - p01))

        lo, hi = linear(inner), linear(outer)
        span = hi - lo
        along = ((_bicubic(pw, s, t) - lo) * span).sum(axis=1) / (span * span).sum(axis=1)
        assert along.min() > 0.0 and along.max() < 1.0


@pytest.mark.parametrize(
    ("kind", "params", "rect"),
    [
        # A 45 degree chamfer 0.025 tall on a radius of 5.5: the chords' sag across u, radial,
        # tilts against the cone's normal and slides the surface along it, further than the band is
        # wide. (Sizes from a bearing housing that lost pixels along its chamfers.)
        (loader.CONE, (5.525, 1.0), (math.pi, 1.5 * math.pi, -0.025, 0.0)),
        # A thin fillet band of a torus with a large major radius.
        (loader.TORUS, (47.3, 0.3), (0.0, 0.5 * math.pi, 0.75 * math.pi, math.pi)),
    ],
)
def test_analytic_shells_enclose_narrow_bands(kind, params, rect):
    """Every ray that meets the surface of a narrow analytic piece crosses its shell."""
    from warp_optix._src.brep import proxy  # noqa: PLC0415

    n = proxy.CURVED_CELLS
    vertices = wp.empty((1, 2 * (n + 1) ** 2), dtype=wp.vec3)

    def arr(value, dtype):
        return wp.array(np.asarray([value], np.float32), dtype=dtype)

    wp.launch(
        proxy._analytic_shell_vertices,
        dim=1,
        inputs=[
            wp.array([kind], dtype=wp.int32),
            arr((0.0, 0.0, 0.0), wp.vec3),
            arr((1.0, 0.0, 0.0), wp.vec3),
            arr((0.0, 1.0, 0.0), wp.vec3),
            arr((0.0, 0.0, 1.0), wp.vec3),
            arr(params, wp.vec2),
            arr(rect, wp.vec4),
            wp.zeros(1, dtype=wp.vec4),
            n,
        ],
        outputs=[vertices],
    )
    points = vertices.numpy()[0].astype(np.float64)
    triangles = points[proxy._culled_topology(np.ones((n, n), bool))]
    surface = loader.Surface(kind, params=params)
    rng = np.random.default_rng(0)
    count = 2000
    u = rng.uniform(rect[0], rect[1], count)
    v = rng.uniform(rect[2], rect[3], count)
    hit = surface.evaluate(u, v)
    normal = np.cross(surface.evaluate(u + 1e-6, v) - hit, surface.evaluate(u, v + 1e-6) - hit)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # Directions from grazing to head-on, from either side of the surface.
    tangent = rng.normal(size=(count, 3))
    tangent -= (tangent * normal).sum(axis=1, keepdims=True) * normal
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    angle = rng.choice([1e-3, 0.05, 0.3, 1.5], count) * rng.choice([-1.0, 1.0], count)
    direction = np.cos(angle)[:, None] * tangent + np.sin(angle)[:, None] * normal
    # Moller-Trumbore against every shell triangle, along the whole line through the hit point.
    v0, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    p = np.cross(direction[:, None], e2[None])
    det = (e1[None] * p).sum(-1)
    inv = 1.0 / np.where(det == 0.0, np.inf, det)
    s = hit[:, None] - v0[None]
    a = (s * p).sum(-1) * inv
    q = np.cross(s, e1[None])
    b = (direction[:, None] * q).sum(-1) * inv
    crossed = ((a >= 0.0) & (b >= 0.0) & (a + b <= 1.0) & (det != 0.0)).any(axis=1)
    assert crossed.all(), f"{np.count_nonzero(~crossed)} of {count} rays miss the shell"


@pytest.mark.gpu
@pytest.mark.render
def test_path_traced_shells_match_the_custom_nurbs_intersector(tmp_path, monkeypatch):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from warp_optix._src.pathtracing import scene as scene_module  # noqa: PLC0415
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    _write_nurbs_dome(tmp_path / "dome.usda")
    results = []
    original = scene_module.Brep.__init__
    for shells in (True, False):

        def init(self, *args, shells=shells, **kwargs):
            kwargs["shells"] = shells
            original(self, *args, **kwargs)

        monkeypatch.setattr(scene_module.Brep, "__init__", init)
        api = PathTracer(width=96, height=96, denoiser="none", enable_set=False, backface_culling=False)
        api.initialize()
        try:
            assert api.scene.load_from_usd(str(tmp_path / "dome.usda"))
            assert (api.scene.geometry_count == 2) == shells  # the BRep, plus its shells
            api.build_scene()
            api.set_environment_color((0.0, 0.0, 0.0))
            api.set_camera_look_at((0.0, 1.6, 3.2), (0.0, 0.4, 0.0))
            results.append(_silhouette(api))
        finally:
            api.close()
    (shell_coverage, shell_x), (custom_coverage, custom_x) = results
    assert shell_coverage > 0.05
    assert abs(shell_coverage - custom_coverage) < 0.01 * custom_coverage
    assert abs(shell_x - custom_x) < 0.5


def test_instance_material_and_visibility_reach_brep_shells(tmp_path):
    """A BRep instance's material override and visibility also apply to its shell instance."""
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    _write_nurbs_dome(tmp_path / "dome.usda")
    api = PathTracer(width=32, height=32, denoiser="none", enable_set=False)
    api.initialize()
    try:
        assert api.scene.load_from_usd(str(tmp_path / "dome.usda"))
        scene = api.scene
        (shell,) = scene.brep_companions(0)
        material = api.create_diffuse_material((0.1, 0.8, 0.2))
        api.set_instance_material(0, material)
        assert scene._instances[shell].material_id == material
        api.set_instance_visible(0, False)
        assert not scene._instances[shell].visible
        api.set_instances_visible([0], True)
        assert scene._instance_visibility_cache[shell]
    finally:
        api.close()


@pytest.mark.gpu
@pytest.mark.render
def test_brep_shell_respects_instance_material_alpha_cutoff(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from warp_optix._src.pathtracing.pathtracing_warp_kernels import MISS_DISTANCE  # noqa: PLC0415
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    path = tmp_path / "dome.usda"
    _write_nurbs_dome(path)
    api = PathTracer(width=32, height=32, denoiser="none", enable_set=False, backface_culling=False)
    try:
        api.initialize()
        assert api.load_scene_from_usd(str(path), build_scene=False)
        materials = [
            api.scene.materials.add_gltf_material(base_color=(1.0, 1.0, 1.0, alpha), alpha_mode="MASK")
            for alpha in (0.25, 0.75)
        ]
        api.set_camera_look_at((0.0, 1.6, 3.2), (0.0, 0.4, 0.0))
        for material, visible in zip(materials, (False, True), strict=True):
            api.set_instance_material(0, material)
            api.build_scene()
            api.render_frame()
            wp.synchronize()
            hits = np.count_nonzero(api.viewer._depth_buffer.numpy() < MISS_DISTANCE)
            if visible:
                assert hits > 50
            else:
                assert hits == 0
    finally:
        api.close()


@pytest.mark.gpu
@pytest.mark.render
def test_opaque_quadric_route_follows_material_overrides(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from warp_optix._src.pathtracing import pathtracing_warp_kernels as pwk  # noqa: PLC0415
    from warp_optix._src.pathtracing.scene import NO_MATERIAL_OVERRIDE  # noqa: PLC0415
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    path = tmp_path / "ball.usda"
    _write_sphere_brep(path)
    api = PathTracer(width=32, height=32, denoiser="none", enable_set=False, max_bounces=1)
    try:
        api.initialize()
        assert api.load_scene_from_usd(str(path), build_scene=False)
        opaque = api.scene.materials.add_diffuse((0.5, 0.5, 0.5))
        masked = api.scene.materials.add_gltf_material(base_color=(1.0, 1.0, 1.0, 0.25), alpha_mode="MASK")
        api.set_instance_material(0, masked)
        api.build_scene()
        api.set_camera_look_at((0.0, 0.0, 3.2), (0.0, 0.0, 0.0))

        def hits(group):
            assert api.scene._instance_sbt_offsets_host[0] == pwk.SBT.get_sbt_offset(group)
            api.render_frame()
            wp.synchronize()
            return np.count_nonzero(api.viewer._depth_buffer.numpy() < pwk.MISS_DISTANCE)

        assert hits("brep") == 0
        api.scene.set_instance_material_ids_host(np.array([opaque], dtype=np.uint32))
        assert hits("brep_opaque") > 50
        api.scene.set_instance_material_ids_host(np.array([masked], dtype=np.uint32))
        assert hits("brep") == 0
        api.scene.set_instance_material_ids_host(np.array([NO_MATERIAL_OVERRIDE], dtype=np.uint32))
        assert hits("brep_opaque") > 50
        api.scene.set_compact_material_bytes(api.scene._compact_materials.numpy())
        assert hits("brep") > 50
    finally:
        api.close()


def _write_holed_plate(path, frame_angle=0.0, half_range=1.0, pcurve_order=0):
    """A planar face: the square [-1, 1]^2 in z = 0 with a square hole [-0.4, 0.4]^2, line edges.
    ``frame_angle`` rotates the plane's frame (and so its parameter rectangle) about z;
    ``pcurve_order`` > 0 also gives every edge use a UV pcurve of that order (straight)."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = stage.DefinePrim("/Plate", "BrepArray")

    def attr(name, type_name, value):
        prim.CreateAttribute(name, type_name, custom=False, variability=Sdf.VariabilityUniform).Set(value)

    t = Sdf.ValueTypeNames
    outer = [(-1, -1), (1, -1), (1, 1), (-1, 1)]  # counterclockwise
    hole = [(-0.4, -0.4), (-0.4, 0.4), (0.4, 0.4), (0.4, -0.4)]  # clockwise
    starts, directions = [], []
    for loop in (outer, hole):
        for k, (x, y) in enumerate(loop):
            nx, ny = loop[(k + 1) % 4]
            starts.append(Gf.Vec3d(x, y, 0.0))
            directions.append(Gf.Vec3d(nx - x, ny - y, 0.0))
    attr("brep:extent", t.Double3Array, [Gf.Vec3d(-1, -1, 0), Gf.Vec3d(1, 1, 0)])
    attr("brep:regionCount", t.UIntArray, [2])
    attr("region:type", t.TokenArray, ["voidRegion", "solidRegion"])
    attr("region:shellCount", t.UIntArray, [1, 1])
    attr("shell:faceuseCount", t.UIntArray, [1, 1])
    attr("faceuse:faceIndex", t.UIntArray, [0, 0])
    attr("faceuse:orientationType", t.TokenArray, ["same", "opposite"])
    attr("face:surfaceType", t.TokenArray, ["BrepSurfacePlaneAPI"])
    attr("face:range", t.Double2Array, [Gf.Vec2d(-half_range, -half_range), Gf.Vec2d(half_range, half_range)])
    attr("brep:surface:plane:origin", t.Point3dArray, [Gf.Vec3d(0.0)])
    attr("brep:surface:plane:axis", t.Vector3dArray, [Gf.Vec3d(0.0, 0.0, 1.0)])
    ref = Gf.Vec3d(math.cos(frame_angle), math.sin(frame_angle), 0.0)
    attr("brep:surface:plane:refDirection", t.Vector3dArray, [ref])
    attr("face:trimType", t.TokenArray, ["general"])
    attr("face:loopCount", t.UIntArray, [2])
    attr("loop:edgeuseCount", t.UIntArray, [4, 4])
    attr("edgeuse:edgeIndex", t.UIntArray, list(range(8)))
    attr("edgeuse:orientationType", t.TokenArray, ["same"] * 8)
    attr("edge:curveType", t.TokenArray, ["BrepCurve3dLineAPI"] * 8)
    attr("edge:range", t.DoubleArray, [0.0, 1.0] * 8)
    attr("brep:edge3dLine:curve3d:line:origin", t.Point3dArray, starts)
    attr("brep:edge3dLine:curve3d:line:direction", t.Vector3dArray, directions)
    if pcurve_order:
        c, s_ = math.cos(frame_angle), math.sin(frame_angle)
        cvs, knots = [], []
        for start, direction in zip(starts, directions, strict=True):
            for k in range(pcurve_order):
                x, y = (
                    start[0] + direction[0] * k / (pcurve_order - 1),
                    start[1] + direction[1] * k / (pcurve_order - 1),
                )
                cvs.append(Gf.Vec2d(c * x + s_ * y, -s_ * x + c * y))  # in the rotated frame
            knots += [0.0] * pcurve_order + [1.0] * pcurve_order
        uvb = "brep:curveUv:nurb:"
        attr(uvb + "vertexCount", t.UIntArray, [pcurve_order] * 8)
        attr(uvb + "order", t.UIntArray, [pcurve_order] * 8)
        attr(uvb + "controlVertices", t.Double2Array, cvs)
        attr(uvb + "knots", t.DoubleArray, knots)
        attr(uvb + "weights", t.DoubleArray, [1.0] * len(cvs))
    stage.GetRootLayer().Save()


def _reference_trim_cells(prim, face, rect, n):
    """NumPy reference for proxy._trim_cells_kernel, one (face, rect) item at a time."""
    from warp_optix._src.brep import proxy  # noqa: PLC0415

    keep = np.ones((n, n), bool)
    first, end = proxy._face_chord_ranges(prim)
    if not (prim.face_flags[face] & loader.FLAG_TRIMMED) or end[face] == first[face]:
        return keep
    seg = np.asarray(prim.segments[first[face] : end[face]], np.float64)
    bulge = np.asarray(prim.segment_bulge[first[face] : end[face]], np.float64)
    swap = bool(prim.face_flags[face] & loader.FLAG_SWAP)
    edges_u = np.linspace(rect[0], rect[1], n + 1)
    edges_v = np.linspace(rect[2], rect[3], n + 1)
    edges_a, edges_c = (edges_v, edges_u) if swap else (edges_u, edges_v)
    scale = max(1.0, float(np.abs(seg).max()), *np.abs(rect))
    slack = 64.0 * np.finfo(np.float32).eps * scale
    a0 = edges_a[:-1, None, None] - slack
    a1 = edges_a[1:, None, None] + slack
    c0 = edges_c[None, :-1, None] - slack
    c1 = edges_c[None, 1:, None] + slack
    r = np.abs(bulge) + slack
    sa0, sc0, sa1, sc1 = (seg[:, k] for k in range(4))
    boxes = (
        (np.maximum(sa0, sa1) + r >= a0)
        & (np.minimum(sa0, sa1) - r <= a1)
        & (np.maximum(sc0, sc1) + r >= c0)
        & (np.minimum(sc0, sc1) - r <= c1)
    )
    da, dc = sa1 - sa0, sc1 - sc0
    length = np.maximum(np.hypot(da, dc), 1e-300)
    na, nc = -dc / length, da / length
    off = na * sa0 + nc * sc0
    lo = np.minimum(na * a0, na * a1) + np.minimum(nc * c0, nc * c1) - off
    hi = np.maximum(na * a0, na * a1) + np.maximum(nc * c0, nc * c1) - off
    touched = (boxes & (lo <= r) & (hi >= -r)).any(-1)
    vert = np.asarray(prim.trim_verticals, np.float64).reshape(-1, 4)
    vert = vert[vert[:, 0] == face]
    if len(vert):
        va, vlo, vhi = vert[:, 1], vert[:, 2], vert[:, 3]
        touched |= ((a0 <= va) & (va <= a1) & (c0 <= vhi) & (vlo <= c1)).any(-1)
    ca = 0.5 * (edges_a[:-1] + edges_a[1:])[:, None, None]
    cc = 0.5 * (edges_c[:-1] + edges_c[1:])[None, :, None]
    crossing = (sa0 <= ca) != (sa1 <= ca)
    with np.errstate(divide="ignore", invalid="ignore"):
        height = sc0 + (ca - sa0) * (sc1 - sc0) / (sa1 - sa0)
    inside = (np.count_nonzero(crossing & (height > cc), axis=-1) & 1) == 1
    keep = touched | inside
    return keep.T if swap else keep


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_trim_cells_kernel_matches_the_numpy_reference(tmp_path, device):
    """The analytic shells' trim cell culling, batched in a kernel, keeps exactly the cells of
    the per-item reference: the holed plate (axis-aligned hole edges, i.e. the vertical chords
    the loader drops) and the seam-trimmed hemisphere, over random rectangles around their faces."""
    from warp_optix._src.brep import proxy  # noqa: PLC0415

    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    _write_holed_plate(tmp_path / "plate.usda")
    plate_stage = Usd.Stage.Open(str(tmp_path / "plate.usda"))
    plate = loader.load_brep_prim(plate_stage.GetPrimAtPath("/Plate"), np.eye(4))
    sphere_stage = _write_sphere_brep(tmp_path / "half.usda", trimmed=True)
    sphere = loader.load_brep_prim(sphere_stage.GetPrimAtPath("/Ball"), np.eye(4))
    rng = np.random.default_rng(1)
    for prim in (plate, sphere):
        lo, hi = prim.face_range[0][[0, 2]], prim.face_range[0][[1, 3]]
        span = hi - lo
        corners = lo + span * rng.uniform(-0.2, 1.2, (64, 2, 2))
        corners.sort(axis=1)
        rects = np.stack([corners[:, 0, 0], corners[:, 1, 0], corners[:, 0, 1], corners[:, 1, 1]], 1)
        rects[0] = prim.face_range[0]  # the face's own rectangle, edges on the trim
        for n in (4, 8, 16):
            got = proxy._trim_cells_batch(prim, np.zeros(len(rects), np.int64), rects, n, device)
            want = np.stack([_reference_trim_cells(prim, 0, rect, n) for rect in rects])
            np.testing.assert_array_equal(got, want)
            assert not want.all()  # the trims cull cells


def test_trimmed_plane_bounds_follow_the_trim_not_the_rotated_range(tmp_path):
    """A plane whose frame is rotated in the plane has a parameter rectangle whose box is far larger
    than the face: its primitive's AABB is the trim outline's box."""
    angle = math.radians(30.0)
    reach = math.cos(angle) + math.sin(angle)  # the square's extent in the rotated frame
    _write_holed_plate(tmp_path / "plate.usda", frame_angle=angle, half_range=reach)
    stage = Usd.Stage.Open(str(tmp_path / "plate.usda"))
    plate = loader.load_brep_prim(stage.GetPrimAtPath("/Plate"), np.eye(4))
    assert plate.face_flags[0] & loader.FLAG_TRIMMED
    lo, hi = np.asarray(plate.prim_bounds, np.float64).reshape(-1, 6)[0].reshape(2, 3)
    np.testing.assert_allclose(lo[:2], [-1.0, -1.0], atol=1e-4)
    np.testing.assert_allclose(hi[:2], [1.0, 1.0], atol=1e-4)
    assert lo[0] <= -1.0 and hi[0] >= 1.0 and lo[1] <= -1.0 and hi[1] >= 1.0  # still encloses the face


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_trim_cells_drop_the_hole_between_edges_sampled_at_the_same_a(tmp_path, device):
    """The plate's top and bottom edges are sampled at the same a values; that must not read as a
    vertical chord joining them (which kept every cell): the cells inside the hole are dropped."""
    from warp_optix._src.brep import proxy  # noqa: PLC0415

    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    _write_holed_plate(tmp_path / "plate.usda")
    stage = Usd.Stage.Open(str(tmp_path / "plate.usda"))
    plate = loader.load_brep_prim(stage.GetPrimAtPath("/Plate"), np.eye(4))
    assert len(plate.trim_verticals)  # the hole's and the square's edges along c
    keep = proxy._trim_cells_batch(plate, np.zeros(1, np.int64), plate.face_range[:1], 10, device)[0]
    assert not keep[4:6, 4:6].any()  # inside the hole [-0.4, 0.4]^2 (cells 3 and 6 touch its edges)
    assert keep[3:7, 3:7].sum() == 12
    assert keep[0].all() and keep[:, 0].all()  # cells on the outer edges


def test_trimmed_nurbs_shells_drop_cells_outside_the_trim(tmp_path, monkeypatch):
    """NURBS shells on a trimmed face skip the cells the trim leaves outside, and every point of
    the face inside the trim still lies in a kept cell."""
    from warp_optix._src.brep import proxy  # noqa: PLC0415

    path = tmp_path / "trimmed_dome.usda"
    _write_nurbs_dome(path)
    stage = Usd.Stage.Open(str(path))
    stage.GetPrimAtPath("/Dome").GetAttribute("face:trimType").Set(["general"])
    stage.GetRootLayer().Save()
    # A diamond: cuts every cell row diagonally (vertices interleaved with chord midpoints).
    ring = np.array(
        [[0.5, 0.05], [0.725, 0.275], [0.95, 0.5], [0.725, 0.725], [0.5, 0.95], [0.275, 0.725], [0.05, 0.5]]
    )
    monkeypatch.setattr(loader, "_face_loops_uv", lambda *args: ([ring], []))
    (prim,) = loader.load_stage(str(path))
    shells = proxy.build_proxy(prim)
    g2 = proxy.GRID * proxy.GRID
    full = len(shells.patches) * len(proxy.SHELL_TRIANGLES)
    assert 0 < len(shells.indices) < full
    np.testing.assert_array_equal(
        shells.indices, proxy.SHELL_ALL_TRIANGLES[shells.tri_local] + (2 * proxy.NODES * shells.tri_shell)[:, None]
    )
    rng = np.random.default_rng(3)
    cells = proxy.GRID / (1.0 + 2.0 * proxy.MARGIN)
    for k, p in enumerate(shells.patches):
        mine = shells.tri_shell == k
        kept = set(shells.tri_local[mine & (shells.tri_local < g2)].tolist())
        u0, u1, v0, v1 = prim.prim_uv[p]
        s, t = rng.uniform(0.0, 1.0, (2, 400))
        inside = np.array([_inside(prim, 0, u0 + a * (u1 - u0), v0 + b * (v1 - v0)) for a, b in zip(s, t)])
        i = np.minimum(((s + proxy.MARGIN) * cells).astype(int), proxy.GRID - 1)
        j = np.minimum(((t + proxy.MARGIN) * cells).astype(int), proxy.GRID - 1)
        assert all((ii * proxy.GRID + jj) in kept for ii, jj in zip(i[inside], j[inside]))


def test_elongated_patches_split_exactly():
    """split_elongated halves a long rational Bezier patch along its length into pieces that are the
    same surface over their parameter rectangles, each at most MAX_TRIMMED_ASPECT long."""
    rng = np.random.default_rng(5)
    s = np.linspace(0.0, 1.0, 4)[:, None]
    points = np.zeros((4, 2, 3))
    points[:, :, 0] = 20.0 * s  # 20 long along s, 1 wide along t, curved
    points[:, 1, 1] = 1.0
    points[:, :, 2] = (rng.uniform(-0.5, 0.5, 4))[:, None]
    weights = rng.uniform(0.5, 2.0, (4, 2))
    pw = np.concatenate([points * weights[..., None], weights[..., None]], -1)
    pieces = loader.split_elongated(pw, (2.0, 4.0, 10.0, 11.0))
    assert 1 < len(pieces) <= 2**loader.ELONGATED_SPLITS
    assert sum((r[1] - r[0]) * (r[3] - r[2]) for _, r in pieces) == pytest.approx(2.0)

    def evaluate(net, a, b):
        p, q = net.shape[0] - 1, net.shape[1] - 1
        bu = np.array([math.comb(p, i) * a**i * (1 - a) ** (p - i) for i in range(p + 1)])
        bv = np.array([math.comb(q, j) * b**j * (1 - b) ** (q - j) for j in range(q + 1)])
        h = np.einsum("i,j,ijk->k", bu, bv, net)
        return h[:3] / h[3]

    for net, (a0, a1, b0, b1) in pieces:
        for a, b in rng.uniform(0.0, 1.0, (8, 2)):
            u, v = a0 + a * (a1 - a0), b0 + b * (b1 - b0)
            np.testing.assert_allclose(evaluate(net, a, b), evaluate(pw, (u - 2.0) / 2.0, v - 10.0), atol=1e-9)


def _random_curves(rng, count, dim):
    curves = []
    for _ in range(count):
        order = int(rng.integers(2, 8))
        n = int(rng.integers(order, order + 9))
        inner = np.sort(rng.uniform(0.0, 3.0, n - order))
        if len(inner) > 2:
            inner[1] = inner[0]  # a repeated knot
        knots = np.concatenate([np.zeros(order), inner, np.full(order, 3.0)])
        curves.append(loader.NurbsCurve(rng.normal(size=(n, dim)), rng.uniform(0.5, 2.0, n), knots, order))
    return curves


def test_batched_curve_evaluation_matches_each_curve():
    rng = np.random.default_rng(11)
    curves = _random_curves(rng, 40, 2) + _random_curves(rng, 20, 3)
    params = [np.linspace(-0.1, 3.1, int(rng.integers(3, 60))) for _ in curves]
    for curve, t, got in zip(curves, params, loader.evaluate_curves(curves, params, max_cells=64)):
        np.testing.assert_array_equal(got, curve.evaluate(t))


def test_pcurve_samples_match_each_curve():
    """The loader samples a prim's trim curves in one Warp CPU kernel launch, exactly as
    NurbsCurve.evaluate at np.linspace over the domain (2n + 1 samples) would."""
    rng = np.random.default_rng(12)
    curves = _random_curves(rng, 50, 2)
    counts = np.array([len(c.points) for c in curves])
    orders = np.array([c.order for c in curves])
    counts[7] = orders[7] = 0  # an edge use without a pcurve
    kept = [c for i, c in enumerate(curves) if i != 7]
    packed = loader._Packed(
        counts,
        orders,
        np.concatenate([c.points for c in kept]),
        np.concatenate([c.knots for c in kept]),
        np.concatenate([c.weights for c in kept]),
    )
    prim_data = {"uv_curves": packed, "samples_per_span": 6}
    samples = loader._sample_pcurves(prim_data, 0, len(curves))
    assert 7 not in samples and len(samples) == len(curves) - 1
    for eu, uv in samples.items():
        curve = packed.curve(eu)
        n = max(8, 6 * curve.spans() * (curve.order - 1))
        np.testing.assert_array_equal(uv, curve.evaluate(np.linspace(*curve.domain, 2 * n + 1)))


def test_parallel_load_matches_in_process_load(tmp_path, monkeypatch):
    """Worker processes (pulling face-range tasks) load prims exactly like the in-process loader."""
    import dataclasses  # noqa: PLC0415

    _write_holed_plate(tmp_path / "plate.usda")
    _write_nurbs_dome(tmp_path / "dome.usda")
    sphere = _write_sphere_brep(tmp_path / "half.usda", trimmed=True)
    stages = [Usd.Stage.Open(str(tmp_path / "plate.usda")), Usd.Stage.Open(str(tmp_path / "dome.usda")), sphere]
    prims = [stage.GetPrimAtPath(path) for stage, path in zip(stages, ("/Plate", "/Dome", "/Ball"), strict=True)]
    serial = loader.load_brep_prims(prims, workers=1)
    monkeypatch.setattr(loader, "PARALLEL_MIN_COST", 0)
    parallel = loader.load_brep_prims(prims, workers=2)
    for a, b in zip(serial, parallel, strict=True):
        for f in dataclasses.fields(a):
            u, v = getattr(a, f.name), getattr(b, f.name)
            if isinstance(u, np.ndarray):
                np.testing.assert_array_equal(u, v, err_msg=f.name)


def _write_nurbs_faces(path, surfaces):
    """One BrepArray with a trimmed NURBS face per (uorder, vorder, uknots, vknots, cvs (nu, nv, 3),
    weights (nu, nv)) in ``surfaces``; trims come from a monkeypatched _face_loops_uv."""
    stage = Usd.Stage.CreateNew(str(path))
    prim = stage.DefinePrim("/Faces", "BrepArray")
    t = Sdf.ValueTypeNames

    def attr(name, type_name, value):
        prim.CreateAttribute(name, type_name, custom=False, variability=Sdf.VariabilityUniform).Set(value)

    n = len(surfaces)
    points = np.concatenate([np.asarray(s[4]).reshape(-1, 3) for s in surfaces])
    attr("brep:extent", t.Double3Array, [Gf.Vec3d(*points.min(0)), Gf.Vec3d(*points.max(0))])
    attr("brep:regionCount", t.UIntArray, [1])
    attr("region:type", t.TokenArray, ["voidRegion"])
    attr("region:shellCount", t.UIntArray, [1])
    attr("shell:faceuseCount", t.UIntArray, [n])
    attr("faceuse:faceIndex", t.UIntArray, list(range(n)))
    attr("faceuse:orientationType", t.TokenArray, ["same"] * n)
    attr("face:surfaceType", t.TokenArray, ["BrepSurfaceNurbAPI"] * n)
    attr("face:trimType", t.TokenArray, ["general"] * n)
    attr("face:loopCount", t.UIntArray, [0] * n)
    ranges = []
    for s in surfaces:
        (ku, kv, uk, vk) = s[:4]
        nu, nv = len(uk) - ku, len(vk) - kv
        ranges += [Gf.Vec2d(uk[ku - 1], vk[kv - 1]), Gf.Vec2d(uk[nu], vk[nv])]
    attr("face:range", t.Double2Array, ranges)
    attr("brep:surface:nurb:controlVertices", t.Point3dArray, [Gf.Vec3d(*map(float, p)) for p in points])
    attr("brep:surface:nurb:weights", t.DoubleArray, np.concatenate([np.ravel(s[5]) for s in surfaces]).tolist())
    attr("brep:surface:nurb:uVertexCount", t.UIntArray, [len(s[2]) - s[0] for s in surfaces])
    attr("brep:surface:nurb:vVertexCount", t.UIntArray, [len(s[3]) - s[1] for s in surfaces])
    attr("brep:surface:nurb:uOrder", t.UIntArray, [s[0] for s in surfaces])
    attr("brep:surface:nurb:vOrder", t.UIntArray, [s[1] for s in surfaces])
    attr("brep:surface:nurb:uKnots", t.DoubleArray, np.concatenate([s[2] for s in surfaces]).tolist())
    attr("brep:surface:nurb:vKnots", t.DoubleArray, np.concatenate([s[3] for s in surfaces]).tolist())
    stage.GetRootLayer().Save()
    return stage


def test_nurbs_primitive_kernels_match_the_numpy_loader(tmp_path, monkeypatch):
    """Bezier spans, flatness subdivision, the elongated split and bicubic elevation in Warp kernels
    give the NumPy loader's primitives: same patches in the same order, control points to rounding."""
    rng = np.random.default_rng(21)
    surfaces = []
    for ku, kv, nu, nv, length in ((4, 4, 7, 5, 1.0), (3, 6, 5, 6, 1.0), (2, 3, 4, 6, 1.0), (4, 2, 9, 2, 30.0)):

        def knots(order, count):
            inner = np.sort(rng.uniform(0.0, 1.0, count - order))
            if len(inner) > 1:
                inner[1] = inner[0]  # a repeated knot
            return np.concatenate([np.zeros(order), inner, np.ones(order)])

        u, v = np.meshgrid(np.linspace(0, length, nu), np.linspace(0, 1, nv), indexing="ij")
        cvs = np.stack([u, v, rng.uniform(-0.3, 0.3, (nu, nv))], -1)
        surfaces.append((ku, kv, knots(ku, nu), knots(kv, nv), cvs, rng.uniform(0.6, 1.6, (nu, nv))))
    stage = _write_nurbs_faces(tmp_path / "faces.usda", surfaces)
    ring = np.array([[0.1, 0.1], [0.5, 0.1], [0.9, 0.1], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9], [0.1, 0.9]])
    monkeypatch.setattr(loader, "_face_loops_uv", lambda *args: ([ring], []))
    prim = stage.GetPrimAtPath("/Faces")
    fast = loader.load_brep_prim(prim, np.eye(4))
    monkeypatch.setattr(loader, "_kernels", lambda: None)
    reference = loader.load_brep_prim(prim, np.eye(4))
    assert len(reference.prim_kind) > 4 * len(surfaces)  # subdivided and split
    np.testing.assert_array_equal(fast.prim_face, reference.prim_face)
    np.testing.assert_array_equal(fast.prim_degree, reference.prim_degree)
    np.testing.assert_array_equal(fast.prim_cv, reference.prim_cv)
    np.testing.assert_allclose(fast.prim_uv, reference.prim_uv, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.cvs, reference.cvs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.prim_bounds, reference.prim_bounds, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.prim_tol, reference.prim_tol, rtol=1e-9)


@pytest.mark.parametrize("order", [2, 3])
def test_trim_kernels_match_the_numpy_loader(tmp_path, monkeypatch, order):
    """Trim loops from pcurves (degree-1 pcurves as corners, others sampled), their chords, slabs and
    verticals in Warp kernels are the NumPy loader's, bit for bit."""
    import dataclasses  # noqa: PLC0415

    _write_holed_plate(tmp_path / "plate.usda", frame_angle=0.3, half_range=1.3, pcurve_order=order)
    stage = Usd.Stage.Open(str(tmp_path / "plate.usda"))
    prim = stage.GetPrimAtPath("/Plate")
    fast = loader.load_brep_prim(prim, np.eye(4))
    assert fast.stats["pcurve_edgeuses"] == 8 and fast.face_flags[0] & loader.FLAG_TRIMMED
    monkeypatch.setattr(loader, "_kernels", lambda: None)
    reference = loader.load_brep_prim(prim, np.eye(4))
    for f in dataclasses.fields(fast):
        u, v = getattr(fast, f.name), getattr(reference, f.name)
        if isinstance(u, np.ndarray):
            np.testing.assert_array_equal(u, v, err_msg=f.name)


def test_tori_get_their_own_intersection_program():
    from warp_optix._src.pathtracing.scene import brep_sbt_indices  # noqa: PLC0415

    kinds = [loader.PLANE, loader.CYLINDER, loader.CONE, loader.SPHERE, loader.TORUS, loader.NURBS]
    np.testing.assert_array_equal(brep_sbt_indices(np.array(kinds)), [0, 0, 0, 0, 2, 1])


@pytest.mark.gpu
@pytest.mark.render
def test_path_traced_plate_shows_its_hole(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    _write_holed_plate(tmp_path / "plate.usda")
    api = PathTracer(width=96, height=96, denoiser="none", enable_set=False, backface_culling=False)
    api.initialize()
    try:
        assert api.scene.load_from_usd(str(tmp_path / "plate.usda"))
        api.build_scene()
        # Looking straight down (USD z-up becomes y-up) at the whole plate.
        api.set_camera_look_at((0.0, 3.0, 0.001), (0.0, 0.0, 0.0))
        api.render_frame()
        wp.synchronize()
        depth = api.linear_depth_output.numpy().copy()
    finally:
        api.close()
    hit = np.isfinite(depth) & (depth > 0) & (depth < 100.0)
    h, w = hit.shape
    # Across the middle row: plate, hole, plate, with the hole 0.8 / 2 of the plate's width.
    row = np.nonzero(hit[h // 2])[0]
    plate = row[-1] - row[0] + 1
    hole = plate - len(row)
    assert not hit[h // 2, w // 2] and plate > w // 2
    assert abs(hole / plate - 0.4) < 0.03


def _write_flat_cone_ring(path, slope):
    """A one-face sheet: the cone r = 1 + slope * z between radii 1 and 0.5, nearly flat for a steep slope
    (CAD booleans leave such cones; BoltMBox1's step ring has slope -687)."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = stage.DefinePrim("/Ring", "BrepArray")

    def attr(name, type_name, value):
        prim.CreateAttribute(name, type_name, custom=False, variability=Sdf.VariabilityUniform).Set(value)

    t = Sdf.ValueTypeNames
    lo, hi = sorted((0.0, -0.5 / slope))
    attr("brep:extent", t.Double3Array, [Gf.Vec3d(-1, -1, lo), Gf.Vec3d(1, 1, hi)])
    attr("brep:regionCount", t.UIntArray, [2])
    attr("region:type", t.TokenArray, ["voidRegion", "voidRegion"])
    attr("region:shellCount", t.UIntArray, [1, 1])
    attr("shell:faceuseCount", t.UIntArray, [1, 1])
    attr("faceuse:faceIndex", t.UIntArray, [0, 0])
    attr("faceuse:orientationType", t.TokenArray, ["same", "opposite"])
    attr("face:surfaceType", t.TokenArray, ["BrepSurfaceConeAPI"])
    attr("face:range", t.Double2Array, [Gf.Vec2d(0.0, lo), Gf.Vec2d(2 * math.pi, hi)])
    attr("brep:surface:cone:origin", t.Point3dArray, [Gf.Vec3d(0.0)])
    attr("brep:surface:cone:axis", t.Vector3dArray, [Gf.Vec3d(0.0, 0.0, 1.0)])
    attr("brep:surface:cone:refDirection", t.Vector3dArray, [Gf.Vec3d(1.0, 0.0, 0.0)])
    attr("brep:surface:cone:radius", t.DoubleArray, [1.0])
    attr("brep:surface:cone:semiAngle", t.DoubleArray, [math.atan(slope)])
    attr("face:trimType", t.TokenArray, ["rectangular"])
    attr("face:loopCount", t.UIntArray, [0])
    stage.GetRootLayer().Save()


@pytest.mark.gpu
@pytest.mark.render
def test_path_traced_near_flat_cone_has_no_cracks(tmp_path):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    _write_flat_cone_ring(tmp_path / "ring.usda", slope=-5000.0)
    api = PathTracer(width=192, height=192, denoiser="none", enable_set=False, backface_culling=False)
    api.initialize()
    try:
        assert api.scene.load_from_usd(str(tmp_path / "ring.usda"))
        api.build_scene()
        for eye in ((0.0, 2.0, 1.6), (1.4, 1.4, 1.4)):  # oblique views (USD z-up becomes y-up)
            api.set_camera_look_at(eye, (0.0, 0.0, 0.0))
            api.render_frame()
            wp.synchronize()
            depth = api.linear_depth_output.numpy().copy()
            hit = np.isfinite(depth) & (depth > 0) & (depth < 100.0)
            # Every image row crosses the ring at most twice: holes would split a crossing in two.
            runs = [np.count_nonzero(np.diff(np.r_[0, row.astype(np.int8), 0]) == 1) for row in hit]
            assert max(runs) == 2 and hit.mean() > 0.15
    finally:
        api.close()


@pytest.mark.gpu
@pytest.mark.render
def test_path_traced_paths_end_inside_closed_opaque_solids(tmp_path):
    """No light reaches the inside of a closed opaque solid, so camera paths starting there end at their
    first hit, while views from outside, glass solids and solids holding a light render as before."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    _write_sphere_brep(tmp_path / "ball.usda")

    def render(api, eye, target, dark=True):
        api._viewer.dark_solid_interiors = dark
        api._viewer.accumulate_samples = True
        api._viewer.sample_index = api._viewer.frame_index = 0  # restart accumulation: same samples each time
        api.set_camera_look_at(eye, target)
        for _ in range(8):
            api.render_frame()
        return np.asarray(api.get_frame()[..., :3], dtype=np.float64)

    def new_api(light=False):
        api = PathTracer(width=64, height=64, denoiser="none", enable_set=False, backface_culling=False)
        api.initialize()
        assert api.scene.load_from_usd(str(tmp_path / "ball.usda"))
        if light:
            api.scene.add_light_sphere((0.0, 0.0, 0.0), 0.1, (1.0, 1.0, 1.0), 50.0)
        api.set_instance_material(0, api.create_diffuse_material((0.8, 0.2, 0.1)))
        api.build_scene()
        api.set_environment_color((0.3, 0.3, 0.3))
        return api

    inside, outside = ((0.0, 0.0, 0.3), (0.0, 0.0, 1.0)), ((0.0, 0.0, 4.0), (0.0, 0.0, 0.0))
    api = new_api()
    try:
        assert not api.scene.lights_in_solids
        assert render(api, *inside).max() == 0.0
        lit = render(api, *outside)
        assert np.abs(lit[32, 32] - lit[0, 0]).max() > 0.05  # the ball differs from the sky
        np.testing.assert_allclose(lit, render(api, *outside, dark=False), atol=1e-6)
        api.set_instance_material(0, api.scene.materials.add_glass())
        api.build_scene()
        glass = render(api, *outside)
        np.testing.assert_allclose(glass, render(api, *outside, dark=False), atol=1e-6)
        assert np.abs(glass - lit).mean() > 0.01
    finally:
        api.close()

    api = new_api(light=True)
    try:
        assert api.scene.lights_in_solids
        assert render(api, *inside).mean() > 0.01
    finally:
        api.close()


def _write_instanced_assembly(directory, instanceable):
    """An assembly placing BRep parts through references, instanceable or flattened."""

    def color_material(stage, path, color):
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def place(stage, path, asset, translate, instance=instanceable, prim_path="/Part"):
        # Typeless, so the referenced prim's type (Xform or BrepArray) composes through.
        prim = stage.DefinePrim(path)
        prim.GetReferences().AddReference(asset, prim_path)
        prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*translate))
        prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).Set(
            ["xformOp:translate"]
        )
        prim.SetInstanceable(instance)
        return prim

    ball = directory / "ball.usda"
    if not ball.exists():
        _write_sphere_brep(ball, radius=0.25)
    part = directory / "part.usda"
    if not part.exists():
        stage = Usd.Stage.CreateNew(str(part))
        UsdGeom.Xform.Define(stage, "/Part")
        red = color_material(stage, "/Part/Looks/Red", (1.0, 0.0, 0.0))
        bound = place(stage, "/Part/Ball", str(ball), (0, 0, 0), instance=False, prim_path="/Ball")
        UsdShade.MaterialBindingAPI.Apply(bound).Bind(red)
        place(stage, "/Part/Sub", str(ball), (0, 1, 0), instance=False, prim_path="/Ball")
        reset = UsdGeom.Xform.Define(stage, "/Part/Reset")
        reset.SetResetXformStack(True)
        reset.AddTranslateOp().Set(Gf.Vec3d(0, 0, 5))
        place(stage, "/Part/Reset/Ball", str(ball), (1, 0, 0), instance=False, prim_path="/Ball")
        stage.GetRootLayer().Save()
        stage = Usd.Stage.CreateNew(str(directory / "pair.usda"))
        UsdGeom.Xform.Define(stage, "/Part")
        place(stage, "/Part/Left", str(part), (-1, 0, 0), instance=True)
        place(stage, "/Part/Right", str(part), (1, 0, 0), instance=True)
        stage.GetRootLayer().Save()
        stage = Usd.Stage.CreateNew(str(directory / "with_mesh.usda"))
        UsdGeom.Xform.Define(stage, "/Part")
        place(stage, "/Part/Ball", str(ball), (0, 0, 0), instance=False, prim_path="/Ball")
        mesh = UsdGeom.Mesh.Define(stage, "/Part/Tri")
        mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        stage.GetRootLayer().Save()

    path = directory / ("instanced.usda" if instanceable else "flattened.usda")
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    blue = color_material(stage, "/World/Looks/Blue", (0.0, 0.0, 1.0))
    green = color_material(stage, "/World/Looks/Green", (0.0, 1.0, 0.0))
    place(stage, "/World/A", str(part), (0, 0, 0))
    place(stage, "/World/A2", str(part), (3, 0, 0))
    UsdShade.MaterialBindingAPI.Apply(place(stage, "/World/B", str(part), (6, 0, 0))).Bind(blue)
    group = UsdGeom.Xform.Define(stage, "/World/G").GetPrim()
    UsdShade.MaterialBindingAPI.Apply(group).Bind(green, UsdShade.Tokens.strongerThanDescendants)
    place(stage, "/World/G/C", str(part), (9, 0, 0))
    UsdGeom.Imageable(place(stage, "/World/H", str(part), (12, 0, 0))).MakeInvisible()
    place(stage, "/World/M", str(directory / "with_mesh.usda"), (15, 0, 0))
    place(stage, "/World/M2", str(directory / "with_mesh.usda"), (18, 0, 0))
    place(stage, "/World/N", str(directory / "pair.usda"), (21, 0, 0))
    stage.GetRootLayer().Save()
    return path


def test_instanced_usd_breps_expand_like_flattened_references(tmp_path):
    """Instances expanded from a shared prototype template match the per-prim traversal."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from warp_optix.pathtracing import PathTracer  # noqa: PLC0415

    def load(instanceable):
        api = PathTracer(width=32, height=32, denoiser="none", enable_set=False)
        api.initialize()
        try:
            scene = api.scene
            assert scene.load_from_usd(str(_write_instanced_assembly(tmp_path, instanceable)))
            colors = []
            for instance in scene._instances:
                if instance.material_id is not None:
                    ids = [instance.material_id]
                else:
                    ids = np.unique(scene._meshes[instance.mesh_index].material_ids)
                entries = scene.materials.get_material_entries()
                colors.append(tuple(tuple(np.round(entries[int(i)]["pbrBaseColorFactor"], 4)) for i in ids))
            return (
                [handle.path for handle in scene.usd_scene.transforms],
                scene._usd_node_parents.copy(),
                scene._usd_world_transforms.copy(),
                scene._usd_instance_node_ids.copy(),
                [scene._meshes[instance.mesh_index].primitive_type for instance in scene._instances],
                colors,
                scene._instance_transform_cache[: len(scene._instances)].copy(),
            )
        finally:
            api.close()

    paths, parents, world, instance_nodes, kinds, colors, transforms = load(instanceable=True)
    flat = load(instanceable=False)
    assert paths == flat[0]
    np.testing.assert_array_equal(parents, flat[1])
    np.testing.assert_allclose(world, flat[2], atol=1e-6)
    np.testing.assert_array_equal(instance_nodes, flat[3])
    assert kinds == flat[4]
    assert colors == flat[5]
    np.testing.assert_allclose(transforms, flat[6], atol=1e-6)
    # Sanity-check the scenario itself: the hidden instance is skipped, the rest resolve as authored.
    assert not any(path.startswith("/World/H/") and node in instance_nodes for node, path in enumerate(paths))
    by_path = {paths[node]: color for node, color in zip(instance_nodes, colors, strict=True)}
    red, blue, green = (1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 1.0, 0.0, 1.0)
    assert by_path["/World/A/Ball"] == (red,)
    assert by_path["/World/B/Ball"] == (red,) and by_path["/World/B/Sub"] == (blue,)
    assert by_path["/World/G/C/Ball"] == (green,) and by_path["/World/G/C/Sub"] == (green,)
    assert "/World/N/Right/Reset/Ball" in by_path
    np.testing.assert_allclose(world[paths.index("/World/N/Right/Reset/Ball")][:3, 3], (1.0, 5.0, 0.0), atol=1e-6)
