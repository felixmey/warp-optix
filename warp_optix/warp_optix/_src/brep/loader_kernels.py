# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of the BRep loader (loader.py): one launch per stage for all prims of a load.

Faces, loops, edge uses, points, chords and patches are global tables. The per-item work keeps the
arithmetic of the loader's former NumPy implementation, without FMA contraction, so results are
the same on every device (vertical trim chords, for one, stay exactly vertical).
"""

from __future__ import annotations

import warp as wp

# No FMA contraction: the loader computes exactly what its NumPy reference does (vertical trim chords,
# for one, are exactly vertical), on any device.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})

MAX_ORDER = 8  # B-spline order (degree + 1) the kernels support
PLANE, CYLINDER, CONE, SPHERE, TORUS, NURBS = range(6)
_vec_order = wp.types.vector(length=MAX_ORDER, dtype=wp.float64)


@wp.func
def _span(knots: wp.array(dtype=wp.float64), ko: int, n: int, k: int, t: wp.float64):
    """The knot span of t (searchsorted right - 1, clamped to [p, n - 1]) and t clamped to the domain."""
    p = k - 1
    t = wp.clamp(t, knots[ko + p], knots[ko + n])
    lo = int(0)
    hi = n + k
    while lo < hi:
        mid = (lo + hi) // 2
        if knots[ko + mid] > t:
            hi = mid
        else:
            lo = mid + 1
    return wp.clamp(lo - 1, p, n - 1), t


@wp.func
def _basis(knots: wp.array(dtype=wp.float64), ko: int, span: int, k: int, t: wp.float64):
    """Cox-de Boor basis values at t (loader._basis without derivatives)."""
    basis = _vec_order()
    left = _vec_order()
    right = _vec_order()
    basis[0] = wp.float64(1.0)
    for j in range(1, k):
        left[j] = t - knots[ko + span + 1 - j]
        right[j] = knots[ko + span + j] - t
        saved = wp.float64(0.0)
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = wp.float64(0.0)
            if denom != wp.float64(0.0):
                temp = basis[r] / denom
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    return basis


@wp.func
def _surface_point(
    s: int,
    u: wp.float64,
    v: wp.float64,
    counts: wp.array2d(dtype=wp.int32),
    orders: wp.array2d(dtype=wp.int32),
    uk_off: wp.array(dtype=wp.int32),
    vk_off: wp.array(dtype=wp.int32),
    cv_off: wp.array(dtype=wp.int32),
    uknots: wp.array(dtype=wp.float64),
    vknots: wp.array(dtype=wp.float64),
    points: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
):
    """NurbsSurface.evaluate of surface s at (u, v), without derivatives."""
    nu = counts[s, 0]
    nv = counts[s, 1]
    ku = orders[s, 0]
    kv = orders[s, 1]
    su, tu = _span(uknots, uk_off[s], nu, ku, u)
    sv, tv = _span(vknots, vk_off[s], nv, kv, v)
    bu = _basis(uknots, uk_off[s], su, ku, tu)
    bv = _basis(vknots, vk_off[s], sv, kv, tv)
    a = wp.vec3d()
    ww = wp.float64(0.0)
    for i in range(ku):
        row = cv_off[s] + (su - ku + 1 + i) * nv + sv - kv + 1
        for j in range(kv):
            w = weights[row + j]
            a += (bu[i] * bv[j] * w) * points[row + j]
            ww += bu[i] * bv[j] * w
    return a / ww


@wp.kernel
def nurbs_periods(
    counts: wp.array2d(dtype=wp.int32),
    orders: wp.array2d(dtype=wp.int32),
    uk_off: wp.array(dtype=wp.int32),
    vk_off: wp.array(dtype=wp.int32),
    cv_off: wp.array(dtype=wp.int32),
    uknots: wp.array(dtype=wp.float64),
    vknots: wp.array(dtype=wp.float64),
    points: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    periods: wp.array(dtype=wp.vec2d),
):
    """Surface.periods of a NURBS surface: a direction is periodic (its domain's length) when the
    surface's opposite boundaries meet at 9 probes each, within 1e-6 of the control net's size."""
    s = wp.tid()
    nu = counts[s, 0]
    nv = counts[s, 1]
    lo = wp.vec3d(wp.float64(1.0e300))
    hi = wp.vec3d(wp.float64(-1.0e300))
    for c in range(nu * nv):
        lo = wp.min(lo, points[cv_off[s] + c])
        hi = wp.max(hi, points[cv_off[s] + c])
    size = wp.max(hi - lo)
    if size == wp.float64(0.0):
        size = wp.float64(1.0)
    u0 = uknots[uk_off[s] + orders[s, 0] - 1]
    u1 = uknots[uk_off[s] + nu]
    v0 = vknots[vk_off[s] + orders[s, 1] - 1]
    v1 = vknots[vk_off[s] + nv]
    gap_u = wp.float64(0.0)
    gap_v = wp.float64(0.0)
    for i in range(9):
        t = wp.float64(i) / wp.float64(8.0)
        if i == 8:
            t = wp.float64(1.0)
        sv = v0 + t * (v1 - v0)
        su = u0 + t * (u1 - u0)
        a = _surface_point(s, u0, sv, counts, orders, uk_off, vk_off, cv_off, uknots, vknots, points, weights)
        b = _surface_point(s, u1, sv, counts, orders, uk_off, vk_off, cv_off, uknots, vknots, points, weights)
        gap_u = wp.max(gap_u, wp.length(a - b))
        a = _surface_point(s, su, v0, counts, orders, uk_off, vk_off, cv_off, uknots, vknots, points, weights)
        b = _surface_point(s, su, v1, counts, orders, uk_off, vk_off, cv_off, uknots, vknots, points, weights)
        gap_v = wp.max(gap_v, wp.length(a - b))
    pu = wp.float64(0.0)
    pv = wp.float64(0.0)
    if gap_u < wp.float64(1.0e-6) * size:
        pu = u1 - u0
    if gap_v < wp.float64(1.0e-6) * size:
        pv = v1 - v0
    periods[s] = wp.vec2d(pu, pv)


@wp.func
def _analytic_point(
    kind: int,
    o: wp.vec3d,
    x: wp.vec3d,
    y: wp.vec3d,
    a: wp.vec3d,
    r0: wp.float64,
    r1: wp.float64,
    u: wp.float64,
    v: wp.float64,
):
    if kind == PLANE:
        return o + u * x + v * y
    if kind == CYLINDER:
        return o + r0 * (wp.cos(u) * x + wp.sin(u) * y) + v * a
    if kind == CONE:
        return o + (r0 + v * r1) * (wp.cos(u) * x + wp.sin(u) * y) + v * a
    if kind == SPHERE:
        cv = wp.cos(v)
        return o + r0 * (cv * wp.cos(u) * x + cv * wp.sin(u) * y + wp.sin(v) * a)
    rad = r0 + r1 * wp.cos(v)
    return o + rad * (wp.cos(u) * x + wp.sin(u) * y) + r1 * wp.sin(v) * a


@wp.func
def _sag(radius: wp.float64, step: wp.float64):
    return wp.abs(radius) * (
        wp.float64(1.0) - wp.cos(wp.min(wp.abs(step), wp.float64(3.141592653589793)) * wp.float64(0.5))
    )


@wp.kernel
def analytic_bounds(
    kinds: wp.array(dtype=wp.int32),
    origin: wp.array(dtype=wp.vec3d),
    x: wp.array(dtype=wp.vec3d),
    y: wp.array(dtype=wp.vec3d),
    axis: wp.array(dtype=wp.vec3d),
    params: wp.array(dtype=wp.vec2d),
    rng: wp.array(dtype=wp.vec4d),
    n: int,
    lo_out: wp.array(dtype=wp.vec3d),
    hi_out: wp.array(dtype=wp.vec3d),
):
    """Surface.bounds of an analytic face over its range: the surface on an (n + 1)^2 grid, padded
    by the chord sag of its circular directions and 1e-6 of the box."""
    f = wp.tid()
    kind = kinds[f]
    r = rng[f]
    r0 = params[f][0]
    r1 = params[f][1]
    du = (r[1] - r[0]) / wp.float64(n)
    dv = (r[3] - r[2]) / wp.float64(n)
    lo = wp.vec3d(wp.float64(1.0e300))
    hi = wp.vec3d(wp.float64(-1.0e300))
    for i in range(n + 1):
        u = r[0] + wp.float64(i) * du
        if i == n:
            u = r[1]
        for j in range(n + 1):
            v = r[2] + wp.float64(j) * dv
            if j == n:
                v = r[3]
            p = _analytic_point(kind, origin[f], x[f], y[f], axis[f], r0, r1, u, v)
            lo = wp.min(lo, p)
            hi = wp.max(hi, p)
    pad = wp.float64(0.0)
    if kind == CYLINDER:
        pad = _sag(r0, du)
    elif kind == SPHERE:
        pad = _sag(r0, du) + _sag(r0, dv)
    elif kind == CONE:
        pad = _sag(wp.max(wp.abs(r0 + r[2] * r1), wp.abs(r0 + r[3] * r1)), du)
    elif kind == TORUS:
        pad = _sag(r0 + r1, du) + _sag(r1, dv)
    pad += wp.float64(1.0e-6) * (wp.max(hi - lo) + wp.float64(1.0e-12))
    lo_out[f] = lo - wp.vec3d(pad)
    hi_out[f] = hi + wp.vec3d(pad)


# ---------------------------------------------------------------------------------------------
# NURBS surface -> rational Bezier spans -> flat sub-patches (loader.bezier_subpatches,
# split_elongated, to_bicubic and the primitive records of load_brep_prim)
# ---------------------------------------------------------------------------------------------

_mat8 = wp.types.matrix(shape=(MAX_ORDER, MAX_ORDER), dtype=wp.float64)
_vec16i = wp.types.vector(length=16, dtype=wp.int32)


@wp.struct
class Net:
    """A rational Bezier patch: homogeneous control points (x w, y w, z w, w), nu x nv of them."""

    x: _mat8
    y: _mat8
    z: _mat8
    w: _mat8
    nu: int
    nv: int


@wp.func
def _get(net: Net, i: int, j: int):
    return wp.vec4d(net.x[i, j], net.y[i, j], net.z[i, j], net.w[i, j])


@wp.func
def _euclid(net: Net, i: int, j: int):
    return wp.vec3d(net.x[i, j], net.y[i, j], net.z[i, j]) / net.w[i, j]


@wp.func
def _at(net: Net, axis: int, a: int, b: int):
    """Control point a along ``axis`` in line b of the other direction."""
    if axis == 0:
        return _get(net, a, b)
    return _get(net, b, a)


@wp.func
def _blossom(
    knots: wp.array(dtype=wp.float64),
    ko: int,
    span: int,
    k: int,
    r: int,
    a: wp.float64,
    b: wp.float64,
    local: Net,
    line: int,
    axis: int,
):
    """Bezier control point r of the curve's knot span [a, b]: the blossom at (a x (p - r), b x r)
    by de Boor with one parameter per level, from the span's p + 1 control points (line ``line``
    of ``local`` along ``axis``)."""
    p = k - 1
    dx = _vec_order()
    dy = _vec_order()
    dz = _vec_order()
    dw = _vec_order()
    for j in range(k):
        h = _at(local, axis, j, line)
        dx[j] = h[0]
        dy[j] = h[1]
        dz[j] = h[2]
        dw[j] = h[3]
    for lev in range(1, k):
        t = a
        if lev > p - r:
            t = b
        for jj in range(p, lev - 1, -1):
            g = span - p + jj  # global knot index of control point jj
            denom = knots[ko + g + p + 1 - lev] - knots[ko + g]
            alpha = wp.float64(0.0)
            if denom != wp.float64(0.0):
                alpha = (t - knots[ko + g]) / denom
            beta = wp.float64(1.0) - alpha
            dx[jj] = beta * dx[jj - 1] + alpha * dx[jj]
            dy[jj] = beta * dy[jj - 1] + alpha * dy[jj]
            dz[jj] = beta * dz[jj - 1] + alpha * dz[jj]
            dw[jj] = beta * dw[jj - 1] + alpha * dw[jj]
    return wp.vec4d(dx[p], dy[p], dz[p], dw[p])


@wp.func
def _span_net(
    s: int,
    su: int,
    sv: int,
    counts: wp.array2d(dtype=wp.int32),
    orders: wp.array2d(dtype=wp.int32),
    uk_off: wp.array(dtype=wp.int32),
    vk_off: wp.array(dtype=wp.int32),
    cv_off: wp.array(dtype=wp.int32),
    uknots: wp.array(dtype=wp.float64),
    vknots: wp.array(dtype=wp.float64),
    points: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
):
    """The rational Bezier patch of surface s over knot spans (su, sv)."""
    nv = counts[s, 1]
    ku = orders[s, 0]
    kv = orders[s, 1]
    local = Net()
    local.nu = ku
    local.nv = kv
    for i in range(ku):
        for j in range(kv):
            c = cv_off[s] + (su - ku + 1 + i) * nv + sv - kv + 1 + j
            w = weights[c]
            q = points[c]
            local.x[i, j] = q[0] * w
            local.y[i, j] = q[1] * w
            local.z[i, j] = q[2] * w
            local.w[i, j] = w
    a = uknots[uk_off[s] + su]
    b = uknots[uk_off[s] + su + 1]
    along_u = local
    for j in range(kv):
        for r in range(ku):
            h = _blossom(uknots, uk_off[s], su, ku, r, a, b, local, j, 0)
            along_u.x[r, j] = h[0]
            along_u.y[r, j] = h[1]
            along_u.z[r, j] = h[2]
            along_u.w[r, j] = h[3]
    a = vknots[vk_off[s] + sv]
    b = vknots[vk_off[s] + sv + 1]
    out = along_u
    for i in range(ku):
        for r in range(kv):
            h = _blossom(vknots, vk_off[s], sv, kv, r, a, b, along_u, i, 1)
            out.x[i, r] = h[0]
            out.y[i, r] = h[1]
            out.z[i, r] = h[2]
            out.w[i, r] = h[3]
    return out


@wp.func
def _flatness(net: Net, axis: int):
    """loader._flatness: the largest distance of control points from their line's end chord."""
    n = net.nu
    m = net.nv
    if axis == 1:
        n = net.nv
        m = net.nu
    deg = n - 1
    worst = wp.float64(0.0)
    if deg < 1:
        return worst
    step = wp.float64(1.0) / wp.float64(deg)
    for b in range(m):
        p0 = _at_euclid(net, axis, 0, b)
        p1 = _at_euclid(net, axis, deg, b)
        for a in range(n):
            t = wp.float64(a) * step
            if a == deg:
                t = wp.float64(1.0)
            chord = (wp.float64(1.0) - t) * p0 + t * p1
            worst = wp.max(worst, wp.length(_at_euclid(net, axis, a, b) - chord))
    return worst


@wp.func
def _at_euclid(net: Net, axis: int, a: int, b: int):
    if axis == 0:
        return _euclid(net, a, b)
    return _euclid(net, b, a)


@wp.func
def _extent(net: Net, axis: int):
    """loader._extent: the longest control polyline along ``axis``."""
    n = net.nu
    m = net.nv
    if axis == 1:
        n = net.nv
        m = net.nu
    longest = wp.float64(0.0)
    for b in range(m):
        total = wp.float64(0.0)
        for a in range(n - 1):
            total += wp.length(_at_euclid(net, axis, a + 1, b) - _at_euclid(net, axis, a, b))
        longest = wp.max(longest, total)
    return longest


@wp.func
def _half(net: Net, axis: int, upper: int):
    """loader._split_bezier at 0.5 along ``axis``: the lower (0) or upper (1) half."""
    n = net.nu
    m = net.nv
    if axis == 1:
        n = net.nv
        m = net.nu
    deg = n - 1
    out = net
    for b in range(m):
        wx = _vec_order()
        wy = _vec_order()
        wz = _vec_order()
        ww = _vec_order()
        for a in range(n):
            i = a
            j = b
            if axis == 1:
                i = b
                j = a
            wx[a] = net.x[i, j]
            wy[a] = net.y[i, j]
            wz[a] = net.z[i, j]
            ww[a] = net.w[i, j]
        for r in range(deg + 1):
            if r > 0:
                for a in range(deg - r + 1):
                    wx[a] = wp.float64(0.5) * (wx[a] + wx[a + 1])
                    wy[a] = wp.float64(0.5) * (wy[a] + wy[a + 1])
                    wz[a] = wp.float64(0.5) * (wz[a] + wz[a + 1])
                    ww[a] = wp.float64(0.5) * (ww[a] + ww[a + 1])
            src = 0
            dst = r
            if upper == 1:
                src = deg - r
                dst = deg - r
            i = dst
            j = b
            if axis == 1:
                i = b
                j = dst
            out.x[i, j] = wx[src]
            out.y[i, j] = wy[src]
            out.z[i, j] = wz[src]
            out.w[i, j] = ww[src]
    return out


@wp.func
def _elevate(net: Net, axis: int):
    """loader._elevate: degree + 1 along ``axis``, the same surface."""
    n = net.nu
    m = net.nv
    if axis == 1:
        n = net.nv
        m = net.nu
    out = net
    if axis == 0:
        out.nu = n + 1
    else:
        out.nv = n + 1
    for b in range(m):
        for i in range(n + 1):  # reads ``net``, writes ``out``
            h = wp.vec4d()
            if i == n:
                h = _at(net, axis, n - 1, b)
            elif i == 0:
                h = _at(net, axis, 0, b)
            else:
                a = wp.float64(i) / wp.float64(n)
                h = a * _at(net, axis, i - 1, b) + (wp.float64(1.0) - a) * _at(net, axis, i, b)
            r = i
            c = b
            if axis == 1:
                r = b
                c = i
            out.x[r, c] = h[0]
            out.y[r, c] = h[1]
            out.z[r, c] = h[2]
            out.w[r, c] = h[3]
    return out


@wp.func
def _halvings(leaf: Net, max_aspect: wp.float64, splits: int):
    """split_elongated's count and direction for ``leaf`` (0 halvings when not elongated)."""
    ls = _extent(leaf, 0)
    lt = _extent(leaf, 1)
    short = wp.min(ls, lt)
    long = wp.max(ls, lt)
    axis = 0
    if ls < lt:
        axis = 1
    count = int(0)
    if splits > 0 and short > wp.float64(0.0) and long > max_aspect * short:
        count = wp.min(splits, int(wp.ceil(wp.log2(long / (max_aspect * short)))))
    return count, axis


# ---------------------------------------------------------------------------------------------
# Trim loops in UV (loader._face_loops_uv for faces whose edge uses all have pcurves)
# ---------------------------------------------------------------------------------------------


MODE_CORNERS, MODE_PCURVE, MODE_PROJECTED = range(3)
MAX_CURVE_ORDER = 16  # pcurves and 3D edges (surfaces: loader_kernels.MAX_ORDER)
_vec_curve = wp.types.vector(length=MAX_CURVE_ORDER, dtype=wp.float64)
EDGE_NURBS, EDGE_LINE, EDGE_CIRCLE, EDGE_ELLIPSE = range(4)
_NAN = wp.constant(wp.float64(float("nan")))


@wp.struct
class Nurbs:
    """NURBS surfaces of the batch (see loader.Batch.ns_*)."""

    counts: wp.array2d(dtype=wp.int32)
    orders: wp.array2d(dtype=wp.int32)
    uk_off: wp.array(dtype=wp.int32)
    vk_off: wp.array(dtype=wp.int32)
    cv_off: wp.array(dtype=wp.int32)
    uknots: wp.array(dtype=wp.float64)
    vknots: wp.array(dtype=wp.float64)
    points: wp.array(dtype=wp.vec3d)
    weights: wp.array(dtype=wp.float64)


@wp.struct
class Faces:
    kind: wp.array(dtype=wp.int32)
    nurbs: wp.array(dtype=wp.int32)
    origin: wp.array(dtype=wp.vec3d)
    x: wp.array(dtype=wp.vec3d)
    y: wp.array(dtype=wp.vec3d)
    axis: wp.array(dtype=wp.vec3d)
    params: wp.array(dtype=wp.vec2d)
    rng: wp.array(dtype=wp.vec4d)
    period: wp.array(dtype=wp.vec2d)


@wp.struct
class Curves:
    """NURBS curves (pcurves in 2D, 3D edges in 3D: points as rows of a 2D array)."""

    count: wp.array(dtype=wp.int32)
    order: wp.array(dtype=wp.int32)
    cv_off: wp.array(dtype=wp.int32)
    knot_off: wp.array(dtype=wp.int32)
    points: wp.array2d(dtype=wp.float64)
    weights: wp.array(dtype=wp.float64)
    knots: wp.array(dtype=wp.float64)


@wp.struct
class Edges:
    kind: wp.array(dtype=wp.int32)
    rng: wp.array(dtype=wp.vec2d)
    a: wp.array(dtype=wp.vec3d)
    b: wp.array(dtype=wp.vec3d)
    c: wp.array(dtype=wp.vec3d)
    r: wp.array(dtype=wp.vec2d)
    nurbs: wp.array(dtype=wp.int32)


@wp.func
def face_point(faces: Faces, nurbs: Nurbs, f: int, u: wp.float64, v: wp.float64):
    """Surface.evaluate of face f at (u, v)."""
    k = faces.kind[f]
    if k == NURBS:
        return _surface_point(
            faces.nurbs[f],
            u,
            v,
            nurbs.counts,
            nurbs.orders,
            nurbs.uk_off,
            nurbs.vk_off,
            nurbs.cv_off,
            nurbs.uknots,
            nurbs.vknots,
            nurbs.points,
            nurbs.weights,
        )
    prm = faces.params[f]
    return _analytic_point(k, faces.origin[f], faces.x[f], faces.y[f], faces.axis[f], prm[0], prm[1], u, v)


@wp.func
def _curve_basis(knots: wp.array(dtype=wp.float64), ko: int, span: int, k: int, t: wp.float64):
    """Cox-de Boor basis values at t (loader._basis), for curve orders up to MAX_CURVE_ORDER."""
    basis = _vec_curve()
    left = _vec_curve()
    right = _vec_curve()
    basis[0] = wp.float64(1.0)
    for j in range(1, k):
        left[j] = t - knots[ko + span + 1 - j]
        right[j] = knots[ko + span + j] - t
        saved = wp.float64(0.0)
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = wp.float64(0.0)
            if denom != wp.float64(0.0):
                temp = basis[r] / denom
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    return basis


@wp.func
def _curve_point(curves: Curves, c: int, t: wp.float64):
    """NurbsCurve.evaluate of curve c at t: (x, y, z) (z = 0 for 2D curves)."""
    k = curves.order[c]
    span, tt = _span(curves.knots, curves.knot_off[c], curves.count[c], k, t)
    basis = _curve_basis(curves.knots, curves.knot_off[c], span, k, tt)
    first = curves.cv_off[c] + span - (k - 1)
    total = wp.float64(0.0)
    acc = wp.vec3d()
    dim = curves.points.shape[1]
    for r in range(k):
        w = curves.weights[first + r] * basis[r]
        total += w
        for d in range(dim):
            acc[d] = acc[d] + w * curves.points[first + r, d]
    return acc / total


@wp.func
def _linspace(a: wp.float64, b: wp.float64, n: int, i: int):
    """np.linspace(a, b, n)[i]."""
    if i == n - 1:
        return b
    return wp.float64(i) * ((b - a) / wp.float64(n - 1)) + a


@wp.func
def _invert_analytic(faces: Faces, f: int, p: wp.vec3d):
    """Surface.invert of an analytic face: (u, v), u NaN at a cone apex or sphere pole."""
    d = p - faces.origin[f]
    lx = wp.dot(d, faces.x[f])
    ly = wp.dot(d, faces.y[f])
    lz = wp.dot(d, faces.axis[f])
    r0 = faces.params[f][0]
    r1 = faces.params[f][1]
    k = faces.kind[f]
    if k == PLANE:
        return wp.vec2d(lx, ly)
    u = wp.atan2(ly, lx)
    if k == CYLINDER:
        return wp.vec2d(u, lz)
    if k == CONE:
        if r0 + lz * r1 < wp.float64(0.0):
            u = wp.atan2(-ly, -lx)
        if wp.sqrt(lx * lx + ly * ly) < wp.float64(1.0e-6) * (wp.abs(r0) + wp.abs(lz * r1) + wp.float64(1.0e-30)):
            u = _NAN
        return wp.vec2d(u, lz)
    if k == SPHERE:
        v = wp.asin(wp.clamp(lz / r0, wp.float64(-1.0), wp.float64(1.0)))
        if wp.sqrt(lx * lx + ly * ly) < wp.float64(1.0e-6) * wp.max(r0, wp.float64(1.0e-30)):
            u = _NAN
        return wp.vec2d(u, v)
    side = wp.float64(1.0)
    if lx * lx + ly * ly + lz * lz + (r0 - r1) * (r0 + r1) < wp.float64(0.0):
        side = wp.float64(-1.0)
    return wp.vec2d(wp.atan2(side * ly, side * lx), wp.atan2(lz, side * wp.sqrt(lx * lx + ly * ly) - r0))


_vec8 = wp.types.vector(length=8, dtype=wp.float64)


@wp.func
def _basis_ders(knots: wp.array(dtype=wp.float64), ko: int, span: int, k: int, t: wp.float64):
    """loader._basis with derivatives: values and first derivatives of the k basis functions."""
    p = k - 1
    basis = _vec8()
    left = _vec8()
    right = _vec8()
    lower = _vec8()
    basis[0] = wp.float64(1.0)
    lower[0] = wp.float64(1.0)
    for j in range(1, k):
        left[j] = t - knots[ko + span + 1 - j]
        right[j] = knots[ko + span + j] - t
        if j == p:
            for r in range(p):
                lower[r] = basis[r]
        saved = wp.float64(0.0)
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = wp.float64(0.0)
            if denom != wp.float64(0.0):
                temp = basis[r] / denom
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    deriv = _vec8()
    if p > 0:
        for r in range(k):
            if r > 0:
                denom = knots[ko + span + r] - knots[ko + span + r - p]
                if denom != wp.float64(0.0):
                    deriv[r] = deriv[r] + lower[r - 1] / denom
            if r < p:
                denom = knots[ko + span + r + 1] - knots[ko + span + r + 1 - p]
                if denom != wp.float64(0.0):
                    deriv[r] = deriv[r] - lower[r] / denom
            deriv[r] = deriv[r] * wp.float64(p)
    return basis, deriv


@wp.func
def _surface_derivs(nurbs: Nurbs, s: int, u: wp.float64, v: wp.float64):
    """NurbsSurface.evaluate(ders=True): the point and its partial derivatives."""
    nv = nurbs.counts[s, 1]
    ku = nurbs.orders[s, 0]
    kv = nurbs.orders[s, 1]
    su, tu = _span(nurbs.uknots, nurbs.uk_off[s], nurbs.counts[s, 0], ku, u)
    sv, tv = _span(nurbs.vknots, nurbs.vk_off[s], nv, kv, v)
    bu, dbu = _basis_ders(nurbs.uknots, nurbs.uk_off[s], su, ku, tu)
    bv, dbv = _basis_ders(nurbs.vknots, nurbs.vk_off[s], sv, kv, tv)
    a = wp.vec3d()
    au = wp.vec3d()
    av = wp.vec3d()
    ww = wp.float64(0.0)
    wu = wp.float64(0.0)
    wv = wp.float64(0.0)
    for i in range(ku):
        row = nurbs.cv_off[s] + (su - ku + 1 + i) * nv + sv - kv + 1
        for j in range(kv):
            w = nurbs.weights[row + j]
            pw = w * nurbs.points[row + j]
            a += bu[i] * bv[j] * pw
            au += dbu[i] * bv[j] * pw
            av += bu[i] * dbv[j] * pw
            ww += bu[i] * bv[j] * w
            wu += dbu[i] * bv[j] * w
            wv += bu[i] * dbv[j] * w
    point = a / ww
    return point, (au - wu * point) / ww, (av - wv * point) / ww


@wp.func
def _invert_nurbs(faces: Faces, nurbs: Nurbs, f: int, p: wp.vec3d):
    """Surface._invert_nurbs without a guess: the nearest of a 48 x 48 parameter grid, then 30
    Gauss-Newton steps on |S(u, v) - P|^2 clamped to the domain."""
    s = faces.nurbs[f]
    u0 = nurbs.uknots[nurbs.uk_off[s] + nurbs.orders[s, 0] - 1]
    u1 = nurbs.uknots[nurbs.uk_off[s] + nurbs.counts[s, 0]]
    v0 = nurbs.vknots[nurbs.vk_off[s] + nurbs.orders[s, 1] - 1]
    v1 = nurbs.vknots[nurbs.vk_off[s] + nurbs.counts[s, 1]]
    best = wp.float64(1.0e300)
    uv = wp.vec2d(u0, v0)
    for i in range(48):
        gu = _linspace(u0, u1, 48, i)
        for j in range(48):
            gv = _linspace(v0, v1, 48, j)
            q = face_point(faces, nurbs, f, gu, gv)
            dist = wp.length_sq(p - q)
            if dist < best:
                best = dist
                uv = wp.vec2d(gu, gv)
    for _ in range(30):
        pt, su, sv = _surface_derivs(nurbs, s, uv[0], uv[1])
        r = p - pt
        a = wp.dot(su, su)
        b = wp.dot(su, sv)
        c = wp.dot(sv, sv)
        gu = wp.dot(su, r)
        gv = wp.dot(sv, r)
        det = a * c - b * b
        if wp.abs(det) < wp.float64(1.0e-30):
            det = wp.float64(1.0e-30)
        uv = wp.vec2d(
            wp.clamp(uv[0] + (c * gu - b * gv) / det, u0, u1), wp.clamp(uv[1] + (a * gv - b * gu) / det, v0, v1)
        )
    return uv


@wp.func
def _edge_point(edges: Edges, curves3: Curves, g: int, t: wp.float64):
    k = edges.kind[g]
    if k == EDGE_NURBS:
        return _curve_point(curves3, edges.nurbs[g], t)
    if k == EDGE_LINE:
        return edges.a[g] + t * edges.b[g]
    r = edges.r[g]
    if k == EDGE_CIRCLE:
        return edges.a[g] + r[0] * (wp.cos(t) * edges.b[g] + wp.sin(t) * edges.c[g])
    return edges.a[g] + r[0] * wp.cos(t) * edges.b[g] + r[1] * wp.sin(t) * edges.c[g]


@wp.kernel
def use_points(
    use_first: wp.array(dtype=wp.int32),
    use_len: wp.array(dtype=wp.int32),
    use_mode: wp.array(dtype=wp.int32),
    use_src: wp.array(dtype=wp.int32),
    use_same: wp.array(dtype=wp.int32),
    use_face: wp.array(dtype=wp.int32),
    use_domain: wp.array(dtype=wp.vec2d),
    point_use: wp.array(dtype=wp.int32),
    faces: Faces,
    nurbs: Nurbs,
    pcurves: Curves,
    edges: Edges,
    curves3: Curves,
    poly: wp.array(dtype=wp.vec2d),
):
    """One point of an edge use's piece of its trim loop: a degree-1 pcurve's corner or chord
    midpoint, a pcurve sample (np.linspace over its domain) or a 3D edge sample inverted onto the
    face (reversed for edge uses against the edge)."""
    i = wp.tid()
    e = point_use[i]
    if e < 0:
        return  # a joining slot (join_pieces)
    k = i - use_first[e]
    n = use_len[e]
    mode = use_mode[e]
    out = wp.vec2d()
    if mode == MODE_CORNERS:
        c = use_src[e]
        base = pcurves.cv_off[c]
        h = k // 2
        q0 = wp.vec2d(pcurves.points[base + h, 0], pcurves.points[base + h, 1])
        if k % 2 == 0:
            out = q0
        else:
            q1 = wp.vec2d(pcurves.points[base + h + 1, 0], pcurves.points[base + h + 1, 1])
            out = wp.float64(0.5) * (q0 + q1)
    elif mode == MODE_PCURVE:
        dom = use_domain[e]
        p = _curve_point(pcurves, use_src[e], _linspace(dom[0], dom[1], n, k))
        out = wp.vec2d(p[0], p[1])
    else:
        j = k
        if use_same[e] == 0:
            j = n - 1 - k
        dom = use_domain[e]
        p = _edge_point(edges, curves3, use_src[e], _linspace(dom[0], dom[1], n, j))
        f = use_face[e]
        if faces.kind[f] == NURBS:
            out = _invert_nurbs(faces, nurbs, f, p)
        else:
            out = _invert_analytic(faces, f, p)
    poly[use_first[e] + k] = out


@wp.kernel
def fill_nan_pieces(
    first: wp.array(dtype=wp.int32),
    length: wp.array(dtype=wp.int32),
    poly: wp.array(dtype=wp.vec2d),
    degenerate: wp.array(dtype=wp.vec2i),
):
    """loader._fill_nan of a projected piece's u (apex, pole samples take their nearest valid
    neighbour's, the earlier one on ties), recording whether it starts and ends degenerate."""
    e = wp.tid()
    f0 = first[e]
    n = length[e]
    degenerate[e] = wp.vec2i(int(wp.isnan(poly[f0][0])), int(wp.isnan(poly[f0 + n - 1][0])))
    any_good = int(0)
    for i in range(n):
        if not wp.isnan(poly[f0 + i][0]):
            any_good = 1
    if any_good == 0:
        return
    for i in range(n):
        if wp.isnan(poly[f0 + i][0]):
            prev = int(-1)
            for j in range(i - 1, -1, -1):
                if not wp.isnan(poly[f0 + j][0]) and prev < 0:
                    prev = j
            nxt = int(-1)
            for j in range(i + 1, n):
                if not wp.isnan(poly[f0 + j][0]) and nxt < 0:
                    nxt = j
            pick = nxt
            if nxt < 0 or (prev >= 0 and i - prev < nxt - i):
                pick = prev
            p = poly[f0 + i]
            p[0] = poly[f0 + pick][0]
            poly[f0 + i] = p


@wp.kernel
def unwrap_steps(
    point_use: wp.array(dtype=wp.int32),
    use_first: wp.array(dtype=wp.int32),
    use_face: wp.array(dtype=wp.int32),
    faces: Faces,
    poly: wp.array(dtype=wp.vec2d),
    steps_u: wp.array(dtype=wp.int32),
    steps_v: wp.array(dtype=wp.int32),
):
    """loader._unwrap's rounded period jumps per point (0 at a piece's first point)."""
    i = wp.tid()
    e = point_use[i]
    su = int(0)
    sv = int(0)
    if e >= 0 and i > use_first[e]:
        per = faces.period[use_face[e]]
        d = poly[i] - poly[i - 1]
        if per[0] != wp.float64(0.0):
            su = int(wp.rint(d[0] / per[0]))
        if per[1] != wp.float64(0.0):
            sv = int(wp.rint(d[1] / per[1]))
    steps_u[i] = su
    steps_v[i] = sv


@wp.kernel
def unwrap_apply(
    point_use: wp.array(dtype=wp.int32),
    use_first: wp.array(dtype=wp.int32),
    use_face: wp.array(dtype=wp.int32),
    faces: Faces,
    acc_u: wp.array(dtype=wp.int32),
    acc_v: wp.array(dtype=wp.int32),
    poly: wp.array(dtype=wp.vec2d),
):
    """values - period * cumsum(jumps) within each piece, from the global inclusive scans."""
    i = wp.tid()
    e = point_use[i]
    if e < 0:
        return
    f0 = use_first[e]
    per = faces.period[use_face[e]]
    p = poly[i]
    if per[0] != wp.float64(0.0):
        p[0] = p[0] - per[0] * wp.float64(acc_u[i] - acc_u[f0])
    if per[1] != wp.float64(0.0):
        p[1] = p[1] - per[1] * wp.float64(acc_v[i] - acc_v[f0])
    poly[i] = p


@wp.kernel
def chain_pieces(
    face_uses: wp.array(dtype=wp.vec2i),
    loop_of_use: wp.array(dtype=wp.int32),
    use_first: wp.array(dtype=wp.int32),
    use_len: wp.array(dtype=wp.int32),
    use_edge: wp.array(dtype=wp.int32),
    use_projected: wp.array(dtype=wp.int32),
    degenerate: wp.array(dtype=wp.vec2i),
    face_ids: wp.array(dtype=wp.int32),
    faces: Faces,
    poly: wp.array(dtype=wp.vec2d),
    shift: wp.array(dtype=wp.vec4d),
    seam_at: wp.array(dtype=wp.float64),
):
    """loader._face_loops_uv's per-piece placement, one thread per face over its pieces: chained
    onto the previous piece's end across periods (by the u-range centre across a degenerate end),
    seams (an edge used twice by the face) a period from their other use. ``shift`` per piece:
    (chain du, chain dv, seam shift, seam dim), applied in that order."""
    t = wp.tid()
    f = face_ids[t]
    fu = face_uses[t]
    per = faces.period[f]
    pu = per[0]
    pv = per[1]
    rng = faces.rng[f]
    prev_loop = int(-1)
    prev_end = wp.vec2d()
    prev_deg = int(0)
    for e in range(fu[0], fu[1]):
        first = use_first[e]
        n = use_len[e]
        lp = loop_of_use[e]
        deg_start = int(0)
        deg_end = int(0)
        if use_projected[e] != 0:
            deg_start = degenerate[e][0]
            deg_end = degenerate[e][1]
        du = wp.float64(0.0)
        dv = wp.float64(0.0)
        if lp == prev_loop:
            if pu != wp.float64(0.0) and (deg_start != 0 or prev_deg != 0):
                lo = poly[first][0]
                hi = poly[first][0]
                for i in range(n):
                    lo = wp.min(lo, poly[first + i][0])
                    hi = wp.max(hi, poly[first + i][0])
                center = wp.float64(0.5) * (lo + hi)
                du = pu * wp.rint((wp.float64(0.5) * (rng[0] + rng[1]) - center) / pu)
            elif pu != wp.float64(0.0):
                du = pu * wp.rint((prev_end[0] - poly[first][0]) / pu)
            if pv != wp.float64(0.0):
                dv = pv * wp.rint((prev_end[1] - poly[first][1]) / pv)
        seam = wp.float64(0.0)
        dim = int(1)
        edge = use_edge[e]
        is_seam = int(0)
        other = int(-1)
        for e2 in range(fu[0], fu[1]):
            if e2 != e and use_edge[e2] == edge:
                is_seam = 1
                if e2 < e:
                    other = e2
        start = poly[first] + wp.vec2d(du, dv)
        if is_seam != 0:
            if pu != wp.float64(0.0):
                lo = poly[first][0] + du
                hi = lo
                for i in range(n):
                    x = poly[first + i][0] + du
                    lo = wp.min(lo, x)
                    hi = wp.max(hi, x)
                if hi - lo < wp.float64(1.0e-6) * pu:
                    dim = 0
            period_d = pv
            if dim == 0:
                period_d = pu
            if period_d != wp.float64(0.0) and other >= 0:
                if wp.abs(start[dim] - seam_at[other]) < wp.float64(0.5) * period_d:
                    seam = period_d
            at = start[dim] + seam
            seam_at[e] = at
        shift[e] = wp.vec4d(du, dv, seam, wp.float64(dim))
        end = poly[first + n - 1] + wp.vec2d(du, dv)
        if dim == 0:
            end = wp.vec2d(end[0] + seam, end[1])
        else:
            end = wp.vec2d(end[0], end[1] + seam)
        prev_end = end
        prev_deg = deg_end
        prev_loop = lp


@wp.kernel
def apply_shifts(
    point_use: wp.array(dtype=wp.int32),
    shift: wp.array(dtype=wp.vec4d),
    poly: wp.array(dtype=wp.vec2d),
):
    i = wp.tid()
    e = point_use[i]
    if e < 0:
        return
    s = shift[e]
    p = poly[i]
    p = wp.vec2d(p[0] + s[0], p[1] + s[1])
    if s[2] != wp.float64(0.0):
        if s[3] == wp.float64(0.0):
            p = wp.vec2d(p[0] + s[2], p[1])
        else:
            p = wp.vec2d(p[0], p[1] + s[2])
    poly[i] = p


@wp.kernel
def join_pieces(gap: wp.array(dtype=wp.int32), poly: wp.array(dtype=wp.vec2d)):
    """The midpoint between consecutive pieces of a loop."""
    g = gap[wp.tid()]
    poly[g] = wp.float64(0.5) * (poly[g - 1] + poly[g + 1])


@wp.kernel
def close_loops(
    loop_face: wp.array(dtype=wp.int32),
    loop_points: wp.array(dtype=wp.vec2i),
    loop_has_nan: wp.array(dtype=wp.int32),
    faces: Faces,
    nurbs: Nurbs,
    poly: wp.array(dtype=wp.vec2d),
    loop_open: wp.array(dtype=wp.int32),
    loop_box: wp.array(dtype=wp.vec4d),
):
    """Per loop: NaN u filled along the loop (poles), open or closed (a loop wrapping along a
    degenerate line closes through it), and the shift by whole periods that makes it overlap the
    face's range (applied; ``loop_box`` its final (u, v) box)."""
    li = wp.tid()
    f = loop_face[li]
    lp = loop_points[li]
    first = lp[0]
    n = lp[1]
    if loop_has_nan[li] != 0:
        for i in range(n):
            if wp.isnan(poly[first + i][0]):
                prev = int(-1)
                for j in range(i - 1, -1, -1):
                    if not wp.isnan(poly[first + j][0]) and prev < 0:
                        prev = j
                nxt = int(-1)
                for j in range(i + 1, n):
                    if not wp.isnan(poly[first + j][0]) and nxt < 0:
                        nxt = j
                if prev >= 0 or nxt >= 0:
                    pick = nxt
                    if nxt < 0 or (prev >= 0 and i - prev < nxt - i):
                        pick = prev
                    p = poly[first + i]
                    p[0] = poly[first + pick][0]
                    poly[first + i] = p
    per = faces.period[f]
    rng = faces.rng[f]
    p0 = poly[first]
    p1 = poly[first + n - 1]
    delta = p1 - p0
    is_open = int(0)
    if (per[0] != wp.float64(0.0) and wp.abs(delta[0]) > wp.float64(0.5) * per[0]) or (
        per[1] != wp.float64(0.0) and wp.abs(delta[1]) > wp.float64(0.5) * per[1]
    ):
        mid = wp.float64(0.5) * (p0 + p1)
        ea = face_point(faces, nurbs, f, p0[0], p0[1])
        eb = face_point(faces, nurbs, f, mid[0], mid[1])
        lo = wp.vec3d(wp.float64(1.0e300))
        hi = wp.vec3d(wp.float64(-1.0e300))
        for i in range(n):
            q = poly[first + i]
            pt = face_point(faces, nurbs, f, q[0], q[1])
            lo = wp.min(lo, pt)
            hi = wp.max(hi, pt)
        scale = wp.max(hi - lo) + wp.float64(1.0e-30)
        if wp.length(ea - eb) > wp.float64(1.0e-7) * scale:
            is_open = 1
    lo2 = poly[first]
    hi2 = poly[first]
    for i in range(n):
        lo2 = wp.min(lo2, poly[first + i])
        hi2 = wp.max(hi2, poly[first + i])
    center = wp.float64(0.5) * (lo2 + hi2)
    du = wp.float64(0.0)
    dv = wp.float64(0.0)
    if per[0] != wp.float64(0.0):
        du = per[0] * wp.rint((wp.float64(0.5) * (rng[0] + rng[1]) - center[0]) / per[0])
    if per[1] != wp.float64(0.0):
        dv = per[1] * wp.rint((wp.float64(0.5) * (rng[2] + rng[3]) - center[1]) / per[1])
    if du != wp.float64(0.0) or dv != wp.float64(0.0):
        for i in range(n):
            q = poly[first + i]
            poly[first + i] = wp.vec2d(q[0] + du, q[1] + dv)
    loop_open[li] = is_open
    loop_box[li] = wp.vec4d(lo2[0] + du, hi2[0] + du, lo2[1] + dv, hi2[1] + dv)


# ---------------------------------------------------------------------------------------------
# Trim chords and slabs (loader._build_trim, _trims_range)
# ---------------------------------------------------------------------------------------------


@wp.func
def _upper(offsets: wp.array(dtype=wp.int32), n: int, x: int):
    """The index i with offsets[i] <= x < offsets[i + 1] (offsets ascending, n + 1 entries)."""
    lo = int(0)
    hi = n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if offsets[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


@wp.kernel
def chords(
    poly_chords: wp.array(dtype=wp.int32),
    n_polys: int,
    poly_per_copy: wp.array(dtype=wp.int32),
    poly_first: wp.array(dtype=wp.int32),
    poly_len: wp.array(dtype=wp.int32),
    poly_closed: wp.array(dtype=wp.int32),
    poly_face: wp.array(dtype=wp.int32),
    face_period: wp.array(dtype=wp.vec2d),
    face_swap: wp.array(dtype=wp.int32),
    face_lo_hi: wp.array(dtype=wp.vec2d),
    points: wp.array(dtype=wp.vec2d),
    segments: wp.array(dtype=wp.vec4d),
    bulges: wp.array(dtype=wp.float64),
    span: wp.array(dtype=wp.vec2d),
    state: wp.array(dtype=wp.int32),
):
    """One chord copy of loader._build_trim (polys of a face: closed then open; per poly its period
    copies, u shifts outer, v inner; per copy its chords): chord, bulge, swap, a-span grown by the
    bulge, ``state`` 1 kept, 2 vertical (no a-extent), 0 outside the face's range."""
    i = wp.tid()
    pl = _upper(poly_chords, n_polys, i)
    within = i - poly_chords[pl]
    per_copy = poly_per_copy[pl]
    copy = within // per_copy
    k = 2 * (within - copy * per_copy)
    f = poly_face[pl]
    per = face_period[f]
    nv = int(1)
    if per[1] != wp.float64(0.0):
        nv = 3
    cu = copy // nv
    cv = copy - cu * nv
    su = wp.float64(0.0)
    sv = wp.float64(0.0)
    if per[0] != wp.float64(0.0):
        su = wp.float64(cu - 1) * per[0]
    if per[1] != wp.float64(0.0):
        sv = wp.float64(cv - 1) * per[1]
    first = poly_first[pl]
    n = poly_len[pl]
    p0 = points[first + k]
    pm = wp.vec2d()
    p1 = wp.vec2d()
    if poly_closed[pl] != 0 and k + 1 >= n:
        pm = wp.float64(0.5) * (points[first + n - 1] + points[first])
        p1 = points[first]
    else:
        pm = points[first + k + 1]
        p1 = points[first + k + 2]
    chord = p1 - p0
    length = wp.sqrt(chord[0] * chord[0] + chord[1] * chord[1])
    offset = pm - p0
    bulge = wp.float64(0.0)
    if length > wp.float64(0.0):
        bulge = (chord[0] * offset[1] - chord[1] * offset[0]) / length
    seg = wp.vec4d(p0[0] + su, p0[1] + sv, p1[0] + su, p1[1] + sv)
    if face_swap[f] != 0:
        seg = wp.vec4d(seg[1], seg[0], seg[3], seg[2])
        bulge = -bulge
    lh = face_lo_hi[f]
    width = wp.max(lh[1] - lh[0], wp.float64(1.0e-12))
    reach = wp.abs(bulge)
    a = wp.min(seg[0], seg[2]) - reach
    b = wp.max(seg[0], seg[2]) + reach
    segments[i] = seg
    bulges[i] = bulge
    span[i] = wp.vec2d(a, b)
    st = int(0)
    if b >= lh[0] - wp.float64(1.0e-9) * width and a <= lh[1] + wp.float64(1.0e-9) * width:
        st = 2
        if b > a:
            st = 1
    state[i] = st


@wp.kernel
def flag_state(state: wp.array(dtype=wp.int32), value: int, out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = int(state[i] == value)


@wp.kernel
def compact_chords(
    state: wp.array(dtype=wp.int32),
    keep_scan: wp.array(dtype=wp.int32),
    vert_scan: wp.array(dtype=wp.int32),
    poly_chords: wp.array(dtype=wp.int32),
    n_polys: int,
    poly_face: wp.array(dtype=wp.int32),
    segments: wp.array(dtype=wp.vec4d),
    bulges: wp.array(dtype=wp.float64),
    span: wp.array(dtype=wp.vec2d),
    kept_seg: wp.array(dtype=wp.vec4d),
    kept_bulge: wp.array(dtype=wp.float64),
    kept_span: wp.array(dtype=wp.vec2d),
    kept_face: wp.array(dtype=wp.int32),
    vertical: wp.array(dtype=wp.vec4d),
):
    """Kept chords and verticals ((face, a, lowest c, highest c)) in order (exclusive positions from
    inclusive scans)."""
    i = wp.tid()
    st = state[i]
    if st == 0:
        return
    f = poly_face[_upper(poly_chords, n_polys, i)]
    s = segments[i]
    if st == 1:
        j = keep_scan[i] - 1
        kept_seg[j] = s
        kept_bulge[j] = bulges[i]
        kept_span[j] = span[i]
        kept_face[j] = f
    else:
        j = vert_scan[i] - 1
        vertical[j] = wp.vec4d(wp.float64(f), s[0], wp.min(s[1], s[3]), wp.max(s[1], s[3]))


@wp.kernel
def range_test(
    kept_seg: wp.array(dtype=wp.vec4d),
    kept_bulge: wp.array(dtype=wp.float64),
    kept_face: wp.array(dtype=wp.int32),
    face_swap: wp.array(dtype=wp.int32),
    face_rng: wp.array(dtype=wp.vec4d),
    off_side: wp.array(dtype=wp.int32),
):
    """loader._trims_range: flags the faces with a chord that is curved or not along one side."""
    i = wp.tid()
    f = kept_face[i]
    r = face_rng[f]
    a_lo = r[0]
    a_hi = r[1]
    c_lo = r[2]
    c_hi = r[3]
    if face_swap[f] != 0:
        a_lo = r[2]
        a_hi = r[3]
        c_lo = r[0]
        c_hi = r[1]
    ea = wp.float64(1.0e-6) * wp.max(a_hi - a_lo, wp.float64(1.0e-12))
    ec = wp.float64(1.0e-6) * wp.max(c_hi - c_lo, wp.float64(1.0e-12))
    s = kept_seg[i]
    on_side = (
        (wp.abs(s[0] - a_lo) <= ea and wp.abs(s[2] - a_lo) <= ea)
        or (wp.abs(s[0] - a_hi) <= ea and wp.abs(s[2] - a_hi) <= ea)
        or (wp.abs(s[1] - c_lo) <= ec and wp.abs(s[3] - c_lo) <= ec)
        or (wp.abs(s[1] - c_hi) <= ec and wp.abs(s[3] - c_hi) <= ec)
    )
    if not (on_side and wp.abs(kept_bulge[i]) <= wp.min(ea, ec)):
        wp.atomic_max(off_side, f, 1)


@wp.kernel
def slab_reps(
    kept_span: wp.array(dtype=wp.vec2d),
    kept_face: wp.array(dtype=wp.int32),
    face_lo_hi: wp.array(dtype=wp.vec2d),
    face_rank: wp.array(dtype=wp.int32),
    num_slabs: int,
    first_slab: wp.array(dtype=wp.int32),
    reps: wp.array(dtype=wp.int32),
):
    """The slabs a kept chord's a-span covers: first and count."""
    i = wp.tid()
    lh = face_lo_hi[kept_face[i]]
    if face_rank[kept_face[i]] < 0:  # the face's trims bound its range: no slab test
        first_slab[i] = 0
        reps[i] = 0
        return
    width = wp.max(lh[1] - lh[0], wp.float64(1.0e-12))
    sp = kept_span[i]
    first = wp.clamp(int(wp.floor((sp[0] - lh[0]) / width * wp.float64(num_slabs))), 0, num_slabs - 1)
    last = wp.clamp(int(wp.floor((sp[1] - lh[0]) / width * wp.float64(num_slabs))), 0, num_slabs - 1)
    first_slab[i] = first
    reps[i] = last - first + 1


@wp.kernel
def slab_pairs(
    rep_scan: wp.array(dtype=wp.int32),
    n_kept: int,
    first_slab: wp.array(dtype=wp.int32),
    kept_face: wp.array(dtype=wp.int32),
    face_rank: wp.array(dtype=wp.int32),
    num_slabs: int,
    keys: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.int32),
    histogram: wp.array(dtype=wp.int32),
):
    """One (chord, slab) pair: key (face's rank among trimmed faces, slab), value the chord."""
    p = wp.tid()
    c = _upper(rep_scan, n_kept, p)
    slab = first_slab[c] + p - rep_scan[c]
    key = face_rank[kept_face[c]] * num_slabs + slab
    keys[p] = key
    values[p] = c
    wp.atomic_add(histogram, key, 1)


@wp.kernel
def gather_int(src: wp.array(dtype=wp.int32), index: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    j = index[i]
    out[i] = wp.where(j > 0, src[j - 1], 0)


# ---------------------------------------------------------------------------------------------
# NURBS faces -> flat rational Bezier patches, level by level (loader.bezier_subpatches,
# split_elongated, the culls, to_bicubic and the primitive records)
# ---------------------------------------------------------------------------------------------

NET = 64  # control points per stored patch (8 x 8)


@wp.func
def load_net(nets: wp.array(dtype=wp.vec4d), slot: int, size: wp.vec2i):
    net = Net()
    net.nu = size[0]
    net.nv = size[1]
    for i in range(size[0]):
        for j in range(size[1]):
            h = nets[slot * NET + i * 8 + j]
            net.x[i, j] = h[0]
            net.y[i, j] = h[1]
            net.z[i, j] = h[2]
            net.w[i, j] = h[3]
    return net


@wp.func
def store_net(nets: wp.array(dtype=wp.vec4d), slot: int, net: Net):
    for i in range(net.nu):
        for j in range(net.nv):
            nets[slot * NET + i * 8 + j] = wp.vec4d(net.x[i, j], net.y[i, j], net.z[i, j], net.w[i, j])


@wp.struct
class Nodes:
    """Patches of one subdivision level: net slot = index; per node its span, rectangle, size,
    depth-first sort key (upper halves first) and depth."""

    nets: wp.array(dtype=wp.vec4d)
    span: wp.array(dtype=wp.int32)
    rect: wp.array(dtype=wp.vec4d)
    size: wp.array(dtype=wp.vec2i)
    key: wp.array(dtype=wp.int32)
    depth: wp.array(dtype=wp.int32)


@wp.kernel
def root_nets(
    span_surface: wp.array(dtype=wp.int32),
    span_knots: wp.array(dtype=wp.vec2i),
    nurbs: Nurbs,
    out: Nodes,
):
    """The rational Bezier patch of each knot span (blossoming, loader_kernels._span_net)."""
    t = wp.tid()
    s = span_surface[t]
    sk = span_knots[t]
    net = _span_net(
        s,
        sk[0],
        sk[1],
        nurbs.counts,
        nurbs.orders,
        nurbs.uk_off,
        nurbs.vk_off,
        nurbs.cv_off,
        nurbs.uknots,
        nurbs.vknots,
        nurbs.points,
        nurbs.weights,
    )
    store_net(out.nets, t, net)
    out.span[t] = t
    out.rect[t] = wp.vec4d(
        nurbs.uknots[nurbs.uk_off[s] + sk[0]],
        nurbs.uknots[nurbs.uk_off[s] + sk[0] + 1],
        nurbs.vknots[nurbs.vk_off[s] + sk[1]],
        nurbs.vknots[nurbs.vk_off[s] + sk[1] + 1],
    )
    out.size[t] = wp.vec2i(net.nu, net.nv)
    out.key[t] = 0
    out.depth[t] = 0


@wp.kernel
def decide_nodes(
    nodes: Nodes,
    tol: wp.array(dtype=wp.float64),
    span_prim: wp.array(dtype=wp.int32),
    max_depth: int,
    split: wp.array(dtype=wp.int32),
    axis: wp.array(dtype=wp.int32),
):
    """bezier_subpatches's test: split across the less flat direction (u on ties), or a leaf."""
    n = wp.tid()
    net = load_net(nodes.nets, n, nodes.size[n])
    du = _flatness(net, 0)
    dv = _flatness(net, 1)
    s = int(0)
    if nodes.depth[n] < max_depth and wp.max(du, dv) > tol[span_prim[nodes.span[n]]]:
        s = 1
    split[n] = s
    axis[n] = wp.where(du >= dv, 0, 1)


@wp.kernel
def split_nodes(
    nodes: Nodes,
    split: wp.array(dtype=wp.int32),
    split_scan: wp.array(dtype=wp.int32),
    axis: wp.array(dtype=wp.int32),
    max_depth: int,
    out: Nodes,
):
    """The two halves of a splitting node into the next level (children 2r, 2r + 1)."""
    n = wp.tid()
    if split[n] == 0:
        return
    r = split_scan[n] - 1
    net = load_net(nodes.nets, n, nodes.size[n])
    ax = axis[n]
    rect = nodes.rect[n]
    d = nodes.depth[n]
    for upper in range(2):
        child = _half(net, ax, upper)
        c = 2 * r + upper
        store_net(out.nets, c, child)
        cr = rect
        if ax == 0:
            mid = wp.float64(0.5) * (rect[0] + rect[1])
            if upper == 0:
                cr = wp.vec4d(rect[0], mid, rect[2], rect[3])
            else:
                cr = wp.vec4d(mid, rect[1], rect[2], rect[3])
        else:
            mid = wp.float64(0.5) * (rect[2] + rect[3])
            if upper == 0:
                cr = wp.vec4d(rect[0], rect[1], rect[2], mid)
            else:
                cr = wp.vec4d(rect[0], rect[1], mid, rect[3])
        out.rect[c] = cr
        out.span[c] = nodes.span[n]
        out.size[c] = nodes.size[n]
        out.depth[c] = d + 1
        # depth first, upper halves first: the lower half sorts after the whole upper subtree
        out.key[c] = nodes.key[n] | ((1 - upper) << (max_depth - 1 - d))


@wp.kernel
def collect_leaves(
    nodes: Nodes,
    split: wp.array(dtype=wp.int32),
    leaf_scan: wp.array(dtype=wp.int32),
    base: int,
    max_depth: int,
    leaves: Nodes,
    sort_key: wp.array(dtype=wp.int64),
    sort_value: wp.array(dtype=wp.int32),
):
    n = wp.tid()
    if split[n] != 0:
        return
    j = base + leaf_scan[n] - 1
    store_net(leaves.nets, j, load_net(nodes.nets, n, nodes.size[n]))
    leaves.span[j] = nodes.span[n]
    leaves.rect[j] = nodes.rect[n]
    leaves.size[j] = nodes.size[n]
    leaves.key[j] = nodes.key[n]
    leaves.depth[j] = nodes.depth[n]
    sort_key[j] = wp.int64(nodes.span[n]) * wp.int64(1 << max_depth) + wp.int64(nodes.key[n])
    sort_value[j] = j


@wp.kernel
def leaf_halvings(
    leaves: Nodes,
    order: wp.array(dtype=wp.int32),
    span_face: wp.array(dtype=wp.int32),
    face_trimmed: wp.array(dtype=wp.int32),
    max_aspect: wp.float64,
    splits: int,
    count: wp.array(dtype=wp.int32),
    axis: wp.array(dtype=wp.int32),
):
    """split_elongated's halvings of each leaf (in sorted order), on trimmed faces only."""
    i = wp.tid()
    leaf = order[i]
    c = int(0)
    ax = int(0)
    if face_trimmed[span_face[leaves.span[leaf]]] != 0:
        net = load_net(leaves.nets, leaf, leaves.size[leaf])
        c, ax = _halvings(net, max_aspect, splits)
    count[i] = 1 << c
    axis[i] = ax + 2 * c  # axis in bit 0, the number of halvings above


@wp.func
def _outside_trim(
    rect: wp.vec4d, swap: int, first: int, end: int, segs: wp.array(dtype=wp.vec4d), bulges: wp.array(dtype=wp.float64)
):
    """loader._patch_outside_trim against the face's chords (rounded to float32 like the device's)."""
    if end <= first:
        return False
    a0 = rect[0]
    a1 = rect[1]
    c0 = rect[2]
    c1 = rect[3]
    if swap != 0:
        a0 = rect[2]
        a1 = rect[3]
        c0 = rect[0]
        c1 = rect[1]
    scale = wp.max(wp.max(wp.float64(1.0), wp.max(wp.abs(a0), wp.abs(a1))), wp.max(wp.abs(c0), wp.abs(c1)))
    for k in range(first, end):
        s = segs[k]
        for q in range(4):
            scale = wp.max(scale, wp.abs(wp.float64(wp.float32(s[q]))))
    slack = wp.float64(32.0) * wp.float64(1.1920928955078125e-07) * scale
    ea = wp.float64(1.0e-4) * (a1 - a0) + slack
    ec = wp.float64(1.0e-4) * (c1 - c0) + slack
    lo_a = a0 - ea
    lo_c = c0 - ec
    hi_a = a1 + ea
    hi_c = c1 + ec
    for k in range(first, end):
        s = segs[k]
        x0 = wp.float64(wp.float32(s[0]))
        x2 = wp.float64(wp.float32(s[2]))
        if (x0 >= lo_a and x0 <= hi_a) or (x2 >= lo_a and x2 <= hi_a):
            return False
    for k in range(first, end):
        s = segs[k]
        x0 = wp.float64(wp.float32(s[0]))
        y0 = wp.float64(wp.float32(s[1]))
        x1 = wp.float64(wp.float32(s[2]))
        y1 = wp.float64(wp.float32(s[3]))
        reach = wp.abs(wp.float64(wp.float32(bulges[k]))) + slack
        if (
            wp.max(x0, x1) + reach >= lo_a
            and wp.min(x0, x1) - reach <= hi_a
            and wp.max(y0, y1) + reach >= lo_c
            and wp.min(y0, y1) - reach <= hi_c
        ):
            return False
    a = wp.float64(0.5) * (lo_a + hi_a)
    c = wp.float64(0.5) * (lo_c + hi_c)
    above = int(0)
    for k in range(first, end):
        s = segs[k]
        x0 = wp.float64(wp.float32(s[0]))
        y0 = wp.float64(wp.float32(s[1]))
        x1 = wp.float64(wp.float32(s[2]))
        y1 = wp.float64(wp.float32(s[3]))
        if (x0 <= a) != (x1 <= a):
            if y0 + (a - x0) * (y1 - y0) / (x1 - x0) > c:
                above += 1
    return above % 2 == 0


@wp.kernel
def emit_pieces(
    leaves: Nodes,
    order: wp.array(dtype=wp.int32),
    piece_scan: wp.array(dtype=wp.int32),
    n_leaves: int,
    halvings: wp.array(dtype=wp.int32),
    span_face: wp.array(dtype=wp.int32),
    span_prim: wp.array(dtype=wp.int32),
    face_rng: wp.array(dtype=wp.vec4d),
    face_cull: wp.array(dtype=wp.vec2i),
    face_swap: wp.array(dtype=wp.int32),
    segs: wp.array(dtype=wp.vec4d),
    bulges: wp.array(dtype=wp.float64),
    diag: wp.array(dtype=wp.float64),
    fill: int,
    keep: wp.array(dtype=wp.int32),
    cv_count: wp.array(dtype=wp.int32),
    keep_scan: wp.array(dtype=wp.int32),
    cv_scan: wp.array(dtype=wp.int32),
    out_face: wp.array(dtype=wp.int32),
    out_rect: wp.array(dtype=wp.vec4d),
    out_degree: wp.array(dtype=wp.vec2i),
    out_bounds: wp.array(dtype=wp.vec3d),
    out_tol: wp.array(dtype=wp.float64),
    out_cv: wp.array(dtype=wp.vec4d),
    out_culled: wp.array(dtype=wp.int32),
    error: wp.array(dtype=wp.int32),
):
    """One piece of split_elongated of a sorted leaf: outside the face's range or trim -> dropped,
    bicubic elevation of degree <= 3, then (``fill`` 1) its record at the scanned position."""
    p = wp.tid()
    i = _upper(piece_scan, n_leaves, p)
    k = p - piece_scan[i]
    leaf = order[i]
    h = halvings[i]
    ax = h % 2
    count = h // 2
    net = load_net(leaves.nets, leaf, leaves.size[leaf])
    r = leaves.rect[leaf]
    for level in range(count):
        upper = (k >> (count - 1 - level)) & 1
        net = _half(net, ax, upper)
        if ax == 0:
            mid = wp.float64(0.5) * (r[0] + r[1])
            if upper == 0:
                r = wp.vec4d(r[0], mid, r[2], r[3])
            else:
                r = wp.vec4d(mid, r[1], r[2], r[3])
        else:
            mid = wp.float64(0.5) * (r[2] + r[3])
            if upper == 0:
                r = wp.vec4d(r[0], r[1], r[2], mid)
            else:
                r = wp.vec4d(r[0], r[1], mid, r[3])
    sp = leaves.span[leaf]
    f = span_face[sp]
    u = face_rng[f]
    if fill == 0:
        kept = int(1)
        if r[1] < u[0] or r[0] > u[1] or r[3] < u[2] or r[2] > u[3]:
            kept = 0
        elif _outside_trim(r, face_swap[f], face_cull[f][0], face_cull[f][1], segs, bulges):
            kept = 0
            wp.atomic_add(out_culled, f, 1)
        nu = net.nu
        nv = net.nv
        if nu <= 4 and nv <= 4:
            nu = 4
            nv = 4
        keep[p] = kept
        cv_count[p] = kept * nu * nv
        return
    if keep[p] == 0:
        return
    if net.nu <= 4 and net.nv <= 4:
        while net.nu < 4:
            net = _elevate(net, 0)
        while net.nv < 4:
            net = _elevate(net, 1)
    j = keep_scan[p] - 1
    at = cv_scan[p] - cv_count[p]
    lo = wp.vec3d(wp.float64(1.0e300))
    hi = wp.vec3d(wp.float64(-1.0e300))
    for a in range(net.nu):
        for b in range(net.nv):
            hw = wp.vec4d(net.x[a, b], net.y[a, b], net.z[a, b], net.w[a, b])
            if hw[3] <= wp.float64(0.0):
                error[0] = 1
            out_cv[at + a * net.nv + b] = hw
            e = _euclid(net, a, b)
            lo = wp.min(lo, e)
            hi = wp.max(hi, e)
    dg = diag[span_prim[sp]]
    pad = wp.float64(1.0e-6) * dg
    out_bounds[2 * j] = lo - wp.vec3d(pad)
    out_bounds[2 * j + 1] = hi + wp.vec3d(pad)
    out_face[j] = f
    out_rect[j] = r
    out_degree[j] = wp.vec2i(net.nu - 1, net.nv - 1)
    out_tol[j] = wp.float64(1.0e-5) * wp.length(hi - lo) + wp.float64(1.0e-7) * dg


@wp.kernel
def plane_outlines(
    faces_in: wp.array(dtype=wp.int32),
    face_loops: wp.array(dtype=wp.vec2i),
    loop_points: wp.array(dtype=wp.vec2i),
    poly: wp.array(dtype=wp.vec2d),
    seg_range: wp.array(dtype=wp.vec2i),
    bulges: wp.array(dtype=wp.float64),
    faces: Faces,
    lo: wp.array(dtype=wp.vec3d),
    hi: wp.array(dtype=wp.vec3d),
):
    """A trimmed plane's box from its trim loops (all their points on the plane) padded by its
    largest chord bulge, clipped to its range box (load_brep_prim's plane outline)."""
    t = wp.tid()
    f = faces_in[t]
    blo = lo[t]
    bhi = hi[t]
    olo = wp.vec3d(wp.float64(1.0e300))
    ohi = wp.vec3d(wp.float64(-1.0e300))
    fl = face_loops[t]
    for li in range(fl[0], fl[1]):
        lp = loop_points[li]
        for i in range(lp[1]):
            q = poly[lp[0] + i]
            pt = faces.origin[f] + q[0] * faces.x[f] + q[1] * faces.y[f]
            olo = wp.min(olo, pt)
            ohi = wp.max(ohi, pt)
    bulge = wp.float64(0.0)
    sr = seg_range[t]
    for k in range(sr[0], sr[1]):
        bulge = wp.max(bulge, wp.abs(bulges[k]))
    pad = bulge + wp.float64(1.0e-6) * (wp.max(bhi - blo) + wp.float64(1.0e-12))
    lo[t] = wp.max(blo, olo - wp.vec3d(pad))
    hi[t] = wp.min(bhi, ohi + wp.vec3d(pad))


@wp.kernel
def evaluate_faces(
    faces: Faces,
    nurbs: Nurbs,
    face: wp.array(dtype=wp.int32),
    uv: wp.array(dtype=wp.vec2d),
    out: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    q = uv[i]
    out[i] = face_point(faces, nurbs, face[i], q[0], q[1])
