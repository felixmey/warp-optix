# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of the BRep loader (``loader.py``): each launch handles every face, curve or patch of
a prim, on any Warp device. Loader workers run them on the CPU; this module needs only Warp and NumPy
(the loader loads it by path, so workers do not import the warp_optix package).

The arithmetic follows the loader's NumPy reference (``NurbsCurve.evaluate``, ``Surface.bounds``,
``Surface.periods``) operation for operation; transcendental functions may differ in the last bit.
"""

from __future__ import annotations

import numpy as np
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


@wp.kernel
def evaluate_curves(
    curve_of: wp.array(dtype=wp.int32),
    params: wp.array(dtype=wp.float64),
    orders: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    knot_off: wp.array(dtype=wp.int32),
    cv_off: wp.array(dtype=wp.int32),
    knots: wp.array(dtype=wp.float64),
    points: wp.array2d(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
    out: wp.array2d(dtype=wp.float64),
):
    """One sample of one curve, as NurbsCurve.evaluate computes it."""
    i = wp.tid()
    c = curve_of[i]
    k = orders[c]
    span, t = _span(knots, knot_off[c], counts[c], k, params[i])
    basis = _basis(knots, knot_off[c], span, k, t)
    first = cv_off[c] + span - (k - 1)
    total = wp.float64(0.0)
    for d in range(out.shape[1]):
        out[i, d] = wp.float64(0.0)
    for r in range(k):
        w = weights[first + r] * basis[r]
        total += w
        for d in range(out.shape[1]):
            out[i, d] += w * points[first + r, d]
    for d in range(out.shape[1]):
        out[i, d] = out[i, d] / total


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
def _axis(net: Net):
    """The subdivision direction: the one with the larger flatness (u on ties)."""
    if _flatness(net, 0) >= _flatness(net, 1):
        return 0
    return 1


@wp.func
def _node(root: Net, rect: wp.vec4d, path: int, depth: int):
    """The sub-patch at ``path`` (one bit per level, 1 = upper half, first level in the highest bit)
    and its parameter rectangle, by repeating bezier_subpatches's splits from the span's patch."""
    net = root
    r = rect
    for level in range(depth):
        upper = (path >> (depth - 1 - level)) & 1
        ax = _axis(net)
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
    return net, r


@wp.func
def _piece(leaf: Net, rect: wp.vec4d, axis: int, count: int, k: int):
    """Piece k of split_elongated's ``count`` halvings of ``leaf`` along ``axis``."""
    net = leaf
    r = rect
    for level in range(count):
        upper = (k >> (count - 1 - level)) & 1
        net = _half(net, axis, upper)
        if axis == 0:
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
    return net, r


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


@wp.kernel
def bezier_pieces(
    span_surface: wp.array(dtype=wp.int32),
    span_knots: wp.array(dtype=wp.vec2i),
    span_face: wp.array(dtype=wp.int32),
    face_range: wp.array(dtype=wp.vec4d),
    face_trimmed: wp.array(dtype=wp.int32),
    counts: wp.array2d(dtype=wp.int32),
    orders: wp.array2d(dtype=wp.int32),
    uk_off: wp.array(dtype=wp.int32),
    vk_off: wp.array(dtype=wp.int32),
    cv_off: wp.array(dtype=wp.int32),
    uknots: wp.array(dtype=wp.float64),
    vknots: wp.array(dtype=wp.float64),
    points: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    tol: wp.float64,
    max_depth: int,
    max_aspect: wp.float64,
    splits: int,
    diag: wp.float64,
    fill: int,
    piece_count: wp.array(dtype=wp.int32),
    cv_count: wp.array(dtype=wp.int32),
    piece_off: wp.array(dtype=wp.int32),
    cv_base: wp.array(dtype=wp.int32),
    rect_out: wp.array(dtype=wp.vec4d),
    degree_out: wp.array(dtype=wp.vec2i),
    bounds_out: wp.array(dtype=wp.vec3d),
    tol_out: wp.array(dtype=wp.float64),
    cv_out: wp.array(dtype=wp.vec4d),
    error_out: wp.array(dtype=wp.int32),
):
    """The primitives of one Bezier span of a NURBS face, as load_brep_prim makes them: flatness
    subdivision (depth first, upper halves first), split_elongated on trimmed faces, pieces outside
    the face's range dropped, bicubic elevation of degree <= 3, bounds and tolerance. Two passes:
    ``fill`` 0 counts pieces and control points; 1 writes them at the scanned offsets."""
    t = wp.tid()
    s = span_surface[t]
    sk = span_knots[t]
    f = span_face[t]
    root = _span_net(s, sk[0], sk[1], counts, orders, uk_off, vk_off, cv_off, uknots, vknots, points, weights)
    rect = wp.vec4d(
        uknots[uk_off[s] + sk[0]],
        uknots[uk_off[s] + sk[0] + 1],
        vknots[vk_off[s] + sk[1]],
        vknots[vk_off[s] + sk[1] + 1],
    )
    urng = face_range[f]
    pieces = int(0)
    cvs = int(0)
    out = int(0)
    cv_at = int(0)
    if fill == 1:
        out = piece_off[t]
        cv_at = cv_base[t]
    # Depth-first over (path, depth) pairs; the stack holds pending lower halves.
    stack_path = _vec16i()
    stack_depth = _vec16i()
    top = int(1)
    while top > 0:
        top -= 1
        path = stack_path[top]
        depth = stack_depth[top]
        net, r = _node(root, rect, path, depth)
        du = _flatness(net, 0)
        dv = _flatness(net, 1)
        if depth < max_depth and wp.max(du, dv) > tol:
            # bezier_subpatches pushes the lower half, then the upper; the upper pops first.
            stack_path[top] = path << 1
            stack_depth[top] = depth + 1
            stack_path[top + 1] = (path << 1) | 1
            stack_depth[top + 1] = depth + 1
            top += 2
            continue
        count = int(0)
        axis = int(0)
        if face_trimmed[f] != 0:
            count, axis = _halvings(net, max_aspect, splits)
        for k in range(1 << count):
            piece, pr = _piece(net, r, axis, count, k)
            if pr[1] < urng[0] or pr[0] > urng[1] or pr[3] < urng[2] or pr[2] > urng[3]:
                continue
            if piece.nu <= 4 and piece.nv <= 4:
                while piece.nu < 4:
                    piece = _elevate(piece, 0)
                while piece.nv < 4:
                    piece = _elevate(piece, 1)
            if fill == 1:
                lo = wp.vec3d(wp.float64(1.0e300))
                hi = wp.vec3d(wp.float64(-1.0e300))
                for i in range(piece.nu):
                    for j in range(piece.nv):
                        h = _get(piece, i, j)
                        if h[3] <= wp.float64(0.0):
                            error_out[0] = 1
                        cv_out[cv_at + i * piece.nv + j] = h
                        e = _euclid(piece, i, j)
                        lo = wp.min(lo, e)
                        hi = wp.max(hi, e)
                pad = wp.float64(1.0e-6) * diag
                bounds_out[2 * out] = lo - wp.vec3d(pad)
                bounds_out[2 * out + 1] = hi + wp.vec3d(pad)
                rect_out[out] = pr
                degree_out[out] = wp.vec2i(piece.nu - 1, piece.nv - 1)
                tol_out[out] = wp.float64(1.0e-5) * wp.length(hi - lo) + wp.float64(1.0e-7) * diag
                out += 1
                cv_at += piece.nu * piece.nv
            pieces += 1
            cvs += piece.nu * piece.nv
    if fill == 0:
        piece_count[t] = pieces
        cv_count[t] = cvs


# ---------------------------------------------------------------------------------------------
# Trim loops in UV (loader._face_loops_uv for faces whose edge uses all have pcurves)
# ---------------------------------------------------------------------------------------------


@wp.func
def _face_point(
    kind: int,
    surface: int,
    o: wp.vec3d,
    x: wp.vec3d,
    y: wp.vec3d,
    a: wp.vec3d,
    prm: wp.vec2d,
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
    """Surface.evaluate of one face at (u, v)."""
    if kind == NURBS:
        return _surface_point(surface, u, v, counts, orders, uk_off, vk_off, cv_off, uknots, vknots, points, weights)
    return _analytic_point(kind, o, x, y, a, prm[0], prm[1], u, v)


@wp.func
def _unwrap(poly: wp.array(dtype=wp.vec2d), first: int, count: int, dim: int, period: wp.float64):
    """loader._unwrap of one coordinate of poly[first : first + count], in place."""
    if count < 2:
        return
    acc = wp.float64(0.0)
    prev = poly[first][dim]
    for i in range(1, count):
        p = poly[first + i]
        value = p[dim]
        acc += wp.rint((value - prev) / period)
        prev = value
        p[dim] = value - period * acc
        poly[first + i] = p


@wp.func
def _shift(poly: wp.array(dtype=wp.vec2d), first: int, count: int, dim: int, delta: wp.float64):
    for i in range(count):
        p = poly[first + i]
        p[dim] = p[dim] + delta
        poly[first + i] = p


@wp.func
def _face_first_use(face_loop: wp.array(dtype=wp.vec2i), loop_use: wp.array(dtype=wp.vec2i), f: int):
    return loop_use[face_loop[f][0]][0]


@wp.func
def _face_end_use(face_loop: wp.array(dtype=wp.vec2i), loop_use: wp.array(dtype=wp.vec2i), f: int):
    fl = face_loop[f]
    last = loop_use[fl[0] + fl[1] - 1]
    return last[0] + last[1]


@wp.kernel
def face_loops(
    face_kind: wp.array(dtype=wp.int32),
    face_surface: wp.array(dtype=wp.int32),
    face_origin: wp.array(dtype=wp.vec3d),
    face_x: wp.array(dtype=wp.vec3d),
    face_y: wp.array(dtype=wp.vec3d),
    face_axis: wp.array(dtype=wp.vec3d),
    face_params: wp.array(dtype=wp.vec2d),
    face_period: wp.array(dtype=wp.vec2d),
    face_range: wp.array(dtype=wp.vec4d),
    face_loop: wp.array(dtype=wp.vec2i),
    loop_use: wp.array(dtype=wp.vec2i),
    loop_poly: wp.array(dtype=wp.vec2i),
    use_edge: wp.array(dtype=wp.int32),
    use_corners: wp.array(dtype=wp.int32),
    use_source: wp.array(dtype=wp.vec2i),
    use_piece: wp.array(dtype=wp.int32),
    samples: wp.array(dtype=wp.vec2d),
    corners: wp.array(dtype=wp.vec2d),
    counts: wp.array2d(dtype=wp.int32),
    orders: wp.array2d(dtype=wp.int32),
    uk_off: wp.array(dtype=wp.int32),
    vk_off: wp.array(dtype=wp.int32),
    cv_off: wp.array(dtype=wp.int32),
    uknots: wp.array(dtype=wp.float64),
    vknots: wp.array(dtype=wp.float64),
    points: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    seam_at: wp.array(dtype=wp.float64),
    poly: wp.array(dtype=wp.vec2d),
    loop_open: wp.array(dtype=wp.int32),
    loop_box: wp.array(dtype=wp.vec4d),
    face_gap: wp.array(dtype=wp.float64),
):
    """loader._face_loops_uv of one face whose edge uses all have pcurves: each loop's pieces
    (pcurve samples, or a degree-1 pcurve's corners with midpoints on non-periodic faces) unwrapped
    across periods, chained onto the previous piece, seam uses placed a period apart, joined with
    midpoints; open or closed (a loop wrapping along a degenerate line is closed); shifted to
    overlap the face's range. ``use_piece`` is each use's first point in ``poly``."""
    f = wp.tid()
    pu = face_period[f][0]
    pv = face_period[f][1]
    rng = face_range[f]
    gap = wp.float64(0.0)
    fl = face_loop[f]
    for li in range(fl[0], fl[0] + fl[1]):
        lu = loop_use[li]
        has_prev = int(0)
        prev_end = wp.vec2d()
        for e in range(lu[0], lu[0] + lu[1]):
            first = use_piece[e]
            src = use_source[e]
            count = int(0)
            if use_corners[e] != 0:
                count = 2 * src[1] - 1
                for c in range(src[1]):
                    poly[first + 2 * c] = corners[src[0] + c]
                    if c > 0:
                        poly[first + 2 * c - 1] = wp.float64(0.5) * (corners[src[0] + c - 1] + corners[src[0] + c])
            else:
                count = src[1]
                for i in range(count):
                    poly[first + i] = samples[src[0] + i]
            if pu != wp.float64(0.0):
                _unwrap(poly, first, count, 0, pu)
            if pv != wp.float64(0.0):
                _unwrap(poly, first, count, 1, pv)
            if has_prev != 0:
                if pu != wp.float64(0.0):
                    _shift(poly, first, count, 0, pu * wp.rint((prev_end[0] - poly[first][0]) / pu))
                if pv != wp.float64(0.0):
                    _shift(poly, first, count, 1, pv * wp.rint((prev_end[1] - poly[first][1]) / pv))
            # A seam: its edge used again by this face. Its previous use's placement decides.
            edge = use_edge[e]
            seam = int(0)
            other = int(-1)
            for e2 in range(_face_first_use(face_loop, loop_use, f), _face_end_use(face_loop, loop_use, f)):
                if e2 != e and use_edge[e2] == edge:
                    seam = 1
                    if e2 < e:
                        other = e2
            if seam != 0:
                dim = int(1)
                if pu != wp.float64(0.0):
                    u_lo = poly[first][0]
                    u_hi = poly[first][0]
                    for i in range(count):
                        u_lo = wp.min(u_lo, poly[first + i][0])
                        u_hi = wp.max(u_hi, poly[first + i][0])
                    if u_hi - u_lo < wp.float64(1.0e-6) * pu:
                        dim = 0
                period_d = pv
                if dim == 0:
                    period_d = pu
                if period_d != wp.float64(0.0) and other >= 0:
                    if wp.abs(poly[first][dim] - seam_at[other]) < wp.float64(0.5) * period_d:
                        _shift(poly, first, count, dim, period_d)
                seam_at[e] = poly[first][dim]
            if has_prev != 0:
                d = poly[first] - prev_end
                gap = wp.max(gap, wp.max(wp.abs(d[0]), wp.abs(d[1])))
            prev_end = poly[first + count - 1]
            has_prev = 1
        # Join the pieces with midpoints.
        for e in range(lu[0] + 1, lu[0] + lu[1]):
            at = use_piece[e]
            poly[at - 1] = wp.float64(0.5) * (poly[at - 2] + poly[at])
        lp = loop_poly[li]
        p0 = poly[lp[0]]
        p1 = poly[lp[0] + lp[1] - 1]
        delta = p1 - p0
        is_open = int(0)
        if (pu != wp.float64(0.0) and wp.abs(delta[0]) > wp.float64(0.5) * pu) or (
            pv != wp.float64(0.0) and wp.abs(delta[1]) > wp.float64(0.5) * pv
        ):
            # Closed through a degenerate line (pole, apex) if the UV segment between the ends maps to one point.
            mid = wp.float64(0.5) * (p0 + p1)
            k = face_kind[f]
            sf = face_surface[f]
            ea = _face_point(
                k,
                sf,
                face_origin[f],
                face_x[f],
                face_y[f],
                face_axis[f],
                face_params[f],
                p0[0],
                p0[1],
                counts,
                orders,
                uk_off,
                vk_off,
                cv_off,
                uknots,
                vknots,
                points,
                weights,
            )
            eb = _face_point(
                k,
                sf,
                face_origin[f],
                face_x[f],
                face_y[f],
                face_axis[f],
                face_params[f],
                mid[0],
                mid[1],
                counts,
                orders,
                uk_off,
                vk_off,
                cv_off,
                uknots,
                vknots,
                points,
                weights,
            )
            lo = wp.vec3d(wp.float64(1.0e300))
            hi = wp.vec3d(wp.float64(-1.0e300))
            for i in range(lp[1]):
                q = poly[lp[0] + i]
                pt = _face_point(
                    k,
                    sf,
                    face_origin[f],
                    face_x[f],
                    face_y[f],
                    face_axis[f],
                    face_params[f],
                    q[0],
                    q[1],
                    counts,
                    orders,
                    uk_off,
                    vk_off,
                    cv_off,
                    uknots,
                    vknots,
                    points,
                    weights,
                )
                lo = wp.min(lo, pt)
                hi = wp.max(hi, pt)
            scale = wp.max(hi - lo) + wp.float64(1.0e-30)
            if wp.length(ea - eb) > wp.float64(1.0e-7) * scale:
                is_open = 1
        # Shift the loop to overlap the face's range.
        lo2 = poly[lp[0]]
        hi2 = poly[lp[0]]
        for i in range(lp[1]):
            lo2 = wp.min(lo2, poly[lp[0] + i])
            hi2 = wp.max(hi2, poly[lp[0] + i])
        center = wp.float64(0.5) * (lo2 + hi2)
        du = wp.float64(0.0)
        dv = wp.float64(0.0)
        if pu != wp.float64(0.0):
            du = pu * wp.rint((wp.float64(0.5) * (rng[0] + rng[1]) - center[0]) / pu)
            _shift(poly, lp[0], lp[1], 0, du)
        if pv != wp.float64(0.0):
            dv = pv * wp.rint((wp.float64(0.5) * (rng[2] + rng[3]) - center[1]) / pv)
            _shift(poly, lp[0], lp[1], 1, dv)
        loop_open[li] = is_open
        loop_box[li] = wp.vec4d(lo2[0] + du, hi2[0] + du, lo2[1] + dv, hi2[1] + dv)
    face_gap[f] = gap


@wp.kernel
def trim_chords(
    chord_start: wp.array(dtype=wp.int32),
    chord_poly: wp.array(dtype=wp.int32),
    chord_shift: wp.array(dtype=wp.vec2d),
    chord_face: wp.array(dtype=wp.int32),
    poly_first: wp.array(dtype=wp.int32),
    poly_len: wp.array(dtype=wp.int32),
    poly_closed: wp.array(dtype=wp.int32),
    points: wp.array(dtype=wp.vec2d),
    face_swap: wp.array(dtype=wp.int32),
    face_lo_hi: wp.array(dtype=wp.vec2d),
    segments: wp.array(dtype=wp.vec4d),
    bulges: wp.array(dtype=wp.float64),
    span: wp.array(dtype=wp.vec2d),
    state: wp.array(dtype=wp.int32),
):
    """One chord of loader._build_trim: from a polyline's even sample (``chord_start``) to the next,
    its bulge from the odd sample between (a closed ring wraps through the midpoint of its ends),
    shifted by a period copy, swapped to (a, c) on FLAG_SWAP faces; ``span`` is its a-extent
    grown by the bulge, ``state`` 1 kept, 2 vertical (dropped from the slab test), 0 outside."""
    i = wp.tid()
    pl = chord_poly[i]
    first = poly_first[pl]
    n = poly_len[pl]
    k = chord_start[i]
    p0 = points[first + k]
    pm = wp.vec2d()
    p1 = wp.vec2d()
    if poly_closed[pl] != 0 and k + 1 >= n:  # the ring's closing chord: last sample -> midpoint -> first
        pm = wp.float64(0.5) * (points[first + n - 1] + points[first])
        p1 = points[first]
    else:
        pm = points[first + k + 1]
        if poly_closed[pl] != 0 and k + 2 >= n:
            p1 = wp.float64(0.5) * (points[first + n - 1] + points[first])
        else:
            p1 = points[first + k + 2]
    chord = p1 - p0
    length = wp.sqrt(chord[0] * chord[0] + chord[1] * chord[1])
    offset = pm - p0
    bulge = wp.float64(0.0)
    if length > wp.float64(0.0):
        bulge = (chord[0] * offset[1] - chord[1] * offset[0]) / length
    sh = chord_shift[i]
    seg = wp.vec4d(p0[0] + sh[0], p0[1] + sh[1], p1[0] + sh[0], p1[1] + sh[1])
    f = chord_face[i]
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


def array(values, dtype, device="cpu"):
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)
