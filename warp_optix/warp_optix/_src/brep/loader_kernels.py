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

wp.set_module_options({"enable_backward": False})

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


def array(values, dtype, device="cpu"):
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)
