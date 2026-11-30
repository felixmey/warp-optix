# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NumPy reference geometry for the BRep tests: NURBS curves and surfaces, analytic surfaces
(evaluation, inversion, bounds), and the reference surface of a loaded face."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, overload

import numpy as np
from warp_optix._src.brep.loader import CONE, CYLINDER, NURBS, PLANE, SPHERE, TORUS

TWO_PI = 2.0 * math.pi


@overload
def _basis(
    knots: np.ndarray, p: int, n: int, t: np.ndarray, ders: Literal[False] = False
) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def _basis(
    knots: np.ndarray, p: int, n: int, t: np.ndarray, ders: Literal[True]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def _basis(knots: np.ndarray, p: int, n: int, t: np.ndarray, ders: bool = False):
    """B-spline basis (and first derivatives) at ``t``: returns span (N,), N (N, p+1)[, dN]."""
    t = np.clip(np.asarray(t, dtype=np.float64), knots[p], knots[n])
    span = np.searchsorted(knots, t, side="right") - 1
    span = np.clip(span, p, n - 1)
    m = t.shape[0]
    basis = np.zeros((m, p + 1))
    basis[:, 0] = 1.0
    left = np.zeros((m, p + 1))
    right = np.zeros((m, p + 1))
    lower = None
    for j in range(1, p + 1):
        left[:, j] = t - knots[span + 1 - j]
        right[:, j] = knots[span + j] - t
        saved = np.zeros(m)
        if j == p:
            lower = basis[:, :p].copy()
        for r in range(j):
            denom = right[:, r + 1] + left[:, j - r]
            temp = np.divide(basis[:, r], denom, out=np.zeros(m), where=denom != 0.0)
            basis[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        basis[:, j] = saved
    if not ders:
        return span, basis
    deriv = np.zeros((m, p + 1))
    if p > 0:
        if lower is None:
            lower = np.ones((m, 1))
        for r in range(p + 1):
            if r > 0:
                denom = knots[span + r] - knots[span + r - p]
                deriv[:, r] += np.divide(lower[:, r - 1], denom, out=np.zeros(m), where=denom != 0.0)
            if r < p:
                denom = knots[span + r + 1] - knots[span + r + 1 - p]
                deriv[:, r] -= np.divide(lower[:, r], denom, out=np.zeros(m), where=denom != 0.0)
        deriv *= p
    return span, basis, deriv


@dataclass
class NurbsCurve:
    points: np.ndarray  # (n, dim) Euclidean
    weights: np.ndarray  # (n,)
    knots: np.ndarray
    order: int

    @property
    def domain(self) -> tuple[float, float]:
        p = self.order - 1
        return float(self.knots[p]), float(self.knots[len(self.points)])

    def spans(self) -> int:
        a, b = self.domain
        k = self.knots[(self.knots >= a) & (self.knots <= b)]
        return max(1, int(np.count_nonzero(np.diff(k) > 0.0)))

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        p, n = self.order - 1, len(self.points)
        span, basis = _basis(self.knots, p, n, t)
        idx = span[:, None] - p + np.arange(p + 1)[None, :]
        w = self.weights[idx] * basis
        return np.einsum("mk,mkd->md", w, self.points[idx]) / w.sum(axis=1, keepdims=True)


@dataclass
class NurbsSurface:
    points: np.ndarray  # (nu, nv, 3), row-major with U as rows
    weights: np.ndarray  # (nu, nv)
    uknots: np.ndarray
    vknots: np.ndarray
    uorder: int
    vorder: int

    @property
    def domain(self) -> tuple[float, float, float, float]:
        p, q = self.uorder - 1, self.vorder - 1
        nu, nv = self.weights.shape
        return float(self.uknots[p]), float(self.uknots[nu]), float(self.vknots[q]), float(self.vknots[nv])

    @overload
    def evaluate(self, u: np.ndarray, v: np.ndarray, ders: Literal[False] = False) -> np.ndarray: ...
    @overload
    def evaluate(
        self, u: np.ndarray, v: np.ndarray, ders: Literal[True]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def evaluate(self, u: np.ndarray, v: np.ndarray, ders: bool = False):
        p, q = self.uorder - 1, self.vorder - 1
        nu, nv = self.weights.shape
        if not ders:
            su, bu = _basis(self.uknots, p, nu, u)
            sv, bv = _basis(self.vknots, q, nv, v)
        else:
            su, bu, dbu = _basis(self.uknots, p, nu, u, ders=True)
            sv, bv, dbv = _basis(self.vknots, q, nv, v, ders=True)
        iu = su[:, None] - p + np.arange(p + 1)[None, :]
        iv = sv[:, None] - q + np.arange(q + 1)[None, :]
        w = self.weights[iu[:, :, None], iv[:, None, :]]  # (m, p+1, q+1)
        pw = self.points[iu[:, :, None], iv[:, None, :]] * w[..., None]
        a = np.einsum("mi,mj,mijd->md", bu, bv, pw)
        ww = np.einsum("mi,mj,mij->m", bu, bv, w)[:, None]
        point = a / ww
        if not ders:
            return point
        au = np.einsum("mi,mj,mijd->md", dbu, bv, pw)
        av = np.einsum("mi,mj,mijd->md", bu, dbv, pw)
        wu = np.einsum("mi,mj,mij->m", dbu, bv, w)[:, None]
        wv = np.einsum("mi,mj,mij->m", bu, dbv, w)[:, None]
        return point, (au - wu * point) / ww, (av - wv * point) / ww


@dataclass
class Surface:
    kind: int
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    x: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    y: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    params: tuple[float, float] = (0.0, 0.0)  # cylinder/sphere: (r, 0); cone: (r, tan); torus: (R, r)
    nurbs: NurbsSurface | None = None

    def periods(self) -> tuple[float, float]:
        if self.kind in (CYLINDER, CONE, SPHERE):
            return TWO_PI, 0.0
        if self.kind == TORUS:
            return TWO_PI, TWO_PI
        if self.kind == NURBS:
            return self._nurbs_closed_periods()
        return 0.0, 0.0

    def _nurbs_closed_periods(self) -> tuple[float, float]:
        s = self.nurbs
        u0, u1, v0, v1 = s.domain
        size = float(np.ptp(s.points.reshape(-1, 3), axis=0).max()) or 1.0
        # Opposite boundaries at 9 points each, in one evaluation: u0 vs u1 along v, v0 vs v1 along u.
        t = np.linspace(0.0, 1.0, 9)
        su, sv = u0 + t * (u1 - u0), v0 + t * (v1 - v0)
        ends = s.evaluate(
            np.concatenate([np.full(9, u0), np.full(9, u1), su, su]),
            np.concatenate([sv, sv, np.full(9, v0), np.full(9, v1)]),
        ).reshape(4, 9, 3)
        gap = np.linalg.norm(ends[[0, 2]] - ends[[1, 3]], axis=2).max(axis=1)
        pu = u1 - u0 if gap[0] < 1e-6 * size else 0.0
        pv = v1 - v0 if gap[1] < 1e-6 * size else 0.0
        return pu, pv

    def evaluate(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if self.kind == NURBS:
            return self.nurbs.evaluate(u, v)
        o, x, y, a = self.origin, self.x, self.y, self.axis
        r0, r1 = self.params
        if self.kind == PLANE:
            return o + u[:, None] * x + v[:, None] * y
        if self.kind == CYLINDER:
            return o + r0 * (np.cos(u)[:, None] * x + np.sin(u)[:, None] * y) + v[:, None] * a
        if self.kind == CONE:
            rad = (r0 + v * r1)[:, None]
            return o + rad * (np.cos(u)[:, None] * x + np.sin(u)[:, None] * y) + v[:, None] * a
        if self.kind == SPHERE:
            cv = np.cos(v)[:, None]
            return o + r0 * (cv * np.cos(u)[:, None] * x + cv * np.sin(u)[:, None] * y + np.sin(v)[:, None] * a)
        rad = (r0 + r1 * np.cos(v))[:, None]
        return o + rad * (np.cos(u)[:, None] * x + np.sin(u)[:, None] * y) + r1 * np.sin(v)[:, None] * a

    def invert(self, points: np.ndarray, guess: np.ndarray | None = None) -> np.ndarray:
        """Map 3D points (on or near the surface) to (u, v); angles in (-pi, pi]."""
        if self.kind == NURBS:
            return self._invert_nurbs(points, guess)
        d = points - self.origin
        lx, ly, lz = d @ self.x, d @ self.y, d @ self.axis
        r0, r1 = self.params
        if self.kind == PLANE:
            return np.stack([lx, ly], axis=1)
        u = np.arctan2(ly, lx)
        if self.kind == CYLINDER:
            return np.stack([u, lz], axis=1)
        if self.kind == CONE:
            u = np.where(r0 + lz * r1 < 0.0, np.arctan2(-ly, -lx), u)
            # u is undefined at the apex; edge samples land there only up to the model's
            # tolerance, so treat a radius below 1e-6 of the surface size as the apex.
            apex = np.hypot(lx, ly) < 1e-6 * (abs(r0) + np.abs(lz * r1) + 1e-30)
            return np.stack([np.where(apex, np.nan, u), lz], axis=1)
        if self.kind == SPHERE:
            v = np.arcsin(np.clip(lz / r0, -1.0, 1.0))
            pole = np.hypot(lx, ly) < 1e-6 * max(r0, 1e-30)
            return np.stack([np.where(pole, np.nan, u), v], axis=1)
        # Spindle tori also have a negative signed-radius sheet. Its azimuth is opposite the
        # point's cylindrical angle; using the positive radius maps it outside the face trims.
        side = np.where(lx * lx + ly * ly + lz * lz + (r0 - r1) * (r0 + r1) < 0.0, -1.0, 1.0)
        return np.stack([np.arctan2(side * ly, side * lx), np.arctan2(lz, side * np.hypot(lx, ly) - r0)], axis=1)

    def _invert_nurbs(self, points: np.ndarray, guess: np.ndarray | None) -> np.ndarray:
        s = self.nurbs
        u0, u1, v0, v1 = s.domain
        if guess is None:
            gu, gv = np.meshgrid(np.linspace(u0, u1, 48), np.linspace(v0, v1, 48), indexing="ij")
            grid = s.evaluate(gu.ravel(), gv.ravel())
            nearest = np.argmin(((points[:, None, :] - grid[None, :, :]) ** 2).sum(-1), axis=1)
            uv = np.stack([gu.ravel()[nearest], gv.ravel()[nearest]], axis=1)
        else:
            uv = guess.copy()
        for _ in range(30):  # Gauss-Newton on |S(u, v) - P|^2
            pt, su, sv = s.evaluate(uv[:, 0], uv[:, 1], ders=True)
            r = points - pt
            a, b, c = (su * su).sum(1), (su * sv).sum(1), (sv * sv).sum(1)
            gu, gv = (su * r).sum(1), (sv * r).sum(1)
            det = a * c - b * b
            det = np.where(np.abs(det) < 1e-30, 1e-30, det)
            uv[:, 0] = np.clip(uv[:, 0] + (c * gu - b * gv) / det, u0, u1)
            uv[:, 1] = np.clip(uv[:, 1] + (a * gv - b * gu) / det, v0, v1)
        return uv

    def bounds(self, rng: tuple[float, float, float, float], n: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """Conservative AABB of the surface over the UV rectangle ``rng``."""
        u0, u1, v0, v1 = rng
        gu, gv = np.meshgrid(np.linspace(u0, u1, n + 1), np.linspace(v0, v1, n + 1), indexing="ij")
        pts = self.evaluate(gu.ravel(), gv.ravel())
        r0, r1 = self.params
        du, dv = (u1 - u0) / n, (v1 - v0) / n

        def sag(radius: float, step: float) -> float:
            return abs(radius) * (1.0 - math.cos(min(abs(step), math.pi) * 0.5))

        pad = 0.0
        if self.kind in (CYLINDER, SPHERE):
            pad = sag(r0, du) + (sag(r0, dv) if self.kind == SPHERE else 0.0)
        elif self.kind == CONE:
            pad = sag(max(abs(r0 + v0 * r1), abs(r0 + v1 * r1)), du)
        elif self.kind == TORUS:
            pad = sag(r0 + r1, du) + sag(r1, dv)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad += 1e-6 * float(np.max(hi - lo) + 1e-12)
        return lo - pad, hi + pad


def face_surface(prim, face: int, usd_prim=None) -> Surface:
    """The reference surface of face ``face`` of loaded ``prim`` (a BrepPrim); NURBS faces read their
    surface from ``usd_prim`` (the BrepArray prim they were loaded from)."""
    kind = int(prim.face_kind[face])
    if kind != NURBS:
        return Surface(
            kind,
            prim.face_origin[face],
            prim.face_x[face],
            prim.face_y[face],
            prim.face_axis[face],
            tuple(prim.face_params[face]),
        )
    values = {a.GetName(): np.asarray(a.Get()) for a in usd_prim.GetAuthoredAttributes() if a.Get() is not None}
    kinds = [str(t) for t in values["face:surfaceType"]]
    index = sum(1 for k in kinds[:face] if k == "BrepSurfaceNurbAPI")
    nb = "brep:surface:nurb:"
    nu, nv = values[nb + "uVertexCount"].astype(int), values[nb + "vVertexCount"].astype(int)
    uo, vo = values[nb + "uOrder"].astype(int), values[nb + "vOrder"].astype(int)
    cv0 = int(np.sum(nu[:index] * nv[:index]))
    uk0 = int(np.sum(nu[:index] + uo[:index]))
    vk0 = int(np.sum(nv[:index] + vo[:index]))
    n_u, n_v = int(nu[index]), int(nv[index])
    points = (
        np.asarray(values[nb + "controlVertices"], np.float64)
        .reshape(-1, 3)[cv0 : cv0 + n_u * n_v]
        .reshape(n_u, n_v, 3)
    )
    weights = values.get(nb + "weights")
    weights = (
        np.ones((n_u, n_v))
        if weights is None or len(weights) != len(values[nb + "controlVertices"])
        else np.asarray(weights, np.float64)[cv0 : cv0 + n_u * n_v].reshape(n_u, n_v)
    )
    uk = np.asarray(values[nb + "uKnots"], np.float64)[uk0 : uk0 + n_u + int(uo[index])]
    vk = np.asarray(values[nb + "vKnots"], np.float64)[vk0 : vk0 + n_v + int(vo[index])]
    return Surface(NURBS, nurbs=NurbsSurface(points, weights, uk, vk, int(uo[index]), int(vo[index])))
