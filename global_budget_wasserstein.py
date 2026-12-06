# -*- coding: utf-8 -*-
"""global_budget_wasserstein.py

Replication code for

    "Global-Budget Wasserstein Ambiguity for Multi-Period Mean-CVaR Portfolio
    Choice: Exact Linear Programs and Calibrated Budgets"

A single program that runs the 15 unit tests of Appendix A and reproduces
every table and figure of the paper:

    Step 1   unit tests                                    Appendix A, Table 15
    Step 2   non-rectangularity example                    Theorem 1, Figure 1
    Step 3   Monte Carlo study, environments E1-E6         Section 7
    Step 4   robust value and budget multiplier            Section 7.2, Figure 2
    Step 5   regret under the true law                     Table 3, Figure 3
    Step 6   regret under worst-case shifts                Tables 4-5, Figure 4
    Step 7   global vs rectangular, paired tests           Table 6, Figure 5
    Step 8   certificates and ablation                     Tables 7-10
    Step 9   long horizons, certified DP                   Table 11, Figure 6
    Step 10  real-data backtest (Ken French 10 industries) Tables 12-14, Figure 7

Usage:
    python global_budget_wasserstein.py                 # configuration reported in the paper
    RWDP_MODE=full python global_budget_wasserstein.py  # full configuration (Section 10)

Environment variables:
    RWDP_MODE    "quick" (default; the configuration reported in the paper,
                 Table 16) or "full" (30 replications, T up to 12, 2000 start,
                 refits every 63 days)
    RWDP_FILE    path to 10_Industry_Portfolios_daily_CSV.zip (or its CSV);
                 if unset, the program looks in the current folder and in
                 data/, then tries to download the file
    RWDP_END     last date of the real-data sample (default 2026-09-30, the
                 end of the sample used in the paper)
    RWDP_SOURCE  "auto" (default), "french10" or "yahoo"
    FIG_DIR      folder for the figures (default "figures"); set it to an
                 empty string to show figures interactively instead
"""

import os, time, itertools, io, zipfile, urllib.request
import numpy as np, pandas as pd
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.sparse import coo_matrix, csr_matrix
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf

MODE = os.environ.get("RWDP_MODE", "quick")   # "quick" | "full"

"""## Risk primitives: mean–CVaR and the Rockafellar–Uryasev formula (Section 2, eqs. (2)–(3))"""

def cvar_disc(p, f, alpha):
    """CVaR_alpha of the upper tail of loss f under discrete law p."""
    tail = 1.0 - alpha
    order = np.argsort(f)[::-1]
    acc = val = 0.0
    for i in order:
        take = min(p[i], tail - acc)
        if take > 0:
            val += take * f[i]; acc += take
        if acc >= tail - 1e-15:
            break
    return val / tail


def risk_nominal(p, f, alpha, theta):
    return (1 - theta) * float(p @ f) + theta * cvar_disc(p, f, alpha)


class _Rows:
    """Sparse row builder for linprog."""
    def __init__(self):
        self.r, self.c, self.v, self.b, self.n = [], [], [], [], 0

    def add(self, entries, rhs):
        for j, val in entries:
            self.r.append(self.n); self.c.append(j); self.v.append(val)
        self.b.append(rhs); self.n += 1

    def mat(self, nv):
        return coo_matrix((self.v, (self.r, self.c)), shape=(self.n, nv)).tocsr(), np.array(self.b, float)

"""## One-step robust LP and nested rectangular DP (Nested-RECT and nested plug-in baselines, Table 2)"""

def robust_step(phat, C, r, R, W, alpha, theta, pi_fixed=None, long_only=True, kappa=None):
    """min_pi sup_{W_C(kappa, phat) <= r} rho_kappa(-R pi + W) via LP duality."""
    K, d = R.shape
    a = (1 - theta) + theta / (1 - alpha)
    fixed = pi_fixed is not None
    nP = 0 if fixed else d
    iE, iL, iU, iZ = nP, nP + 1, nP + 2, nP + 2 + K
    nv = nP + 2 + 2 * K
    A = _Rows(); exact = r <= 1e-12
    for y in range(K):
        if phat[y] <= 0 and not exact:
            continue
        for yp in range(K):
            if exact:
                if yp == y:
                    A.add([(iU + y, -1.0), (iZ + yp, 1.0)], 0.0)
            else:
                A.add([(iU + y, -1.0), (iZ + yp, 1.0), (iL, -C[y, yp])], 0.0)
    if fixed:
        f = -R @ pi_fixed + W
        for yp in range(K):
            A.add([(iZ + yp, -1.0)], -(1 - theta) * f[yp])
            A.add([(iZ + yp, -1.0), (iE, -theta / (1 - alpha))], -a * f[yp])
    else:
        for yp in range(K):
            A.add([(j, -(1 - theta) * R[yp, j]) for j in range(d)] + [(iZ + yp, -1.0)], -(1 - theta) * W[yp])
            A.add([(j, -a * R[yp, j]) for j in range(d)] + [(iE, -theta / (1 - alpha)), (iZ + yp, -1.0)], -a * W[yp])
    if kappa is not None and not fixed and not exact:
        for j in range(d):
            A.add([(j, a), (iL, -kappa)], 0.0)
    Aub, bub = A.mat(nv)
    c = np.zeros(nv); c[iE] = theta; c[iL] = 0.0 if exact else r; c[iU:iU + K] = phat
    bounds = [(0, None) if (long_only and j < nP) else (None, None) for j in range(nv)]
    bounds[iL] = (0, 0) if exact else (0, None)
    Aeq = beq = None
    if not fixed:
        Aeq = coo_matrix((np.ones(d), (np.zeros(d, int), np.arange(d))), shape=(1, nv)).tocsr(); beq = [1.0]
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"robust_step LP failed: {res.message}")
    return float(res.fun), (pi_fixed if fixed else res.x[:d])


def solve_dp(Pout, C, rvec, Rout, nxt, T, alpha, theta, kappa=None):
    """Nested (rectangular, time-consistent) robust mean-CVaR DP."""
    K = Pout.shape[0]; d = Rout.shape[1]
    V = np.zeros((T + 1, K)); pi = np.zeros((T, K, d))
    for t in range(T - 1, -1, -1):
        for x in range(K):
            V[t, x], pi[t, x] = robust_step(Pout[x], C, rvec[x], Rout, V[t + 1][nxt], alpha, theta, kappa=kappa)
    return V, pi

"""## Kernel estimation, anytime-valid TV radii, Wasserstein distance and budget calibration (Section 6: eq. (12), Lemma 1, Theorem 5, bootstrap)"""

def estimate_kernel(prev_states, outcomes, K, Ko):
    N = np.zeros((K, Ko))
    np.add.at(N, (prev_states, outcomes), 1.0)
    n_x = N.sum(1)
    pooled = N.sum(0) / max(N.sum(), 1)
    P = np.where(n_x[:, None] > 0, N / np.maximum(n_x[:, None], 1), pooled[None, :])
    return P, n_x


def estimate_chain(s, K):
    return estimate_kernel(s[:-1], s[1:], K, K)


def tv_radius_anytime(n_x, Ko, delta, mult=1.0):
    """TV radius valid simultaneously over states and all sample sizes."""
    K = len(n_x); r = np.ones(K)
    ok = n_x > 0; m = n_x[ok]
    eps1 = np.sqrt(2 * (Ko * np.log(2) + np.log(K * m * (m + 1) / delta)) / m)
    r[ok] = np.minimum(1.0, mult * 0.5 * eps1)
    return r


_OT_CACHE = {}
def wasserstein_finite(p, q, C):
    K = len(p)
    if K not in _OT_CACHE:
        r = np.arange(K * K)
        _OT_CACHE[K] = csr_matrix((np.ones(2 * K * K),
                                   (np.concatenate([r // K, K + r % K]),
                                    np.concatenate([r, r]))),
                                  shape=(2 * K, K * K))
    res = linprog(C.ravel(), A_eq=_OT_CACHE[K], b_eq=np.concatenate([p, q]), bounds=(0, None), method="highs")
    return float(res.fun)


def tv_max(p, g, tau):
    """max_{q : TV(q,p) <= tau} q.g   (move mass from lowest g to argmax)."""
    q = p.astype(float).copy(); top = int(np.argmax(g)); left = tau
    for i in np.argsort(g):
        if i == top or left <= 0:
            continue
        mv = min(q[i], left); q[i] -= mv; q[top] += mv; left -= mv
    return float(q @ g)


def tv_sup_transport(p, C, g, tau):
    """Thm C kernel step: max_{q : TV(q,p) <= tau} [ W_C(q,p) + q.g ], exact for (pseudo)metric C."""
    base = float(p @ g); best = 0.0
    for j in range(len(p)):
        gain = C[:, j] + g[j] - g
        left = tau; val = 0.0
        for i in np.argsort(-gain):
            if gain[i] <= 0 or left <= 0:
                break
            mv = min(p[i], left); val += mv * gain[i]; left -= mv
        best = max(best, val)
    return base + best


def calibrated_budget(Pout, rTV, rW, nxt, T):
    """Thm C (upper bound D*TV): J_0 from rectangular per-state radii."""
    K = Pout.shape[0]; J = np.zeros(K)
    for _ in range(T):
        J = np.array([rW[x] + tv_max(Pout[x], J[nxt], rTV[x]) for x in range(K)])
    return J


def tight_radius(Pout, rTV, C):
    """Tight per-state Wasserstein radius implied by the TV confidence set."""
    z = np.zeros(Pout.shape[1])
    return np.array([tv_sup_transport(Pout[x], C, z, rTV[x]) for x in range(Pout.shape[0])])


def calibrated_budget_tight(Pout, rTV, C, nxt, T):
    """Thm C (exact): smallest certifying global budget given anytime-valid TV radii."""
    K = Pout.shape[0]; J = np.zeros(K)
    for _ in range(T):
        J = np.array([tv_sup_transport(Pout[x], C, J[nxt], rTV[x]) for x in range(K)])
    return J


def boot_calibration(Pout, n_x, C, nxt, T, rng, delta, B=100):
    """Bootstrap calibration of the statistic each ambiguity set actually requires."""
    K, Ko = Pout.shape; D = C.max(); Wb = np.zeros((B, K))
    for x in range(K):
        m = int(n_x[x])
        if m == 0:
            Wb[:, x] = D; continue
        p = Pout[x] / Pout[x].sum(); draws = rng.multinomial(m, p, size=B) / m
        Wb[:, x] = [wasserstein_finite(p, q, C) for q in draws]
    Sb = np.array([[expected_path_cost(Pout, Wb[b], nxt, T, x0) for x0 in range(K)] for b in range(B)])
    scW, scS = Wb.mean(0) + 1e-12, Sb.mean(0) + 1e-12
    mW, mS = (Wb / scW).max(1), (Sb / scS).max(1)
    q = lambda z: np.quantile(z, 1 - delta)
    cJ = q(np.maximum(mW, mS))
    return dict(r=np.minimum(D, q(mW) * scW), eps=q(mS) * scS,
                r_joint=np.minimum(D, cJ * scW), eps_joint=cJ * scS)


def expected_path_cost(P, WD, nxt, T, x0):
    K = P.shape[0]; mu = np.zeros(K); mu[x0] = 1.0; tot = 0.0
    for _ in range(T):
        tot += mu @ WD
        mu2 = np.zeros(K); np.add.at(mu2, nxt, (mu @ P)); mu = mu2
    return float(tot)

"""## Scenario tree and the single robust LP (Theorem 2), support expansion (Theorem 3), lexicographic refinement (Proposition 2)"""

class Tree:
    def __init__(self, Ko, T, nxt, x0):
        self.Ko, self.T, self.nxt, self.x0 = Ko, T, np.asarray(nxt), x0
        self.levels = [[()]]
        for _ in range(T):
            self.levels.append([h + (y,) for h in self.levels[-1] for y in range(Ko)])
        self.NT = [h for lv in self.levels[:-1] for h in lv]
        self.TM = self.levels[-1]
        self.nodes = [h for lv in self.levels for h in lv]
        self.wid = {h: i for i, h in enumerate(self.nodes)}

    def state(self, h):
        return self.x0 if len(h) == 0 else int(self.nxt[h[-1]])


_TREE_CACHE = {}
def get_tree(Ko, T, nxt, x0):
    key = (Ko, T, tuple(np.asarray(nxt).tolist()), x0)
    if key not in _TREE_CACHE:
        _TREE_CACHE[key] = Tree(Ko, T, nxt, x0)
    return _TREE_CACHE[key]


RHO_TB = 0.01


def _lp(c, Aub, bub, Aeq, beq, bounds):
    res = None
    for meth in ("highs-ipm", "highs-ds"):
        res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method=meth)
        if res.status == 0:
            break
    return res


def gb_cvar_lp(Pout, C, Rout, nxt, T, x0, alpha, theta, mode="global",
               eps=0.0, r_state=None, kappa=None, refine=True):
    """Thm B LP; mode in {global, rect, hybrid, nominal}.  refine=True adds Prop E tie-break."""
    tr = get_tree(Pout.shape[1], T, nxt, x0)
    d = Rout.shape[1]; Ko = Pout.shape[1]
    a = (1 - theta) + theta / (1 - alpha)
    nNT = len(tr.NT)
    pid = {h: k * d for k, h in enumerate(tr.NT)}
    iEta = nNT * d
    nl = {"global": 1, "rect": nNT, "hybrid": 1 + nNT, "nominal": 0}[mode]
    iLam = iEta + 1
    gl = iLam if mode in ("global", "hybrid") else None
    nb = (iLam + (1 if mode == "hybrid" else 0)) if mode in ("rect", "hybrid") else None
    iW = iLam + nl
    nW = len(tr.nodes)
    iU = iW + nW
    uid = {}
    for h in tr.NT:
        x = tr.state(h)
        for y in np.nonzero(Pout[x] > 0)[0]:
            uid[(h, int(y))] = iU + len(uid)
    nv = iU + len(uid)
    A = _Rows(); leaf_lin = {}
    for h in tr.TM:
        base1 = [(iW + tr.wid[h], -1.0)]
        lin1, lin2 = [], []
        for t in range(T):
            p0 = pid[h[:t]]; Ry = Rout[h[t]]
            for j in range(d):
                lin1.append((p0 + j, -(1 - theta) * Ry[j])); lin2.append((p0 + j, -a * Ry[j]))
        leaf_lin[h] = (lin1, lin2)
        A.add(base1 + lin1 + ([(iEta, theta)] if theta > 0 else []), 0.0)
        if theta > 0:
            A.add(base1 + lin2 + [(iEta, theta * (1 - 1 / (1 - alpha)))], 0.0)
    for k, h in enumerate(tr.NT):
        x = tr.state(h); supp = np.nonzero(Pout[x] > 0)[0]
        ent = [(iW + tr.wid[h], -1.0)] + [(uid[(h, int(y))], Pout[x, y]) for y in supp]
        if nb is not None:
            ent.append((nb + k, float(r_state[x])))
        A.add(ent, 0.0)
        for y in supp:
            u = uid[(h, int(y))]
            if mode == "nominal":
                A.add([(iW + tr.wid[h + (int(y),)], 1.0), (u, -1.0)], 0.0)
            else:
                for yp in range(Ko):
                    ent = [(iW + tr.wid[h + (yp,)], 1.0), (u, -1.0)]
                    if C[y, yp] != 0:
                        if gl is not None:
                            ent.append((gl, -C[y, yp]))
                        if nb is not None:
                            ent.append((nb + k, -C[y, yp]))
                    A.add(ent, 0.0)
    if kappa is not None and mode != "nominal":
        for k, h in enumerate(tr.NT):
            lams = ([(gl, -kappa)] if gl is not None else []) + ([(nb + k, -kappa)] if nb is not None else [])
            for j in range(d):
                A.add([(pid[h] + j, a)] + lams, 0.0)
    Aub, bub = A.mat(nv)
    rows = np.repeat(np.arange(nNT), d); cols = np.arange(nNT * d)
    Aeq = coo_matrix((np.ones(nNT * d), (rows, cols)), shape=(nNT, nv)).tocsr()
    c = np.zeros(nv); c[iW + tr.wid[()]] = 1.0
    if gl is not None:
        c[gl] = eps
    bounds = [(0, None)] * (nNT * d) + [(None, None)] + [(0, None)] * nl + [(None, None)] * (nW + len(uid))
    res = _lp(c, Aub, bub, Aeq, np.ones(nNT), bounds)
    if res.status != 0:
        raise RuntimeError(f"gb_cvar_lp ({mode}) failed: {res.message}")
    xs = res.x; v1 = float(res.fun)
    if refine:
        Ptb = (1 - RHO_TB) * Pout + RHO_TB / Ko
        iEta2 = nv; iN = nv + 1; nv2 = iN + nW
        A.add([(int(j), float(c[j])) for j in np.nonzero(c)[0]], v1 + 1e-7 * max(1.0, abs(v1)))
        for h in tr.TM:
            lin1, lin2 = leaf_lin[h]; b1 = [(iN + tr.wid[h], -1.0)]
            A.add(b1 + lin1 + ([(iEta2, theta)] if theta > 0 else []), 0.0)
            if theta > 0:
                A.add(b1 + lin2 + [(iEta2, theta * (1 - 1 / (1 - alpha)))], 0.0)
        for h in tr.NT:
            x = tr.state(h)
            A.add([(iN + tr.wid[h], -1.0)] + [(iN + tr.wid[h + (y,)], Ptb[x, y]) for y in range(Ko)], 0.0)
        Aub2, bub2 = A.mat(nv2)
        Aeq2 = coo_matrix((np.ones(nNT * d), (rows, cols)), shape=(nNT, nv2)).tocsr()
        c2 = np.zeros(nv2); c2[iN + tr.wid[()]] = 1.0
        res2 = _lp(c2, Aub2, bub2, Aeq2, np.ones(nNT), bounds + [(None, None)] * (1 + nW))
        if res2.status == 0:
            xs = res2.x
    pol = {h: np.clip(xs[pid[h]:pid[h] + d], 0, None) / max(xs[pid[h]:pid[h] + d].clip(0).sum(), 1e-12) for h in tr.NT}
    lam = float(res.x[gl]) if gl is not None else None
    return dict(value=v1, pi=pol, eta=float(res.x[iEta]), lam=lam)

"""## Certified dynamic program on (state, cumulative loss) (Theorem 4)"""

def _loss_grids(Rout, T, G):
    lo, hi, mid = -float(Rout.max()), -float(Rout.min()), -float(Rout.mean())
    u = np.linspace(-1, 1, G); s = np.sign(u) * np.abs(u) ** 3
    one = np.where(s < 0, mid + s * (mid - lo), mid + s * (hi - mid))
    return [np.array([0.0])] + [t * one for t in range(1, T + 1)]


def dp_eval(Pout, C, Rout, nxt, T, alpha, theta, lam, eta, mode="global",
            r_state=None, G=17, kappa=None, keep=False):
    K, Ko = Pout.shape; d = Rout.shape[1]; nxo = np.asarray(nxt)
    a = (1 - theta) + theta / (1 - alpha)
    grids = _loss_grids(Rout, T, G)
    if theta > 0:
        Sx = np.tile([1 - theta, a], (K, 1)); Ix = np.tile([theta * eta, theta * (1 - 1 / (1 - alpha)) * eta], (K, 1))
    else:
        Sx = np.ones((K, 1)); Ix = np.zeros((K, 1))
    rect, nom, glob = mode in ("rect", "hybrid"), mode == "nominal", mode in ("global", "hybrid")
    nu = 0 if nom else Ko; nl = 1 if rect else 0
    nv = d + Ko + nu + nl; iV, iU, iL = d, d + Ko, d + Ko + nu
    ub = kappa * lam / a if (mode == "global" and kappa is not None) else None
    if ub is not None and ub * d < 1:
        return np.full(K, np.inf), None
    bounds = [(0, ub)] * d + [(None, None)] * (Ko + nu) + [(0, None)] * nl
    Aeq = np.zeros((1, nv)); Aeq[0, :d] = 1.0
    pols = []; V = None
    for t in range(T - 1, -1, -1):
        L = Sx.shape[1]; So, Io = Sx[nxo], Ix[nxo]
        nrow = Ko * L + (0 if nom else Ko * Ko) + (d if (rect and kappa is not None) else 0)
        A = np.zeros((nrow, nv)); bfix = np.zeros(nrow); r = 0
        for yp in range(Ko):
            A[r:r + L, :d] = -np.outer(So[yp], Rout[yp]); A[r:r + L, iV + yp] = -1.0; r += L
        ncut = r
        if not nom:
            for y in range(Ko):
                A[r:r + Ko, iV:iV + Ko] = np.eye(Ko); A[r:r + Ko, iU + y] = -1.0
                if rect:
                    A[r:r + Ko, iL] = -C[y]
                if glob:
                    bfix[r:r + Ko] = lam * C[y]
                r += Ko
        if rect and kappa is not None:
            A[r:r + d, :d] = a * np.eye(d); A[r:r + d, iL] = -kappa
            if glob:
                bfix[r:r + d] = kappa * lam
        A = csr_matrix(A); grid = grids[t]
        V = np.zeros((K, len(grid))); Pi = np.zeros((K, len(grid), d))
        sflat, iflat = So.ravel(), Io.ravel()
        for x in range(K):
            c = np.zeros(nv)
            c[(iV if nom else iU):(iV if nom else iU) + Ko] = Pout[x]
            if rect:
                c[iL] = r_state[x]
            for g, l in enumerate(grid):
                b = bfix.copy(); b[:ncut] = -(sflat * l + iflat)
                res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[1.0], bounds=bounds, method="highs")
                if res.status != 0:
                    return np.full(K, np.inf), None
                V[x, g] = res.fun; Pi[x, g] = res.x[:d]
        if keep:
            pols.append(Pi)
        if t > 0:
            s = np.diff(V, axis=1) / np.diff(grid)[None, :]
            Sx, Ix = s, V[:, :-1] - s * grid[None, :-1]
    return V[:, 0], ((grids, pols[::-1]) if keep else None)


def dp_solve(Pout, C, Rout, nxt, T, x0, alpha, theta, mode="global",
             eps=0.0, r_state=None, G=17, kappa=None, maxfev=60):
    a = (1 - theta) + theta / (1 - alpha)
    lo, hi = -T * float(Rout.max()), -T * float(Rout.min()); cnt = [0]; glob = mode in ("global", "hybrid")
    kw = dict(mode=mode, r_state=r_state, kappa=kappa)
    def f(lam, eta, GG=G):
        cnt[0] += 1
        return (lam * eps if glob else 0.0) + dp_eval(Pout, C, Rout, nxt, T, alpha, theta, lam, eta, G=GG, **kw)[0][x0]
    if theta == 0:
        lam, eta = 0.0, 0.0
        if glob:
            r = minimize_scalar(lambda l: f(abs(l), 0.0), bounds=(0, 4 * a), method="bounded", options=dict(maxiter=maxfev))
            lam = abs(r.x)
    elif glob:
        Gc = max(5, G // 3)
        cand = [(f(l, e, Gc), l, e) for l in a * np.array([0.05, 0.2, 0.5, 1.0, 2.0])
                for e in lo + (hi - lo) * np.array([0.35, 0.5, 0.65, 0.8])]
        _, l0, e0 = min(cand)
        r = minimize(lambda z: f(abs(z[0]), z[1]), [l0, e0], method="Nelder-Mead",
                     options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-5,
                                  initial_simplex=[[l0, e0], [l0 * 1.4, e0], [l0, e0 + 0.07 * (hi - lo)]]))
        lam, eta = abs(r.x[0]), r.x[1]
    else:
        lam = 0.0
        r = minimize_scalar(lambda e: f(0.0, e), bounds=(lo, hi), method="bounded",
                            options=dict(maxiter=maxfev // 2, xatol=1e-3 * (hi - lo)))
        eta = r.x
    V0, pol = dp_eval(Pout, C, Rout, nxt, T, alpha, theta, lam, eta, G=G, keep=True, **kw)
    return dict(value=(lam * eps if glob else 0.0) + float(V0[x0]), lam=lam, eta=eta,
                grids=pol[0], pols=pol[1], n_eval=cnt[0] + 1)


def simulate_dp_policy(P, Rout, nxt, T, x0, grids, pols, alpha, theta, N, rng):
    nxo = np.asarray(nxt); Ko = P.shape[1]; cum = P.cumsum(1)
    x = np.full(N, x0); l = np.zeros(N)
    for t in range(T):
        grid, Pi = grids[t], pols[t]
        if len(grid) == 1:
            w = Pi[x, 0]
        else:
            i0 = np.clip(np.searchsorted(grid, l) - 1, 0, len(grid) - 2)
            fr = np.clip((l - grid[i0]) / (grid[i0 + 1] - grid[i0]), 0, 1)[:, None]
            w = (1 - fr) * Pi[x, i0] + fr * Pi[x, i0 + 1]
        y = np.minimum((rng.random(N)[:, None] > cum[x]).sum(1), Ko - 1)
        l = l - (w * Rout[y]).sum(1); x = nxo[y]
    return risk_nominal(np.full(N, 1.0 / N), l, alpha, theta)

"""## Independent primal LPs and exact policy evaluation (checks of Theorems 2–3)"""

def path_loss(policy, Rout, h):
    return float(-sum(policy(h[:t]) @ Rout[h[t]] for t in range(len(h))))


def sup_static_risk_lp(Pout, C, Rout, nxt, T, x0, policy, alpha, theta,
                       mode="global", eps=0.0, r_state=None):
    """Independent primal LP for sup_Q  (CVaR dual form, no eta/lam)."""
    tr = get_tree(Pout.shape[1], T, nxt, x0); Ko = Pout.shape[1]
    qid = {h: i for i, h in enumerate([h for lv in tr.levels[1:] for h in lv])}
    nq = len(qid)
    gid = {}
    for h in tr.NT:
        x = tr.state(h)
        for y in np.nonzero(Pout[x] > 0)[0]:
            for yp in range(Ko):
                gid[(h, int(y), yp)] = nq + len(gid)
    iZ = nq + len(gid); nz = len(tr.TM) if theta > 0 else 0
    nv = iZ + nz
    E = _Rows(); U = _Rows()
    for h in tr.NT:
        x = tr.state(h); supp = np.nonzero(Pout[x] > 0)[0]
        for y in supp:
            ent = [(gid[(h, int(y), yp)], 1.0) for yp in range(Ko)]
            if h in qid:
                E.add(ent + [(qid[h], -Pout[x, y])], 0.0)
            else:
                E.add(ent, Pout[x, y])
        for yp in range(Ko):
            ent = [(gid[(h, int(y), yp)], 1.0) for y in supp] + [(qid[h + (yp,)], -1.0)]
            E.add(ent, 0.0)
        if mode in ("rect", "hybrid"):
            ent = [(gid[(h, int(y), yp)], C[y, yp]) for y in supp for yp in range(Ko)]
            if h in qid:
                U.add(ent + [(qid[h], -float(r_state[x]))], 0.0)
            else:
                U.add(ent, float(r_state[x]))
    if mode in ("global", "hybrid"):
        U.add([(j, C[y, yp]) for (h, y, yp), j in gid.items()], eps)
    L = np.array([path_loss(policy, Rout, h) for h in tr.TM])
    obj = np.zeros(nv)
    for k, h in enumerate(tr.TM):
        obj[qid[h]] = (1 - theta) * L[k]
    if theta > 0:
        for k, h in enumerate(tr.TM):
            obj[iZ + k] = theta * L[k]
            U.add([(iZ + k, 1.0), (qid[h], -1.0 / (1 - alpha))], 0.0)
        E.add([(iZ + k, 1.0) for k in range(nz)], 1.0)
    Aeq, beq = E.mat(nv)
    Aub, bub = U.mat(nv) if U.n else (None, None)
    res = linprog(-obj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"sup_static_risk_lp failed: {res.message}")
    return float(-res.fun)


def sup_static_risk_perturbed(Pout, C, Rout, nxt, T, x0, pol_real, alpha, theta,
                              mode, eps, r_state, kappa, s_grid):
    """Thm D independent primal over augmented support-expanded outcomes."""
    K, Ko = Pout.shape; d = Rout.shape[1]
    virt = [(y, -1, 0.0) for y in range(Ko)] + [(y, j, s) for y in range(Ko) for j in range(d) for s in s_grid]
    Ka = len(virt)
    Ra = np.array([Rout[y] - (s * np.eye(d)[j] if j >= 0 else 0.0) for (y, j, s) in virt])
    nxa = np.array([nxt[y] for (y, j, s) in virt])
    Pa = np.zeros((K, Ka)); Pa[:, :Ko] = Pout
    big = 1e6
    Ca = np.full((Ka, Ka), big)
    for i, (y, _, _) in enumerate(virt[:Ko]):
        for k2, (y2, j2, s2) in enumerate(virt):
            Ca[i, k2] = C[y, y2] + kappa * s2
    to_real = lambda h: tuple(virt[o][0] for o in h)
    return sup_static_risk_lp(Pa, Ca, Ra, nxa, T, x0, lambda h: pol_real(to_real(h)),
                              alpha, theta, mode, eps, r_state)


def true_static_risk(P, Rout, nxt, T, x0, policy, alpha, theta):
    probs, losses = [], []
    def rec(h, pr, loss):
        if len(h) == T:
            probs.append(pr); losses.append(loss); return
        x = x0 if not h else int(nxt[h[-1]]); w = policy(h)
        for y in np.nonzero(P[x] > 0)[0]:
            rec(h + (int(y),), pr * P[x, y], loss - w @ Rout[y])
    rec((), 1.0, 0.0)
    return risk_nominal(np.array(probs), np.array(losses), alpha, theta)


def tree_policy(pol):
    return lambda h: pol[h]


def markov_policy(pi, nxt, x0):
    return lambda h: pi[len(h), x0 if not h else int(nxt[h[-1]])]


def const_tree_policy(w):
    return lambda h: w

"""## Exact objects for the non-rectangularity example (Theorem 1, Proposition 1)"""

def static_budget_value(P, C, T, L, eps, prefix):
    K = P.shape[0]; t0 = len(prefix) - 1
    levels = [[tuple(prefix)]]
    for _ in range(t0, T):
        levels.append([h + (y,) for h in levels[-1] for y in range(K)])
    qidx = {h: i for i, h in enumerate([h for lv in levels[1:] for h in lv])}
    nq = len(qidx)
    gidx = {}
    for lv in levels[:-1]:
        for h in lv:
            for y in range(K):
                for yp in range(K):
                    gidx[(h, y, yp)] = nq + len(gidx)
    nv = nq + len(gidx); E = _Rows()
    for lv in levels[:-1]:
        for h in lv:
            xt = h[-1]
            for y in range(K):
                ent = [(gidx[(h, y, yp)], 1.0) for yp in range(K)]
                if h in qidx:
                    E.add(ent + [(qidx[h], -P[xt, y])], 0.0)
                else:
                    E.add(ent, P[xt, y])
            for yp in range(K):
                E.add([(gidx[(h, y, yp)], 1.0) for y in range(K)] + [(qidx[h + (yp,)], -1.0)], 0.0)
    Aeq, beq = E.mat(nv)
    cost = np.zeros(nv)
    for (h, y, yp), j in gidx.items():
        cost[j] = C[y, yp]
    obj = np.zeros(nv)
    for h in levels[-1]:
        obj[qidx[h]] = L(h)
    res = linprog(-obj, A_ub=cost[None, :], b_ub=[eps], A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    x = res.x
    Q = {h: x[j] for h, j in qidx.items()}
    spent = {h: sum(x[gidx[(h, y, yp)]] * C[y, yp] for y in range(K) for yp in range(K))
             for lv in levels[:-1] for h in lv}
    return float(-res.fun), dict(Q=Q, spent=spent)


def lagrangian_value(P, C, T, L, eps, prefix):
    K = P.shape[0]; t0 = len(prefix) - 1
    def v0(lam):
        def rec(h):
            if len(h) - 1 == T:
                return L(h)
            vals = [rec(h + (y,)) for y in range(K)]; xt = h[-1]
            return sum(P[xt, y] * max(vals[yp] - lam * C[y, yp] for yp in range(K)) for y in range(K))
        return rec(tuple(prefix))
    allL = [L(tuple(prefix) + p) for p in itertools.product(range(K), repeat=T - t0)]
    cmin = min(C[i, j] for i in range(K) for j in range(K) if i != j)
    hi_ = (max(allL) - min(allL)) / cmin + 1.0
    g = lambda lam: lam * eps + v0(lam)
    grid = np.linspace(0, hi_, 41); k = int(np.argmin([g(l) for l in grid]))
    res = minimize_scalar(g, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 40)]), method="bounded",
                          options=dict(xatol=1e-12))
    return float(min(res.fun, g(grid[k])))

"""## Simulation environments E1–E6 (Section 7.1, Table 1)"""

ENVS = ["E1", "E2", "E3", "E4", "E5", "E6"]
ENV_LABEL = {"E1": "E1 iid", "E2": "E2 regime dependence", "E3": "E3 endogenous regimes",
             "E4": "E4 idiosyncratic crash", "E5": "E5 structural break", "E6": "E6 joint crash"}


def _corr(d, rho):
    return rho * np.ones((d, d)) + (1 - rho) * np.eye(d)


def make_env(name, d=4, M=4, break_part="A"):
    rng = np.random.default_rng(1000)
    R_n = 1 if name == "E1" else 2
    vol = [0.9, 2.2]; mu = [np.full(d, 0.06), np.full(d, -0.10)]
    rho = [0.25, 0.25]; beta = 0.0; tail = None; stick = 2.0; stick_hi = None
    if name == "E2":
        rho = [0.15, 0.75]
    if name in ("E3", "E4", "E5", "E6"):
        rho = [0.15, 0.75]; beta = 2.5
    if name == "E4":
        tail = "idio"
    if name == "E6":
        tail = "joint"
    if name == "E5" and break_part == "B":
        stick = 0.8; stick_hi = 2.5; beta = 5.0
    atoms, q = [], []
    for z in range(R_n):
        S = _corr(d, rho[z]) * vol[z] ** 2
        g = rng.standard_normal((M, d)); g = (g - g.mean(0)) / g.std(0)
        a = mu[z] + g @ np.linalg.cholesky(S).T
        probs = np.full(M, 1.0 / M)
        if tail is not None:
            p_t = 0.03 if z == 0 else 0.08
            if tail == "idio":
                k = rng.integers(d); a[-1] = mu[z]; a[-1][k] = -7.0 * vol[z]
            else:
                a[-1] = mu[z] - (3.0 if z == 1 else 2.0) * vol[z] * (1 + 0.15 * rng.standard_normal(d))
            probs = np.concatenate([np.full(M - 1, (1 - p_t) / (M - 1)), [p_t]])
        if name == "E5" and break_part == "B" and z == 1:
            tilt = np.exp(-1.2 * a.mean(1) / vol[z]); probs = probs * tilt / (probs * tilt).sum()
        atoms.append(a); q.append(probs)
    K = R_n * M; R = np.vstack(atoms); ew = R.mean(1); bad = np.zeros(K)
    for z in range(R_n):
        bad[z * M:(z + 1) * M] = np.clip(-ew[z * M:(z + 1) * M] / (2.0 * vol[z]), 0, None)
    P = np.zeros((K, K))
    for z in range(R_n):
        for m in range(M):
            s = z * M + m
            if R_n == 1:
                P[s] = q[0]; continue
            st = stick if (stick_hi is None or z == 0) else stick_hi
            logit = np.array([st * (zp == z) + (beta * bad[s] if zp == 1 else 0.0) for zp in range(R_n)])
            pz = np.exp(logit - logit.max()); pz /= pz.sum()
            for zp in range(R_n):
                P[s, zp * M:(zp + 1) * M] = pz[zp] * q[zp]
    C = np.abs(R[:, None, :] - R[None, :, :]).sum(2)
    return dict(P=P, R=R, C=C, K=K, name=name)


def stationary(P):
    w, v = np.linalg.eig(P.T)
    mu = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))])); return mu / mu.sum()


def sample_chain(P, n, rng, x0=0):
    K = P.shape[0]; s = np.empty(n + 1, int); s[0] = x0
    cum = P.cumsum(1); u = rng.random(n)
    for t in range(n):
        s[t + 1] = min(np.searchsorted(cum[s[t]], u[t]), K - 1)
    return s


def sample_chain_switch(PA, PB, n, rng, x0=0):
    s = sample_chain(PA, n // 2, rng, x0)
    return np.concatenate([s, sample_chain(PB, n - n // 2, rng, s[-1])[1:]])


def minvar_weights(S):
    d_ = S.shape[0]
    r = minimize(lambda w: w @ S @ w, np.ones(d_) / d_, jac=lambda w: 2 * S @ w, method="SLSQP",
                 bounds=[(0, 1)] * d_, constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)])
    return r.x

"""## Monte Carlo replication: methods, regret, shift regret, coverage, certificates (Section 7, Table 2)"""

T_MC, ALPHA, THETA, DELTA = 3, 0.9, 0.5, 0.1
NS = [250, 1000, 4000]
MULTS = [1.0]
B_BOOT = 100
SHIFT = 0.02
SHIFT_METHODS = {"plug-in", "GB(m=1.0)", "RECT(m=1.0)", "HYB(m=1.0)", "GB(boot)", "RECT(boot)", "HYB(boot)",
                 "nested plug-in", "myopic mean-CVaR", "MinVar-LW"}


def mc_one_rep(args):
    env_name, n, rep = args
    env = make_env(env_name, break_part="B" if env_name == "E5" else "A")
    P, R, C, K = env["P"], env["R"], env["C"], env["K"]
    nxt = np.arange(K); D = C.max(); T = T_MC
    rng = np.random.default_rng(np.random.SeedSequence([ENVS.index(env_name), n, rep, 5]))
    s = sample_chain_switch(make_env("E5")["P"], P, n, rng) if env_name == "E5" else sample_chain(P, n, rng)
    Ph, nx = estimate_chain(s, K)
    mu = stationary(P)
    WD = np.array([wasserstein_finite(P[x], Ph[x], C) for x in range(K)])
    need = np.array([expected_path_cost(P, WD, nxt, T, x0) for x0 in range(K)])
    rows = []
    oracle = np.array([gb_cvar_lp(P, C, R, nxt, T, x0, ALPHA, THETA, "nominal", refine=False)["value"] for x0 in range(K)])

    def record(method, policies, values=None, extra=None):
        true = np.array([true_static_risk(P, R, nxt, T, x0, policies[x0], ALPHA, THETA) for x0 in range(K)])
        row = dict(env=env_name, n=n, rep=rep, method=method, regret=float(mu @ (true - oracle)),
                   true_risk=float(mu @ true))
        if values is not None:
            row["cert_ok"] = bool((values >= true - 1e-6).all())
            row["slack"] = float(mu @ (values - true))
            row["rel_slack"] = float(mu @ (values - true)) / max(float(mu @ np.abs(true)), 1e-9)
        if extra:
            row.update(extra)
        rows.append(row)

    def family(name, mode, cover, refine=True, **kw):
        sol = [gb_cvar_lp(Ph, C, R, nxt, T, x0, ALPHA, THETA, mode, refine=refine,
                          **{k: (v[x0] if k == "eps" else v) for k, v in kw.items()}) for x0 in range(K)]
        record(name, [tree_policy(z["pi"]) for z in sol], np.array([z["value"] for z in sol]),
               dict(cover=cover, budget=float(mu @ kw["eps"]) if "eps" in kw else np.nan))

    off = C[~np.eye(K, dtype=bool)].mean(); rho = SHIFT * off * T
    shift = {"shiftG": dict(mode="global", eps=rho), "shiftR": dict(mode="rect", r_state=np.full(K, rho / T))}
    sh_or = {k: np.array([gb_cvar_lp(P, C, R, nxt, T, x0, ALPHA, THETA, refine=False, **kw)["value"]
                          for x0 in range(K)]) for k, kw in shift.items()}
    _rec0 = record
    def record(method, policies, values=None, extra=None):
        _rec0(method, policies, values, extra)
        if method in SHIFT_METHODS:
            for k, kw in shift.items():
                sr = np.array([sup_static_risk_lp(P, C, R, nxt, T, x0, policies[x0], ALPHA, THETA, **kw)
                               for x0 in range(K)])
                rows[-1][k + "_regret"] = float(mu @ (sr - sh_or[k]))

    family("plug-in", "nominal", np.nan)
    for m in MULTS:
        rTV = tv_radius_anytime(nx, K, DELTA, m)
        J = calibrated_budget_tight(Ph, rTV, C, nxt, T)
        rW = tight_radius(Ph, rTV, C)
        cg, cr = bool((need <= J + 1e-9).all()), bool((WD <= rW + 1e-9).all())
        family(f"GB(m={m})", "global", cg, eps=J)
        family(f"RECT(m={m})", "rect", cr, r_state=rW)
        family(f"HYB(m={m})", "hybrid", cg and cr, eps=J, r_state=rW)
        if m == 1.0:
            rWl = np.minimum(D, D * rTV); Jl = calibrated_budget(Ph, rTV, rWl, nxt, T)
            family("GB-v4(m=1.0)", "global", bool((need <= Jl + 1e-9).all()), refine=False, eps=Jl)
    bc = boot_calibration(Ph, nx, C, nxt, T, rng, DELTA, B_BOOT)
    family("GB(boot)", "global", bool((need <= bc["eps"] + 1e-9).all()), eps=bc["eps"])
    family("RECT(boot)", "rect", bool((WD <= bc["r"] + 1e-9).all()), r_state=bc["r"])
    family("HYB(boot)", "hybrid",
           bool((need <= bc["eps_joint"] + 1e-9).all() and (WD <= bc["r_joint"] + 1e-9).all()),
           eps=bc["eps_joint"], r_state=bc["r_joint"])
    _, pi = solve_dp(Ph, C, bc["r"], R, nxt, T, ALPHA, THETA)
    record("nested-RECT(boot)", [markov_policy(pi, nxt, x0) for x0 in range(K)])
    _, pi = solve_dp(Ph, C, np.zeros(K), R, nxt, T, ALPHA, THETA)
    record("nested plug-in", [markov_policy(pi, nxt, x0) for x0 in range(K)])
    marg = np.bincount(s[1:], minlength=K) / n
    _, w = robust_step(marg, C, 0.0, R, np.zeros(K), ALPHA, THETA)
    record("myopic mean-CVaR", [const_tree_policy(w)] * K)
    record("EW", [const_tree_policy(np.ones(R.shape[1]) / R.shape[1])] * K)
    record("MinVar-LW", [const_tree_policy(minvar_weights(LedoitWolf().fit(R[s[1:]]).covariance_))] * K)
    return rows

"""## Long-horizon replication with the certified DP (Section 8)"""

def long_horizon_rep(args):
    T, rep, G, nsim = args
    env = make_env("E3"); P, R, C, K = env["P"], env["R"], env["C"], env["K"]; nxt = np.arange(K)
    rng = np.random.default_rng(np.random.SeedSequence([77, T, rep]))
    s = sample_chain(P, 1000, rng); Ph, nx = estimate_chain(s, K)
    x0 = int(np.argmax(stationary(P)))
    bc = boot_calibration(Ph, nx, C, nxt, T, rng, DELTA, B_BOOT)
    orc = dp_solve(P, C, R, nxt, T, x0, ALPHA, THETA, "nominal", G=G)
    base = simulate_dp_policy(P, R, nxt, T, x0, orc["grids"], orc["pols"], ALPHA, THETA, nsim,
                              np.random.default_rng(1))
    rows = []
    for name, mode, kw in (("plug-in", "nominal", {}),
                           ("GB(boot)", "global", dict(eps=bc["eps"][x0])),
                           ("RECT(boot)", "rect", dict(r_state=bc["r"])),
                           ("HYB(boot)", "hybrid", dict(eps=bc["eps_joint"][x0], r_state=bc["r_joint"]))):
        t0 = time.time(); z = dp_solve(Ph, C, R, nxt, T, x0, ALPHA, THETA, mode, G=G, **kw); sec = time.time() - t0
        true = simulate_dp_policy(P, R, nxt, T, x0, z["grids"], z["pols"], ALPHA, THETA, nsim,
                                  np.random.default_rng(1))
        tree = gb_cvar_lp(Ph, C, R, nxt, T, x0, ALPHA, THETA, mode, refine=False, **kw)["value"] if T <= 3 else np.nan
        rows.append(dict(T=T, rep=rep, method=name, value=z["value"], true_risk=true, regret=true - base,
                         slack=z["value"] - true, tree_value=tree, sec=sec,
                         n_lp=z["n_eval"] * T * K * G, tree_leaves=float(K) ** T))
    return rows

"""## Real data: Ken French ten industry portfolios (Section 9.1)"""

REAL = dict(K=6, QS=[0.10, 0.50, 0.90], T=2, REFIT=63 if MODE == "full" else 126,
            MULTS=[1.0, 0.25], BPS=5.0, KAPPA=1.0,
            START="2000-01-01" if MODE == "full" else "2010-01-01",
            END=os.environ.get("RWDP_END", "2026-09-30"))
DATA_SOURCE = os.environ.get("RWDP_SOURCE", "auto")
FRENCH_URLS = ["https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip",
               "https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/ftp/10_Industry_Portfolios_daily_CSV.zip",
               "http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip"]


def _parse_french(text):
    lines = text.splitlines(); out, hdr, started = [], None, False
    for ln in lines:
        s = ln.strip()
        if not started:
            if s.startswith(",") and hdr is None:
                hdr = [c.strip() for c in s.split(",")[1:]]; started = True
            continue
        parts = [c.strip() for c in s.split(",")]
        if len(parts) >= 2 and len(parts[0]) == 8 and parts[0].isdigit():
            out.append([parts[0]] + [float(v) for v in parts[1:len(hdr) + 1]])
        elif out:
            break
    df = pd.DataFrame(out, columns=["date"] + hdr)
    df.index = pd.to_datetime(df.pop("date"), format="%Y%m%d")
    return df.replace(-99.99, np.nan).dropna()


def _french_from_bytes(raw):
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw)); raw = z.read([f for f in z.namelist() if f.lower().endswith(".csv")][0])
    return _parse_french(raw.decode("latin-1"))


def load_returns():
    import glob
    src = DATA_SOURCE; start, end = REAL["START"], REAL["END"]
    if src in ("auto", "french10"):
        cand = [os.environ.get("RWDP_FILE", "")] + [f for pat in ("*10_Industry_Portfolios_daily*",
                                                                   "data/*10_Industry_Portfolios_daily*",
                                                                   "/content/*10_Industry_Portfolios_daily*")
                                                     for f in glob.glob(pat)]
        getters = [(f, (lambda f=f: open(f, "rb").read())) for f in cand if f and os.path.exists(f)]
        getters += [(u, (lambda u=u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}),
                                                            timeout=60).read())) for u in FRENCH_URLS]
        for tag, get in getters:
            try:
                r = _french_from_bytes(get()); r = r[(r.index >= start) & (r.index <= end)]
                if len(r) < 1500:
                    raise ValueError("too few rows")
                print(f"[data] Ken French 10 industries ({tag}), daily, {r.index[0].date()} .. {r.index[-1].date()}, n={len(r)}")
                return r, None, "french10"
            except Exception as e:
                print(f"[data] French source failed ({tag}): {e}")
        if src == "french10":
            raise RuntimeError("French data unavailable: download 10_Industry_Portfolios_daily_CSV.zip and upload it")
    if src in ("auto", "yahoo"):
        try:
            import yfinance as yf
            tick = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
            px = yf.download(tick, start=start, end=end, auto_adjust=True, progress=False)["Close"].dropna()
            r = 100 * px.pct_change().dropna()
            if len(r) < 1500:
                raise ValueError("too few rows")
            print(f"[data] Yahoo sector ETFs, daily, {r.index[0].date()} .. {r.index[-1].date()}, n={len(r)}, d={r.shape[1]}")
            return r, None, "yahoo"
        except Exception as e:
            if src == "yahoo":
                raise
            print("[data] Yahoo failed (", e, ") -> Riskfolio test file (SMOKE TEST ONLY)")
    path = "data/stock_prices.csv"
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/dcajasn/Riskfolio-Lib/master/tests/stock_prices.csv", path)
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    r = 100 * px.pct_change().dropna()
    print(f"[data] Riskfolio test prices, {r.index[0].date()} .. {r.index[-1].date()}, n={len(r)}, d={r.shape[1]}")
    return r, ("SPY" if "SPY" in r.columns else None), "riskfolio"

"""## Real-data models, backtest, evaluation and bootstrap intervals (Section 9)"""

class RealData:
    def __init__(self):
        ret, proxy, self.source = load_returns()
        mkt = ret[proxy] if proxy else ret.mean(1)
        vol21 = mkt.rolling(21).std(); mom5 = mkt.rolling(5).mean()
        ok = vol21.notna() & mom5.notna()
        self.ret = ret[ok]; self.RV = self.ret.values; self.N, self.d = self.RV.shape
        self.F = np.column_stack([mkt[ok].values, vol21[ok].values, mom5[ok].values])
        self.ew = self.RV.mean(1); self.dates = self.ret.index
        if self.source == "riskfolio":
            self.TRAIN0, self.VAL_END = 252, 504
        else:
            self.TRAIN0 = 756; self.VAL_END = 756 + int(0.3 * (self.N - 756))
        K = REAL["K"]
        Xf = self.F[:self.TRAIN0]; self.mu_f, self.sd_f = Xf.mean(0), Xf.std(0) + 1e-9
        self.km = KMeans(K, n_init=10, random_state=0).fit((Xf - self.mu_f) / self.sd_f)
        self.lab = self.km.predict((self.F - self.mu_f) / self.sd_f)


def _lazy(solver):
    cache = {}
    def f(x):
        if x not in cache:
            cache[x] = solver(x)
        return cache[x]
    return f


def fit_real(D, tau, rng):
    K, T, kap = REAL["K"], REAL["T"], REAL["KAPPA"]; M = len(REAL["QS"]) + 1; Ko = K * M
    lab = D.lab[:tau + 1]; RV = D.RV[:tau + 1]; ew = D.ew[:tau + 1]
    bucket = np.zeros(tau + 1, int); Rout = np.zeros((Ko, D.d))
    for k in range(K):
        idx = np.nonzero(lab == k)[0]
        if len(idx) == 0:
            Rout[k * M:(k + 1) * M] = RV.mean(0); continue
        qs = np.quantile(ew[idx], REAL["QS"])
        b = np.searchsorted(qs, ew[idx]); bucket[idx] = b
        for j in range(M):
            sel = idx[b == j]
            Rout[k * M + j] = RV[sel].mean(0) if len(sel) else RV[idx].mean(0)
    outc = lab * M + bucket; nxt = np.repeat(np.arange(K), M)
    Pout, nx = estimate_kernel(lab[:-1], outc[1:], K, Ko)
    C = np.abs(Rout[:, None, :] - Rout[None, :, :]).sum(2)
    def tree(mode, **kw):
        return _lazy(lambda x0: gb_cvar_lp(Pout, C, Rout, nxt, T, x0, ALPHA, THETA, mode,
                                           kappa=None if mode == "nominal" else kap,
                                           **{k: (v[x0] if k == "eps" else v) for k, v in kw.items()})["pi"][()])
    def nested(r):
        box = {}
        def f(x0):
            if "pi" not in box:
                box["pi"] = solve_dp(Pout, C, r, Rout, nxt, T, ALPHA, THETA, kappa=kap)[1]
            return box["pi"][0, x0]
        return f
    models = {"plug-in": tree("nominal")}
    cal = {}
    for m in REAL["MULTS"]:
        rTV = tv_radius_anytime(nx, Ko, DELTA, m)
        r = tight_radius(Pout, rTV, C); J = calibrated_budget_tight(Pout, rTV, C, nxt, T)
        cal[f"m={m}"] = dict(r=r, eps=J, r_joint=r, eps_joint=J)
    cal["boot"] = boot_calibration(Pout, nx, C, nxt, T, rng, DELTA, B_BOOT)
    for tag, c in cal.items():
        models[f"GB({tag})"] = tree("global", eps=c["eps"])
        models[f"RECT({tag})"] = tree("rect", r_state=c["r"])
        models[f"HYB({tag})"] = tree("hybrid", eps=c["eps_joint"], r_state=c["r_joint"])
        models[f"nested-RECT({tag})"] = nested(c["r"])
    S = LedoitWolf().fit(RV).covariance_
    models["EW"] = np.ones(D.d) / D.d
    models["MinVar-LW"] = minvar_weights(S)
    mu_ = RV.mean(0)
    f = lambda w: -(mu_ @ w) + 5.0 * w @ S @ w
    models["Markowitz-LW"] = minimize(f, np.ones(D.d) / D.d, jac=lambda w: -mu_ + 10.0 * S @ w,
                                      method="SLSQP", bounds=[(0, 1)] * D.d,
                                      constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)]).x
    sub = RV[-1500:]; emp = np.ones(len(sub)) / len(sub)
    _, models["myopic mean-CVaR (raw)"] = robust_step(emp, None, 0.0, sub, np.zeros(len(sub)), ALPHA, THETA)
    return models


_D = None
def _real_window(args):
    tau, t_end = args
    mods = fit_real(_D, tau, np.random.default_rng([2026, tau])); out = {}
    for t in range(tau, t_end):
        x = int(_D.lab[t])
        for name, mdl in mods.items():
            out.setdefault(name, []).append(mdl(x) if callable(mdl) else mdl)
    return {k: np.array(v) for k, v in out.items()}


def run_real_period(D, t0, t1):
    global _D
    _D = D
    jobs = [(tau, min(tau + REAL["REFIT"], t1 - 1)) for tau in range(t0, t1 - 1, REAL["REFIT"])]
    outs = [_real_window(j) for j in jobs]
    return {k: np.vstack([o[k] for o in outs]) for k in outs[0]}, np.arange(t0, t1 - 1)


def pnl(D, W, dates, bps):
    out = {}
    for name, w in W.items():
        r1 = D.RV[dates + 1]; gross = (w * r1).sum(1)
        drift = w * (1 + r1 / 100); drift /= drift.sum(1, keepdims=True)
        prev = np.vstack([np.ones(D.d) / D.d, drift[:-1]]); turn = np.abs(w - prev).sum(1)
        out[name] = dict(net=gross - bps / 100.0 * turn, turn=turn)
    return out


def perf(net, turn):
    r = net / 100; mean, sd = r.mean() * 252, r.std(ddof=1) * np.sqrt(252)
    dn = np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(252)
    cum = np.cumprod(1 + r); mdd = float(np.max(1 - cum / np.maximum.accumulate(cum)))
    es = cvar_disc(np.ones(len(r)) / len(r), -r, 0.95)
    obj = (1 - THETA) * (-r.mean()) + THETA * cvar_disc(np.ones(len(r)) / len(r), -r, ALPHA)
    return dict(ann_ret=mean, ann_vol=sd, sharpe=mean / sd, sortino=mean / dn, maxdd=mdd, es95=es,
                obj_meanCVaR=100 * obj, turnover=turn.mean())


def stationary_bootstrap(n, B, L, rng):
    out = np.empty((B, n), int)
    for b in range(B):
        idx = rng.integers(n)
        for i in range(n):
            out[b, i] = idx
            idx = rng.integers(n) if rng.random() < 1.0 / L else (idx + 1) % n
    return out


FAMILIES = ("GB", "RECT", "HYB", "nested-RECT")


def real_main():
    t0 = time.time(); D = RealData(); rng = np.random.default_rng(2026)
    Wv, dv = run_real_period(D, D.TRAIN0, D.VAL_END)
    Pv = pnl(D, Wv, dv, REAL["BPS"])
    val = pd.DataFrame([dict(name=k, **perf(Pv[k]["net"], Pv[k]["turn"])) for k in Wv])
    chosen = {}
    for famname in FAMILIES:
        sub = val[val.name.str.startswith(famname + "(")]
        chosen[famname] = sub.sort_values("obj_meanCVaR").iloc[0]["name"]
    print("validation choice (lowest realised mean-CVaR loss):", chosen)
    Wt, dt = run_real_period(D, D.VAL_END, D.N)
    keep = ["plug-in", *chosen.values(), "EW", "MinVar-LW", "Markowitz-LW", "myopic mean-CVaR (raw)"]
    Wt = {k: Wt[k] for k in keep}
    rows, rets = [], {}
    for bps in (0.0, 5.0, 10.0):
        Pt = pnl(D, Wt, dt, bps)
        for k in Wt:
            rows.append(dict(name=k, bps=bps, **perf(Pt[k]["net"], Pt[k]["turn"]),
                             eff_n_assets=float(np.mean(1.0 / (Wt[k] ** 2).sum(1)))))
            rets[(k, bps)] = Pt[k]["net"]
    res = pd.DataFrame(rows)
    idx = stationary_bootstrap(len(dt), 1000, 10, rng)
    sh = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
    ob = lambda x: 100 * ((1 - THETA) * (-x.mean() / 100) + THETA * cvar_disc(np.ones(len(x)) / len(x), -x / 100, ALPHA))
    ci = []
    for k in Wt:
        a = rets[(k, 5.0)]
        for ref in ("EW", "MinVar-LW", "plug-in"):
            b = rets[(ref, 5.0)]
            ds = np.array([sh(a[i]) - sh(b[i]) for i in idx]); do = np.array([ob(a[i]) - ob(b[i]) for i in idx])
            ci.append(dict(name=k, ref=ref, d_sharpe=sh(a) - sh(b),
                           ds_lo=np.quantile(ds, .025), ds_hi=np.quantile(ds, .975),
                           d_obj=ob(a) - ob(b), do_lo=np.quantile(do, .025), do_hi=np.quantile(do, .975)))
    ci_df = pd.DataFrame(ci)
    cum = pd.DataFrame({k: np.cumprod(1 + rets[(k, 5.0)] / 100) for k in Wt}, index=D.dates[dt + 1])
    print(f"real data done in {time.time() - t0:.0f}s")
    return dict(choice=dict(source=D.source, chosen=chosen, n_test=int(len(dt)),
                            start=str(D.dates[dt[0]].date()), end=str(D.dates[dt[-1] + 1].date())),
                validation=val, test=res, ci=ci_df, cum=cum)

"""## Unit tests (Appendix A)"""

def _line(K):
    s = np.arange(K, dtype=float); return np.abs(s[:, None] - s[None, :])


def _rand_problem(seed, K=3, d=2):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(K), size=K); C = _line(K); R = rng.normal(0, 1.0, (K, d))
    return rng, P, C, R, np.arange(K)


def test_cvar_matches_RU():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.dirichlet(np.ones(7)); f = rng.normal(size=7); a = rng.uniform(0.1, 0.95)
        etas = np.concatenate([f, np.linspace(f.min(), f.max(), 2000)])
        assert abs(min(e + p @ np.maximum(f - e, 0) / (1 - a) for e in etas) - cvar_disc(p, f, a)) < 1e-9


def test_robust_step_dual_equals_primal():
    rng = np.random.default_rng(1); K, d, alpha = 5, 3, 0.8
    for theta in (0.0, 0.5, 1.0):
        for _ in range(3):
            phat = rng.dirichlet(np.ones(K)); C = _line(K); r = rng.uniform(0.05, 0.8)
            R = rng.normal(0, 0.02, (K, d)); W = rng.normal(0, 0.01, K); pi = rng.dirichlet(np.ones(d))
            val, _ = robust_step(phat, C, r, R, W, alpha, theta, pi_fixed=pi)
            f = -R @ pi + W
            def prim(e):
                g = (1 - theta) * f + theta * np.maximum(f - e, 0) / (1 - alpha)
                A = np.zeros((K, K * K))
                for y in range(K):
                    A[y, y * K:(y + 1) * K] = 1
                res = linprog(-np.tile(g, K), A_ub=C.ravel()[None], b_ub=[r], A_eq=A, b_eq=phat, bounds=(0, None), method="highs")
                return theta * e - res.fun
            grid = np.linspace(f.min() - 1e-3, f.max() + 1e-3, 200); k = int(np.argmin([prim(e) for e in grid]))
            res = minimize_scalar(prim, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 199)]), method="bounded", options=dict(xatol=1e-12))
            assert abs(val - min(res.fun, prim(grid[k]))) < 1e-6


def test_time_inconsistency_counterexample():
    eta, eps = 0.1, 0.1
    P = np.array([[1 - eta, eta], [1 - eta, eta]]); C = _line(2)
    L = lambda h: float(h[1] == 1 and h[2] == 1)
    static, _ = static_budget_value(P, C, 2, L, eps, (0,))
    assert abs(static - 0.2 / 1.9) < 1e-9
    rho1 = {h1: static_budget_value(P, C, 2, L, eps, (0, h1))[0] for h1 in (0, 1)}
    nested = max((1 - eta - a) * rho1[0] + (eta + a) * rho1[1] for a in np.linspace(0, eps, 2001))
    assert abs(nested - 0.04) < 1e-9 and static > nested + 0.06
    for seed in range(3):
        rng = np.random.default_rng(10 + seed); Pr = rng.dirichlet(np.ones(3), size=3)
        tab = {p: rng.normal() for p in itertools.product(range(3), repeat=3)}
        e = rng.uniform(0.05, 0.6)
        assert abs(static_budget_value(Pr, _line(3), 2, lambda h: tab[tuple(h)], e, (0,))[0]
                   - lagrangian_value(Pr, _line(3), 2, lambda h: tab[tuple(h)], e, (0,))) < 1e-6


def test_budget_augmented_consistency():
    eta, eps = 0.1, 0.1
    P = np.array([[1 - eta, eta], [1 - eta, eta]]); C = _line(2)
    L = lambda h: float(h[1] == 1 and h[2] == 1)
    _, info = static_budget_value(P, C, 2, L, eps, (0,))
    for h1 in (0, 1):
        q1 = info["Q"][(0, h1)]
        if q1 < 1e-9:
            continue
        cond = sum(info["Q"][(0, h1, y)] * L((0, h1, y)) for y in range(2)) / q1
        assert abs(cond - static_budget_value(P, C, 2, L, info["spent"][(0, h1)] / q1, (0, h1))[0]) < 1e-7


def test_thmB_value_equals_independent_sup_lp():
    for seed in range(4):
        rng, P, C, R, nxt = _rand_problem(30 + seed)
        for theta in (0.0, 0.5, 1.0):
            for mode in ("global", "rect", "nominal"):
                eps = rng.uniform(0.05, 0.6); rs = rng.uniform(0.05, 0.4, 3)
                sol = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, theta, mode, eps=eps, r_state=rs)
                if mode == "nominal":
                    chk = true_static_risk(P, R, nxt, 2, 0, tree_policy(sol["pi"]), 0.8, theta)
                else:
                    chk = sup_static_risk_lp(P, C, R, nxt, 2, 0, tree_policy(sol["pi"]), 0.8, theta, mode, eps, rs)
                assert abs(sol["value"] - chk) < 1e-6, (seed, theta, mode, sol["value"], chk)


def test_thmB_policy_optimal_vs_random_history_policies():
    for seed in range(3):
        rng, P, C, R, nxt = _rand_problem(40 + seed); eps = 0.3
        sol = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, 0.5, "global", eps=eps)
        tr = get_tree(3, 2, nxt, 0)
        for _ in range(10):
            pol = {h: rng.dirichlet(np.ones(2)) for h in tr.NT}
            assert sup_static_risk_lp(P, C, R, nxt, 2, 0, tree_policy(pol), 0.8, 0.5, "global", eps) >= sol["value"] - 1e-7


def test_thmB_reduces_to_risk_neutral_GB_and_shadow_price():
    rng, P, C, R, nxt = _rand_problem(50)
    vals, lams = [], []
    eg = np.linspace(0.05, 0.8, 7)
    for e in eg:
        z = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.9, 0.0, "global", eps=e); vals.append(z["value"]); lams.append(z["lam"])
        Lf = lambda h, pol=z["pi"]: path_loss(tree_policy(pol), R, h[1:])
        assert abs(lagrangian_value(P, C, 2, Lf, e, (0,)) - z["value"]) < 1e-6
    v = np.array(vals); assert (np.diff(v) >= -1e-9).all() and (np.diff(v, 2) <= 1e-7).all()
    h = 1e-4
    for e in (0.2, 0.5):
        v1 = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.9, 0.5, "global", eps=e + h)["value"]
        v0 = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.9, 0.5, "global", eps=e - h)["value"]
        lam = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.9, 0.5, "global", eps=e)["lam"]
        assert abs((v1 - v0) / (2 * h) - lam) < 1e-3 * max(1, lam)


def test_thmD_support_expanding_ambiguity():
    for seed in range(3):
        rng, P, C, R, nxt = _rand_problem(80 + seed)
        for theta, mode in ((0.5, "global"), (0.0, "global"), (0.5, "rect")):
            eps = 0.6; rs = np.full(3, 0.3); kappa = 1.0
            z = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, theta, mode, eps=eps, r_state=rs, kappa=kappa)
            base = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, theta, mode, eps=eps, r_state=rs)
            assert z["value"] >= base["value"] - 1e-8
            pol = tree_policy(z["pi"])
            v_small = sup_static_risk_perturbed(P, C, R, nxt, 2, 0, pol, 0.8, theta, mode, eps, rs, kappa, [0.5])
            v_big = sup_static_risk_perturbed(P, C, R, nxt, 2, 0, pol, 0.8, theta, mode, eps, rs, kappa,
                                              [0.5, 2.0, 8.0, 32.0, 128.0])
            assert v_small <= v_big + 1e-8 <= z["value"] + 2e-6, (v_small, v_big, z["value"])
            assert abs(v_big - z["value"]) < 1e-3 * max(1.0, abs(z["value"])), (seed, theta, mode, v_big, z["value"])


def test_nominal_tree_lp_equals_exact_oracle_and_nested_is_suboptimal():
    rng, P, C, R, nxt = _rand_problem(60, K=4, d=3)
    z = gb_cvar_lp(P, C, R, nxt, 3, 0, 0.9, 0.5, "nominal")
    assert abs(z["value"] - true_static_risk(P, R, nxt, 3, 0, tree_policy(z["pi"]), 0.9, 0.5)) < 1e-8
    _, pi = solve_dp(P, C, np.zeros(4), R, nxt, 3, 0.9, 0.5)
    assert true_static_risk(P, R, nxt, 3, 0, markov_policy(pi, nxt, 0), 0.9, 0.5) >= z["value"] - 1e-9


def test_thmC_exact_budget_covers_and_is_tight():
    rng = np.random.default_rng(5); C = _line(3); u = np.linspace(0, 1, 51)
    simplex = np.array([[a, b, 1 - a - b] for a in u for b in u if a + b <= 1 + 1e-12])
    for _ in range(6):
        p = rng.dirichlet(np.ones(3)); g = rng.normal(size=3); tau = rng.uniform(0.05, 0.5)
        best = max(wasserstein_finite(p, q, C) + q @ g for q in simplex if 0.5 * np.abs(q - p).sum() <= tau)
        val = tv_sup_transport(p, C, g, tau)
        assert best <= val + 1e-9 and val - best < 0.04 * (C.max() + np.ptp(g)), (best, val)
    rng = np.random.default_rng(70); K = 4
    P = rng.dirichlet(np.ones(K) * 0.7, size=K); C = _line(K); D = C.max(); nxt = np.arange(K); bad = 0; reps = 100
    for _ in range(reps):
        s = sample_chain(P, 600, rng); fail = False
        for m in (150, 300, 600):
            Ph, nx = estimate_chain(s[:m + 1], K)
            rTV = tv_radius_anytime(nx, K, 0.1)
            J = calibrated_budget_tight(Ph, rTV, C, nxt, 3)
            assert (J <= calibrated_budget(Ph, rTV, np.minimum(D, D * rTV), nxt, 3) + 1e-9).all()
            WD = np.array([wasserstein_finite(P[x], Ph[x], C) for x in range(K)])
            if any(expected_path_cost(P, WD, nxt, 3, x0) > J[x0] + 1e-9 for x0 in range(K)):
                fail = True
        bad += fail
    assert bad / reps <= 0.1


def test_hybrid_set_lp_and_dominance():
    for seed in range(3):
        rng, P, C, R, nxt = _rand_problem(90 + seed)
        for theta in (0.0, 0.5):
            eps = 0.25; rs = np.array([0.2, 0.15, 0.3])
            z = {md: gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, theta, md, eps=eps, r_state=rs)
                 for md in ("global", "rect", "hybrid")}
            chk = sup_static_risk_lp(P, C, R, nxt, 2, 0, tree_policy(z["hybrid"]["pi"]), 0.8, theta, "hybrid", eps, rs)
            assert abs(chk - z["hybrid"]["value"]) < 1e-6
            assert z["hybrid"]["value"] <= min(z["global"]["value"], z["rect"]["value"]) + 1e-8


def test_propE_refinement_keeps_value_and_lowers_nominal_risk():
    for seed in range(3):
        rng, P, C, R, nxt = _rand_problem(110 + seed)
        for mode in ("global", "rect", "hybrid"):
            kw = dict(eps=0.5, r_state=np.full(3, 0.3))
            z0 = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, 0.5, mode, refine=False, **kw)
            z1 = gb_cvar_lp(P, C, R, nxt, 2, 0, 0.8, 0.5, mode, refine=True, **kw)
            sup1 = sup_static_risk_lp(P, C, R, nxt, 2, 0, tree_policy(z1["pi"]), 0.8, 0.5, mode, **kw)
            assert abs(sup1 - z0["value"]) < 1e-5
            Ps = (1 - RHO_TB) * P + RHO_TB / 3
            n0 = true_static_risk(Ps, R, nxt, 2, 0, tree_policy(z0["pi"]), 0.8, 0.5)
            n1 = true_static_risk(Ps, R, nxt, 2, 0, tree_policy(z1["pi"]), 0.8, 0.5)
            assert n1 <= n0 + 1e-6


def test_thmBprime_dp_is_upper_bound_and_converges():
    rng, P, C, R, nxt = _rand_problem(31)
    for T, mode in ((2, "global"), (3, "global"), (3, "rect"), (2, "hybrid"), (3, "nominal")):
        kw = dict(eps=0.3, r_state=np.full(3, 0.15))
        z = gb_cvar_lp(P, C, R, nxt, T, 0, 0.8, 0.5, mode, refine=False, **kw)
        lam = z["lam"] or 0.0; add = lam * 0.3 if mode in ("global", "hybrid") else 0.0
        v = [add + dp_eval(P, C, R, nxt, T, 0.8, 0.5, lam, z["eta"], mode, r_state=kw["r_state"], G=G)[0][0]
             for G in (9, 33)]
        assert v[0] >= v[1] - 1e-7 >= z["value"] - 2e-7 and v[1] - z["value"] < 0.03 * max(1, abs(z["value"])), (T, mode, v, z["value"])
    s = dp_solve(P, C, R, nxt, 3, 0, 0.8, 0.5, "nominal", G=17)
    sim = simulate_dp_policy(P, R, nxt, 3, 0, s["grids"], s["pols"], 0.8, 0.5, 200000, np.random.default_rng(0))
    assert sim <= s["value"] + 0.02 and s["value"] >= z["value"] - 1e-7


def test_W_le_D_TV_and_tvmax():
    rng = np.random.default_rng(7); K = 5; C = _line(K); D = C.max()
    for _ in range(30):
        p, q = rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K))
        assert wasserstein_finite(p, q, C) <= D * 0.5 * np.abs(p - q).sum() + 1e-9
        g = rng.normal(size=K); tau = rng.uniform(0, 0.5)
        A_ub = np.vstack([np.hstack([np.eye(K), -np.eye(K)]), np.concatenate([np.zeros(K), np.ones(K)])[None]])
        b_ub = np.concatenate([p, [tau]])
        res = linprog(-np.concatenate([g, np.zeros(K)]), A_ub=A_ub, b_ub=b_ub,
                      A_eq=np.concatenate([np.ones(K), np.zeros(K)])[None], b_eq=[1.0], bounds=(0, None), method="highs")
        assert abs(tv_max(p, g, tau) - (-res.fun)) < 1e-9


def test_french_parser_on_synthetic_file():
    txt = ("This file was created by CMPT_IND_RETS_DAILY using the 202409 CRSP database.\n"
           "It contains value- and equal-weighted returns for 10 industry portfolios.\n\n"
           "  Average Value Weighted Returns -- Daily\n"
           ",NoDur,Durbl,Manuf\n19260701,   0.06,   0.08,  -0.10\n19260702,   0.20, -99.99,   0.30\n"
           "19260706,   0.10,   0.12,   0.05\n\n  Average Equal Weighted Returns -- Daily\n"
           ",NoDur,Durbl,Manuf\n19260701,   9.00,   9.00,   9.00\n")
    df = _parse_french(txt)
    assert list(df.columns) == ["NoDur", "Durbl", "Manuf"] and len(df) == 2
    assert abs(df.iloc[1, 1] - 0.12) < 1e-12 and str(df.index[0].date()) == "1926-07-01"


def run_tests():
    print("=" * 70, "\nUNIT TESTS\n" + "=" * 70)
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for name, f in tests:
        t0 = time.time(); f(); print(f"  passed  {name}  ({time.time() - t0:.1f}s)")
    print(f"{len(tests)} tests passed.")

"""## Reporting helper and run configuration (Appendix B, Table 16)"""

def tci(x, level=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), np.nan
    return x.mean(), stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)



R_MC = 4 if MODE == "quick" else 30
LH = dict(TS=[3, 6], G=11, REPS=2, NSIM=20000) if MODE == "quick" else \
     dict(TS=[3, 6, 12], G=21, REPS=4, NSIM=50000)


def _run_mc(env_name, reps):
    jobs = [(env_name, n, r) for n in NS for r in range(reps)]; t0 = time.time()
    out = [mc_one_rep(j) for j in jobs]
    df = pd.DataFrame([r for rr in out for r in rr])
    print(f"=== mc {env_name}: {reps} reps/cell, {time.time() - t0:.0f}s ===")
    print(df.groupby(["n", "method"]).regret.mean().unstack("n").round(3).to_string())
    return df


def long_horizon_main():
    t0 = time.time()
    jobs = [(T, r, LH["G"], LH["NSIM"]) for T in LH["TS"] for r in range(LH["REPS"])]
    out = [long_horizon_rep(j) for j in jobs]
    df = pd.DataFrame([r for rr in out for r in rr])
    print(f"long-horizon DP done in {time.time() - t0:.0f}s")
    return df

"""---
# Part II — Experiments

## Step 1. Numerical verification of the theory (Appendix A, Table 15)
"""

t_all = time.time()

run_tests()

"""## Step 2. Non-rectangularity example (Section 3, Theorem 1, Figure 1)"""

import matplotlib
FIG_DIR = os.environ.get("FIG_DIR", "figures")
if FIG_DIR:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt


def show_figure(fig, name):
    """Save the figure to FIG_DIR (default) or show it interactively."""
    if FIG_DIR:
        os.makedirs(FIG_DIR, exist_ok=True)
        path = os.path.join(FIG_DIR, name + ".png")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"[figure] saved {path}")
    else:
        plt.show()
    plt.close(fig)

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e4e0", "legend.frameon": False,
                     "figure.dpi": 150})
COL = {"plug-in": "#eb6834", "GB(boot)": "#2a78d6", "RECT(boot)": "#1baf7a", "HYB(boot)": "#6250d6",
       "HYB(m=1.0)": "#b08be8", "nested plug-in": "#e87ba4", "myopic mean-CVaR": "#8a8984", "MinVar-LW": "#c9a400"}

eta = 0.1; P = np.array([[1 - eta, eta], [1 - eta, eta]]); C = _line(2)
L = lambda h: float(h[1] == 1 and h[2] == 1); eg = np.linspace(0.01, 0.4, 14)
st = [static_budget_value(P, C, 2, L, e, (0,))[0] for e in eg]
fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.plot(eg, st, color="#2a78d6", marker="o", ms=4, label="global budget (exact LP)")
ax.plot(eg, [min(1, eta + e) ** 2 for e in eg], color="#eb6834", marker="s", ms=3.5,
        label="nested one-step restrictions")
ax.set_xlabel("budget eps"); ax.set_ylabel("worst-case value"); ax.legend(fontsize=7)
fig.tight_layout(); show_figure(fig, "figure1_nonrectangularity")

"""## Step 3. Monte Carlo study: run all six environments (Section 7)

Prints mean regret per environment as it goes.
"""

print("=" * 70, "\nMONTE CARLO (Thm A, B, C, D, Prop E)\n" + "=" * 70)
mc = pd.concat([_run_mc(e, R_MC) for e in ENVS], ignore_index=True)

"""## Step 4. Robust value and budget multiplier on the E3 kernel (Section 7.2, Theorem 2, Figure 2)"""

envs = [e for e in ENVS if e in set(mc.env)]
nrep = int(mc.groupby(["env", "n", "method"]).size().min())


def table(col, title, methods=None):
    print(f"\n=== {title} (mean ± t95, {nrep} reps) ===")
    rows = []
    for (e, n, m), g in mc.groupby(["env", "n", "method"]):
        if (methods is None or m in methods) and g[col].notna().any():
            mu_, hw = tci(g[col]); rows.append(dict(env=e, n=n, method=m, cell=f"{mu_:.3f}±{hw:.3f}"))
    print(pd.DataFrame(rows).pivot_table(index=["env", "n"], columns="method", values="cell",
                                         aggfunc="first").to_string())


env = make_env("E3"); Pm, Rm, Cm = env["P"], env["R"], env["C"]; nxt = np.arange(env["K"])
eg = np.linspace(0.0, 3.0, 13); vv, ll, rr, hh = [], [], [], []
for e in eg:
    z = gb_cvar_lp(Pm, Cm, Rm, nxt, T_MC, 0, ALPHA, THETA, "global", eps=e, refine=False)
    vv.append(z["value"]); ll.append(z["lam"])
    rs = np.full(env["K"], e / T_MC)
    rr.append(gb_cvar_lp(Pm, Cm, Rm, nxt, T_MC, 0, ALPHA, THETA, "rect", r_state=rs, refine=False)["value"])
    hh.append(gb_cvar_lp(Pm, Cm, Rm, nxt, T_MC, 0, ALPHA, THETA, "hybrid", eps=e / 2, r_state=rs,
                         refine=False)["value"])
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
axs[0].plot(eg, vv, color="#2a78d6", marker="o", ms=3.5, label="global budget eps")
axs[0].plot(eg, rr, color="#1baf7a", marker="s", ms=3.5, label="rectangular radius eps/T")
axs[0].plot(eg, hh, color="#6250d6", marker="^", ms=3.5, label="hybrid: radius eps/T, budget eps/2")
axs[0].set_xlabel("eps"); axs[0].set_ylabel("robust mean-CVaR value"); axs[0].legend(fontsize=7)
axs[1].plot(eg, ll, color="#6250d6", marker="o", ms=3.5)
axs[1].set_xlabel("eps"); axs[1].set_ylabel("lam* = dV/deps")
fig.tight_layout(); show_figure(fig, "figure2_value_multiplier")
print("\n[Thm B illustration, E3, x0=0] eps:", np.round(eg, 2).tolist())
print("  global value:", np.round(vv, 3).tolist())
print("  rect(eps/T) value:", np.round(rr, 3).tolist())
print("  hybrid value:", np.round(hh, 3).tolist())
print("  lam*:", np.round(ll, 3).tolist())

"""## Step 5. Regret under the true law (Section 7.3, Table 3, Figure 3)"""

table("regret", "TABLE 1: regret vs exact oracle, true law")

for col, yl in (("regret", "regret vs oracle (true law)"),):
    fig, axs = plt.subplots(2, 3, figsize=(8.4, 5.2), sharex=True)
    for ax, e in zip(axs.ravel(), envs):
        for key, col_ in COL.items():
            g = mc[(mc.env == e) & (mc.method == key)]
            if g[col].notna().sum() == 0:
                continue
            g = g.groupby("n")[col]; mm = g.mean(); hw = g.apply(lambda x: tci(x)[1])
            ax.errorbar(mm.index, mm.values, yerr=hw.values, color=col_, marker="o", ms=3.5,
                        capsize=2, lw=1.3, label=key)
        ax.set_xscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
        ax.xaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_yscale("symlog", linthresh=0.02); ax.set_title(ENV_LABEL[e], fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7)
    fig.supxlabel("sample size n", y=0.08); fig.supylabel(yl)
    fig.tight_layout(rect=(0.02, 0.12, 1, 1)); show_figure(fig, "figure3_regret_true_law")

"""## Step 6. Regret under worst-case shifts (Section 7.4, Tables 4–5, Figure 4)"""

table("shiftG_regret", "TABLE 2a: regret vs robust oracle, worst GLOBAL shift of the truth")
table("shiftR_regret", "TABLE 2b: same, worst RECTANGULAR shift (equal total size)")

for col, yl in (("shiftG_regret", "regret vs robust oracle (shifted law)"),):
    fig, axs = plt.subplots(2, 3, figsize=(8.4, 5.2), sharex=True)
    for ax, e in zip(axs.ravel(), envs):
        for key, col_ in COL.items():
            g = mc[(mc.env == e) & (mc.method == key)]
            if g[col].notna().sum() == 0:
                continue
            g = g.groupby("n")[col]; mm = g.mean(); hw = g.apply(lambda x: tci(x)[1])
            ax.errorbar(mm.index, mm.values, yerr=hw.values, color=col_, marker="o", ms=3.5,
                        capsize=2, lw=1.3, label=key)
        ax.set_xscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
        ax.xaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_yscale("symlog", linthresh=0.02); ax.set_title(ENV_LABEL[e], fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7)
    fig.supxlabel("sample size n", y=0.08); fig.supylabel(yl)
    fig.tight_layout(rect=(0.02, 0.12, 1, 1)); show_figure(fig, "figure4_regret_global_shift")

"""## Step 7. Global versus rectangular: paired comparisons (Section 7.5, Table 6, Figure 5)"""

print("\n=== TABLE 3: paired A-B (negative = A better), t95; Holm across table ===")
rows = []
pairs = [("GB", "RECT"), ("HYB", "RECT"), ("HYB", "GB")]
for col in ("regret", "shiftG_regret", "shiftR_regret", "slack"):
    for tag in [f"m={m}" for m in MULTS] + ["boot"]:
        for A_, B_ in pairs:
            for e in envs:
                for n in NS:
                    a = mc[(mc.env == e) & (mc.n == n) & (mc.method == f"{A_}({tag})")].sort_values("rep")[col].values
                    b = mc[(mc.env == e) & (mc.n == n) & (mc.method == f"{B_}({tag})")].sort_values("rep")[col].values
                    dd = a - b; mu_, hw = tci(dd)
                    sd = dd.std(ddof=1) if len(dd) > 1 else np.nan
                    p = 1.0 if not sd or np.isnan(sd) or sd < 1e-14 else 2 * stats.t.sf(abs(mu_) / (sd / np.sqrt(len(dd))), len(dd) - 1)
                    rows.append(dict(metric=col, cal=tag, pair=f"{A_}-{B_}", env=e, n=n, diff=mu_,
                                     lo=mu_ - hw, hi=mu_ + hw, p=p))
t3 = pd.DataFrame(rows)
order = np.argsort(t3.p.values); adj = np.empty(len(t3)); run = 0.0
for k, i_ in enumerate(order):
    run = max(run, (len(t3) - k) * t3.p.values[i_]); adj[i_] = min(1.0, run)
t3["p_holm"] = adj
summ = t3.groupby(["metric", "cal", "pair"]).apply(lambda g: pd.Series(dict(
    mean_diff=g["diff"].mean(), A_better=int((g.hi < 0).sum()), B_better=int((g.lo > 0).sum()),
    A_better_holm=int(((g.p_holm < 0.05) & (g["diff"] < 0)).sum()),
    B_better_holm=int(((g.p_holm < 0.05) & (g["diff"] > 0)).sum()), cells=len(g))))
print(summ.round(4).to_string())

fig, axs = plt.subplots(1, 2, figsize=(8, 3.3))
for ax, tag in zip(axs, ("m=1.0", "boot")):
    for fam, mk, cl in (("GB", "o", "#2a78d6"), ("HYB", "s", "#6250d6")):
        a = mc[mc.method == f"{fam}({tag})"].groupby(["env", "n"]).slack.mean()
        b = mc[mc.method == f"RECT({tag})"].groupby(["env", "n"]).slack.mean()
        ax.scatter(b.values, a.values, marker=mk, s=20, color=cl, label=fam)
    lim = [max(1e-3, min(ax.get_xlim()[0], ax.get_ylim()[0])),
           max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color="#52514e", ls="--", lw=0.8); ax.set_title(f"calibration: {tag}", fontsize=8)
    ax.set_xlabel("certificate slack, RECT"); ax.set_ylabel("certificate slack"); ax.legend(fontsize=7)
fig.tight_layout(); show_figure(fig, "figure5_certificate_slack")

"""## Step 8. Certificates (Section 7.6, Tables 7–9) and ablation (Section 7.7, Table 10)"""

print("\n=== TABLE 4: certificates — coverage, validity, slack vs true risk ===")
cm = mc[mc.method.str.match(r"(GB|RECT|HYB)")]
t4 = cm.groupby(["env", "n", "method"]).agg(cover=("cover", "mean"), cert_ok=("cert_ok", "mean"),
                                            rel_slack=("rel_slack", "mean")).round(3)
print(t4.unstack("method").to_string())
pl = mc[mc.method == "plug-in"].groupby(["env", "n"]).agg(cert_ok=("cert_ok", "mean"),
                                                          rel_slack=("rel_slack", "mean")).round(3)
print("\nplug-in (no certificate; slack < 0 = optimism):"); print(pl.unstack("n").to_string())
ab = mc[mc.method.isin(["GB-v4(m=1.0)", "GB(m=1.0)"])].groupby(["method", "n"]).agg(
    budget=("budget", "mean"), slack=("slack", "mean"), regret=("regret", "mean")).round(3)
print("\nablation v4 (D*TV, no tie-break) vs v5 (Thm C + Prop E):"); print(ab.unstack("n").to_string())

"""## Step 9. Long horizons with the certified DP (Section 8, Table 11, Figure 6)"""

print("=" * 70, "\nLONG HORIZON (Thm B')\n" + "=" * 70)
lh = long_horizon_main()

if lh is not None and len(lh):
    print(f"\n=== TABLE 5: convex DP (Thm B'), E3, n=1000, {lh.rep.nunique()} samples ===")
    g = lh.groupby(["T", "method"]).agg(certified=("value", "mean"), tree_LP=("tree_value", "mean"),
                                        true_risk=("true_risk", "mean"), regret=("regret", "mean"),
                                        slack=("slack", "mean"), seconds=("sec", "mean"),
                                        small_LPs=("n_lp", "mean"), tree_leaves=("tree_leaves", "mean"))
    print(g.round(3).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for m_, c_ in (("plug-in", "#eb6834"), ("GB(boot)", "#2a78d6"),
                   ("RECT(boot)", "#1baf7a"), ("HYB(boot)", "#6250d6")):
        s_ = lh[lh.method == m_].groupby("T").mean(numeric_only=True)
        axs[0].plot(s_.index, s_.regret, marker="o", ms=3.5, color=c_, label=m_)
        axs[1].plot(s_.index, s_.slack, marker="o", ms=3.5, color=c_, label=m_)
    axs[0].set_xlabel("horizon T"); axs[0].set_ylabel("regret (true law)"); axs[0].legend(fontsize=7)
    axs[1].set_xlabel("horizon T"); axs[1].set_ylabel("certified value - realised risk")
    axs[1].axhline(0, color="#52514e", lw=0.8)
    fig.tight_layout(); show_figure(fig, "figure6_long_horizon")

"""## Step 10. Real-data backtest (Section 9: validation Table 12, test Table 13, intervals Table 14, Figure 7)"""

print("=" * 70, "\nREAL-DATA BACKTEST\n" + "=" * 70)
try:
    real = real_main()
except Exception as e:
    print("real-data backtest skipped:", e); real = None

if real is not None:
    ch = real['choice']
    print(f"\n=== REAL DATA ({ch['source']}, test {ch['start']}..{ch['end']}, n={ch['n_test']}); "
          f"validation-chosen: {ch['chosen']} ===")
    if ch["source"] == "riskfolio":
        print("    NOTE: fallback smoke-test data set; not suitable for the paper.")
    print("\nvalidation (5 bps):"); print(real['validation'].round(3).to_string(index=False))
    print("\ntest:"); print(real['test'].round(3).to_string(index=False))
    print("\npaired stationary-bootstrap 95% CIs (5 bps):")
    print(real['ci'].round(3).to_string(index=False))
    cum = real['cum']
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k in cum.columns:
        ax.plot(cum.index, cum[k], lw=1.6 if any(k.startswith(f) for f in ("GB", "HYB")) else 1.0, label=k)
    ax.set_ylabel("net wealth (5 bps)"); ax.set_yscale("log"); ax.legend(ncol=3, fontsize=6.5)
    fig.tight_layout(); show_figure(fig, "figure7_real_data_wealth")

"""## Total run time"""

print(f"\nTotal {time.time() - t_all:.0f}s (MODE={MODE}).")