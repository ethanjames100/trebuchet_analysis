#!/usr/bin/env python3
"""
Fixed vs hinged counterweight "seesaw" trebuchet -- Lagrangian model and range comparison
===========================================================================================

GEOMETRY (x to the right, y up, pivot at (0, H), g = 9.81 m/s^2)
    phi   : elevation angle of the LONG arm above the horizontal (counter-clockwise positive)
    long arm  (length b) carries the projectile m at its tip   r_p = ( b cos phi , H + b sin phi)
    short arm (length a) carries the counterweight M            r_s = (-a cos phi , H - a sin phi)
    beam: uniform, mass Mb, total length a+b  ->  I_beam = Mb (a^3+b^3) / (3 (a+b)),
          centre of mass s = (b-a)/2 along the long arm.
    Start: long tip resting on the ground  ->  phi0 = -arcsin(H/b)  (short end raised).

DROP (identical for both designs)
    The counterweight free-falls a height h and first engages the beam with v0 = sqrt(2 g h).
      fixed  : plastic impact, counterweight sticks rigidly to the short end.
      hinged : counterweight hangs on a massless inextensible rope of length l from the short
               end; it falls past the end (rope slack) and the rope snaps taut when the weight
               is directly below the end.  The snap impulse acts along the (vertical) rope.
    h = 0 gives the classical "release from rest" start of both designs.

FIXED (1 DOF, phi)
    I_f = I_beam + m b^2 + M a^2,   K = M a - Mb s - m b
    L = 1/2 I_f phi_dot^2 + g K sin(phi)
    EOM:  I_f phi_ddot = g K cos(phi)
    impact (angular momentum about the pivot):  I_f phi_dot+ = M v0 a cos(phi0)

HINGED (2 DOF, phi and rope angle psi from the downward vertical)
    weight: x_w = -a cos(phi) + l sin(psi),  y_w = H - a sin(phi) - l cos(psi)
    L = 1/2 I0 phi_dot^2 + 1/2 M l^2 psi_dot^2 + M a l sin(phi-psi) phi_dot psi_dot
        + g K sin(phi) + g M l cos(psi),            I0 = I_beam + m b^2 + M a^2
    EOM:  I0 phi_dd + M a l sin(phi-psi) psi_dd = g K cos(phi) + M a l cos(phi-psi) psi_d^2
          l psi_dd + a sin(phi-psi) phi_dd = -a cos(phi-psi) phi_d^2 - g sin(psi)
    snap:  phi_dot+ = M a cos(phi0) v0 / (I_beam + m b^2 + M a^2 cos^2(phi0)),
           psi_dot+ = -a sin(phi0) phi_dot+ / l      (weight keeps zero horizontal velocity)

PROJECTILE
    on the arm : r_p(t) = (b cos phi(t), H + b sin phi(t)),  v_p = b phi_dot (-sin phi, cos phi)
    after release at t_r:  x'' = 0,  y'' = -g   ->  x_land = x_r + u t_f,
                           t_f = (w + sqrt(w^2 + 2 g y_r)) / g
    "Maximal range" = max over the release instant of x_land (measured from the pivot).

Usage:  python3 trebuchet_compare.py [--quick] [--outdir DIR] [--no-opt] [--n-random N]
Needs numpy, scipy, matplotlib.
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution, minimize_scalar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

G = 9.81
DESIGNS = ("fixed", "hinged")
# Shortest rope considered, in units of the short arm a. Much shorter ropes make the idealised
# rope snap (vertical impulse only, weight keeps zero horizontal velocity) store energy in an
# absurdly fast tiny pendulum, which an optimiser will happily exploit.
L_MIN = 0.5


# ----------------------------------------------------------------------------------------
# Parameters and derived quantities
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    m: float = 1.0    # projectile mass [kg]
    M: float = 50.0   # counterweight mass [kg]
    Mb: float = 5.0   # beam mass [kg]
    a: float = 1.0    # short arm length [m]
    b: float = 3.0    # long arm length [m]
    H: float = 2.4    # pivot height [m]   (need 0 < H < b)
    h: float = 1.5    # counterweight free-fall height before it first engages the beam [m]
    l: float = 1.5    # rope length [m] (hinged design only)

    def __post_init__(self):
        if not (0.0 < self.H < self.b):
            raise ValueError("need 0 < H < b so that the long tip can start on the ground")

    @property
    def I_beam(self):  # beam inertia about the pivot
        return self.Mb * (self.a**3 + self.b**3) / (3.0 * (self.a + self.b))

    @property
    def s(self):       # beam centre of mass, measured along the long arm
        return 0.5 * (self.b - self.a)

    @property
    def I_bm(self):    # beam + projectile
        return self.I_beam + self.m * self.b**2

    @property
    def I_0(self):     # beam + projectile + counterweight at the short end
        return self.I_bm + self.M * self.a**2

    @property
    def K(self):       # net static torque arm (>0: counterweight side heavier)
        return self.M * self.a - self.Mb * self.s - self.m * self.b

    @property
    def phi0(self):
        return -np.arcsin(self.H / self.b)

    @property
    def y_end0(self):  # initial height of the short-arm end
        return self.H - self.a * np.sin(self.phi0)

    @property
    def v0(self):
        return np.sqrt(2.0 * G * self.h)


# ----------------------------------------------------------------------------------------
# Equations of motion
# ----------------------------------------------------------------------------------------
def initial_state(design: str, p: Params) -> np.ndarray:
    """State just after the impact (fixed) or rope snap (hinged)."""
    c0, s0 = np.cos(p.phi0), np.sin(p.phi0)
    if design == "fixed":
        om = p.M * p.a * c0 * p.v0 / p.I_0
        return np.array([p.phi0, om])
    om = p.M * p.a * c0 * p.v0 / (p.I_bm + p.M * p.a**2 * c0**2)
    ps = -p.a * s0 * om / p.l
    return np.array([p.phi0, 0.0, om, ps])


def rhs_fixed(t, y, p: Params):
    phi, om = y
    return [om, G * p.K * np.cos(phi) / p.I_0]


def hinged_accel(phi, psi, om, ps, p: Params):
    k = p.M * p.a * p.l
    sd, cd = np.sin(phi - psi), np.cos(phi - psi)
    r1 = G * p.K * np.cos(phi) + k * cd * ps**2
    r2 = -k * cd * om**2 - G * p.M * p.l * np.sin(psi)
    A11, A12, A22 = p.I_0, k * sd, p.M * p.l**2
    det = A11 * A22 - A12**2
    return (r1 * A22 - A12 * r2) / det, (A11 * r2 - A12 * r1) / det


def rhs_hinged(t, y, p: Params):
    phi, psi, om, ps = y
    al, be = hinged_accel(phi, psi, om, ps, p)
    return [om, ps, al, be]


def rope_tension(y, p: Params):
    """Rope tension from the counterweight's own equation of motion; must stay >= 0."""
    phi, psi, om, ps = y
    al, be = hinged_accel(phi, psi, om, ps, p)
    xdd = (p.a * np.cos(phi) * om**2 + p.a * np.sin(phi) * al
           - p.l * np.sin(psi) * ps**2 + p.l * np.cos(psi) * be)
    ydd = (p.a * np.sin(phi) * om**2 - p.a * np.cos(phi) * al
           + p.l * np.cos(psi) * ps**2 + p.l * np.sin(psi) * be)
    return p.M * (-np.sin(psi) * xdd + np.cos(psi) * (ydd + G))


def energy(design: str, y, p: Params):
    """Total mechanical energy T+V of the (taut-rope) Lagrangian system."""
    if design == "fixed":
        phi, om = y
        return 0.5 * p.I_0 * om**2 - G * p.K * np.sin(phi)
    phi, psi, om, ps = y
    T = (0.5 * p.I_0 * om**2 + 0.5 * p.M * p.l**2 * ps**2
         + p.M * p.a * p.l * np.sin(phi - psi) * om * ps)
    V = -G * p.K * np.sin(phi) - G * p.M * p.l * np.cos(psi)
    return T + V


# ----------------------------------------------------------------------------------------
# Integration
# ----------------------------------------------------------------------------------------
@dataclass
class Trajectory:
    design: str
    p: Params
    sol: object
    t_end: float
    limit: str  # sweep | stall | slack | ground | tmax | fail


def simulate(design: str, p: Params, t_max: float = 20.0, rtol: float = 1e-10,
             atol: float = 1e-12) -> Trajectory:
    y0 = initial_state(design, p)
    iom = 1 if design == "fixed" else 2

    def ev_sweep(t, y, *_):   # arm reaches horizontal: forward release no longer possible
        return y[0]
    ev_sweep.terminal, ev_sweep.direction = True, 1

    def ev_stall(t, y, *_):   # arm stops turning
        return y[iom]
    ev_stall.terminal, ev_stall.direction = True, -1

    events, names = [ev_sweep, ev_stall], ["sweep", "stall"]
    if design == "hinged":
        def ev_slack(t, y, *_):   # rope tension crosses zero -> taut-rope model invalid beyond
            return rope_tension(y, p)
        ev_slack.terminal, ev_slack.direction = True, -1

        def ev_ground(t, y, *_):  # counterweight reaches the ground
            return p.H - p.a * np.sin(y[0]) - p.l * np.cos(y[1])
        ev_ground.terminal, ev_ground.direction = True, -1
        events += [ev_slack, ev_ground]
        names += ["slack", "ground"]

    rhs = rhs_fixed if design == "fixed" else rhs_hinged
    span = (0.0, t_max)
    forced = None
    if design == "hinged":
        if p.y_end0 - p.l <= 0.0:          # weight would start below ground
            forced = "ground"
        elif rope_tension(y0, p) < 0.0:    # rope slack immediately after the snap
            forced = "slack"
        if forced:
            span = (0.0, 1e-9)
    sol = solve_ivp(rhs, span, y0, method="DOP853", args=(p,), rtol=rtol, atol=atol,
                    events=events, dense_output=True)
    if sol.status == -1:
        return Trajectory(design, p, sol, 0.0, "fail")
    limit = forced or "tmax"
    if forced is None and sol.status == 1:
        tmin = np.inf
        for nm, te in zip(names, sol.t_events):
            if len(te) and te[0] < tmin:
                tmin, limit = te[0], nm
    return Trajectory(design, p, sol, float(sol.t[-1]), limit)


# ----------------------------------------------------------------------------------------
# Projectile: release, ballistic flight and range
# ----------------------------------------------------------------------------------------
def landing_x(phi, om, p: Params):
    """x where a projectile released from the arm tip lands (y = 0), from the pivot axis."""
    x = p.b * np.cos(phi)
    y = np.maximum(p.H + p.b * np.sin(phi), 0.0)
    u = -p.b * om * np.sin(phi)
    w = p.b * om * np.cos(phi)
    tf = (w + np.sqrt(w * w + 2.0 * G * y)) / G
    return x + u * tf


@dataclass
class Result:
    R: float
    phi_rel_deg: float
    t_rel: float
    v_rel: float
    launch_deg: float
    eta: float        # projectile mechanical energy / counterweight potential energy released
    ke_w_frac: float  # counterweight kinetic energy at release / potential energy released
    limit: str

    @property
    def restricted(self):  # window cut short by rope slack / ground contact (lower bound)
        return self.limit in ("slack", "ground")


NAN_RESULT = Result(*([np.nan] * 7), "fail")


def best_release(tr: Trajectory) -> Result:
    if tr.limit == "fail" or tr.sol is None:
        return NAN_RESULT
    p, sol, d = tr.p, tr.sol, tr.design
    iom = 1 if d == "fixed" else 2
    ts = np.linspace(0.0, tr.t_end, 600)
    Y = sol.sol(ts)
    R = landing_x(Y[0], Y[iom], p)
    if not np.any(np.isfinite(R)):
        return NAN_RESULT
    i = int(np.nanargmax(R))
    t_best = ts[i]
    if tr.t_end > 1e-6:
        lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, len(ts) - 1)]
        fun = lambda t: -landing_x(sol.sol(t)[0], sol.sol(t)[iom], p)
        res = minimize_scalar(fun, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-12})
        if -res.fun >= R[i]:
            t_best = float(res.x)
    y = sol.sol(t_best)
    phi, om = y[0], y[iom]
    u, w = -p.b * om * np.sin(phi), p.b * om * np.cos(phi)
    yr = p.H + p.b * np.sin(phi)
    E_proj = 0.5 * p.m * (u * u + w * w) + p.m * G * yr
    if d == "fixed":
        yw0, yw1, vw2 = p.y_end0 + p.h, p.H - p.a * np.sin(phi), (p.a * om) ** 2
    else:
        psi, ps = y[1], y[3]
        yw0 = p.y_end0 - p.l + p.h
        yw1 = p.H - p.a * np.sin(phi) - p.l * np.cos(psi)
        vw2 = (p.a * om) ** 2 + (p.l * ps) ** 2 + 2 * p.a * p.l * np.sin(phi - psi) * om * ps
    drop = p.M * G * (yw0 - yw1)
    eta = E_proj / drop if drop > 0 else np.nan
    kefrac = 0.5 * p.M * vw2 / drop if drop > 0 else np.nan
    return Result(float(landing_x(phi, om, p)), float(np.degrees(phi)), t_best,
                  float(p.b * abs(om)), float(np.degrees(np.arctan2(w, u))), eta, kefrac,
                  tr.limit)


def max_range(design: str, p: Params) -> Result:
    try:
        return best_release(simulate(design, p))
    except Exception:
        return NAN_RESULT


# ----------------------------------------------------------------------------------------
# Self-tests: the code must reproduce the physics it claims to model
# ----------------------------------------------------------------------------------------
def _lagrangian(design, q, qd, p: Params):
    """Independent L(q, qd) built from Cartesian positions (velocities by finite difference)."""
    phi, dphi = q[0], qd[0]
    # Cartesian positions and (kinematic) velocities of projectile and counterweight
    yp = p.H + p.b * np.sin(phi)
    vp = p.b * dphi * np.array([-np.sin(phi), np.cos(phi)])
    if design == "fixed":
        yw = p.H - p.a * np.sin(phi)
        vw = p.a * dphi * np.array([np.sin(phi), -np.cos(phi)])
    else:
        psi, dpsi = q[1], qd[1]
        yw = p.H - p.a * np.sin(phi) - p.l * np.cos(psi)
        vw = np.array([p.a * np.sin(phi) * dphi + p.l * np.cos(psi) * dpsi,
                       -p.a * np.cos(phi) * dphi + p.l * np.sin(psi) * dpsi])
    T = 0.5 * p.I_beam * dphi**2 + 0.5 * p.m * vp @ vp + 0.5 * p.M * vw @ vw
    V = G * (p.Mb * (p.H + p.s * np.sin(phi)) + p.m * yp + p.M * yw)
    return T - V


def el_residual(design, y, qdd, p: Params):
    """Euler-Lagrange residual  d/dt(dL/dqd) - dL/dq  for the hand-derived accelerations."""
    n = 1 if design == "fixed" else 2
    q, qd = np.array(y[:n], float), np.array(y[n:], float)
    qdd = np.array(qdd, float)
    L = lambda q_, qd_: _lagrangian(design, q_, qd_, p)

    def dL_dqd(q_, qd_):
        out = np.zeros(n)
        for j in range(n):
            d = np.zeros(n); d[j] = 1e-3   # L is quadratic in qd, so this difference is exact
            out[j] = (L(q_, qd_ + d) - L(q_, qd_ - d)) / 2e-3
        return out

    dt = 2e-4
    dp =(dL_dqd(q + qd * dt, qd + qdd * dt) - dL_dqd(q - qd * dt, qd - qdd * dt)) / (2 * dt)
    dq = np.zeros(n)
    for j in range(n):
        d = np.zeros(n); d[j] = 1e-5
        dq[j] = (L(q + d, qd) - L(q - d, qd)) / 2e-5
    return dp - dq, np.maximum(np.abs(dq), 1.0)


def run_selftests(p: Params) -> bool:
    ok = True

    def report(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # 1. landing_x for a release from the arm tip at ground level vs x_r + v^2 sin(2 alpha)/g
    v = 20.0
    alpha = np.pi / 2 + p.phi0
    expect = p.b * np.cos(p.phi0) + v**2 * np.sin(2 * alpha) / G
    got = landing_x(p.phi0, v / p.b, p)
    report("ballistic flight", abs(got - expect) < 1e-9,
           f"landing_x = {got:.4f} m, textbook {expect:.4f} m")

    # 2. fixed design: numerical integration vs closed-form first integral
    tr = simulate("fixed", p)
    ts = np.linspace(0, tr.t_end, 200)
    Y = tr.sol.sol(ts)
    om_an = np.sqrt(Y[1, 0] ** 2 + 2 * G * p.K / p.I_0 * (np.sin(Y[0]) - np.sin(p.phi0)))
    err = np.max(np.abs(Y[1] - om_an) / np.maximum(om_an, 1e-9))
    report("fixed: ODE vs analytic energy integral", err < 1e-7, f"max rel. err {err:.1e}")

    # 3. numerical Euler-Lagrange residual of the hand-derived EOM, both designs
    for d in DESIGNS:
        tr = simulate(d, p)
        worst = 0.0
        for t in np.linspace(0, tr.t_end, 6):
            y = tr.sol.sol(t)
            qdd = [rhs_fixed(0, y, p)[1]] if d == "fixed" else rhs_hinged(0, y, p)[2:]
            res, scale = el_residual(d, y, qdd, p)
            worst = max(worst, float(np.max(np.abs(res) / scale)))
        report(f"{d}: Euler-Lagrange residual", worst < 1e-4, f"max |residual|/scale {worst:.1e}")

    # 4. hinged design conserves energy while the rope is taut
    tr = simulate("hinged", p)
    Y = tr.sol.sol(np.linspace(0, tr.t_end, 300))
    E = np.array([energy("hinged", Y[:, k], p) for k in range(Y.shape[1])])
    drift = np.max(np.abs(E - E[0])) / max(abs(E[0]), 1.0)
    report("hinged: energy conservation", drift < 1e-8, f"max rel. drift {drift:.1e}")

    # 5. impact / snap can only dissipate energy
    ke0 = 0.5 * p.M * p.v0**2
    yf, yh = initial_state("fixed", p), initial_state("hinged", p)
    kef = energy("fixed", yf, p) + G * p.K * np.sin(p.phi0)
    keh = energy("hinged", yh, p) + G * p.K * np.sin(p.phi0) + G * p.M * p.l
    report("impact/snap dissipate energy", kef <= ke0 and keh <= ke0,
           f"KE before {ke0:.1f} J -> fixed {kef:.1f} J, hinged {keh:.1f} J")
    return ok


# ----------------------------------------------------------------------------------------
# Studies
# ----------------------------------------------------------------------------------------
def scan(base: Params, builder, values):
    out = {d: [] for d in DESIGNS}
    for x in values:
        try:
            p = builder(base, x)
        except ValueError:
            for d in DESIGNS:
                out[d].append(NAN_RESULT)
            continue
        for d in DESIGNS:
            out[d].append(max_range(d, p))
    return out


def scan_definitions(base: Params, n: int):
    cap = base.y_end0 - 0.05
    return [
        ("Counterweight mass  M / m", lambda b_, x: replace(b_, M=x * b_.m), np.geomspace(3, 300, n), True),
        ("Drop height  h  [m]", lambda b_, x: replace(b_, h=x), np.linspace(0, 4, n), False),
        ("Arm ratio  b / a", lambda b_, x: replace(b_, b=x * b_.a, H=b_.H / b_.b * x * b_.a),
         np.linspace(1.5, 6, n), False),
        ("Pivot height  H / b", lambda b_, x: replace(b_, H=x * b_.b), np.linspace(0.5, 0.97, n), False),
        ("Rope length  l  [m]", lambda b_, x: replace(b_, l=x), np.linspace(L_MIN * base.a, cap, n), False),
        ("Beam mass  Mb / m", lambda b_, x: replace(b_, Mb=x * b_.m), np.geomspace(0.5, 40, n), True),
    ]


def ratio_map(base, xs, ys, build):
    """R_hinged / R_fixed on a grid (rows = ys, cols = xs). Fixed design ignores the rope."""
    Z = np.full((len(ys), len(xs)), np.nan)
    for j, x in enumerate(xs):
        for i, y in enumerate(ys):
            try:
                p = build(x, y)
            except ValueError:
                continue
            rf, rh = max_range("fixed", p).R, max_range("hinged", p).R
            if np.isfinite(rf) and np.isfinite(rh) and rf > 1e-6 and rh > 0:
                Z[i, j] = rh / rf
    return Z


def random_study(base: Params, n: int, seed: int, h_max: float = 4.0):
    """Random designs: M/m, Mb/m log-uniform; b/a, H/b, h, l uniform. h_max = 0 -> rest start."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        a = 1.0
        b = rng.uniform(1.5, 6.0) * a
        H = rng.uniform(0.5, 0.97) * b
        p0 = replace(base, a=a, b=b, H=H)
        lf = rng.uniform(L_MIN * a, 0.95 * p0.y_end0)
        p = replace(p0, M=base.m * np.exp(rng.uniform(np.log(3), np.log(300))),
                    Mb=base.m * np.exp(rng.uniform(np.log(0.5), np.log(20))),
                    h=rng.uniform(0.0, h_max) if h_max > 0 else 0.0, l=lf)
        rf, rh = max_range("fixed", p), max_range("hinged", p)
        rows.append((rf, rh, p))
    return rows


def optimise_geometry(design: str, base: Params, seed=0, maxiter=25, popsize=10):
    """Best range over the geometry (b/a, H/b and, if hinged, rope length) at fixed masses/h."""
    bounds = [(1.5, 6.0), (0.5, 0.97)] + ([(0.0, 1.0)] if design == "hinged" else [])

    def build(x):
        b = x[0] * base.a
        H = x[1] * b
        p = replace(base, b=b, H=H)
        if design == "hinged":  # x[2] in [0,1] sweeps the allowed rope range [L_MIN a, 0.95 y_end0]
            p = replace(p, l=L_MIN * base.a + x[2] * (0.95 * p.y_end0 - L_MIN * base.a))
        return p

    def obj(x):
        r = max_range(design, build(x))
        return -r.R if np.isfinite(r.R) else 0.0

    res = differential_evolution(obj, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
                                 tol=1e-7, polish=False)
    p = build(res.x)
    return p, max_range(design, p)


# ----------------------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------------------
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"fixed": BLUE, "hinged": ORANGE}
NAME = {"fixed": "Fixed counterweight", "hinged": "Hinged counterweight"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.labelsize": 10})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def legend(fig, y=0.995):
    handles = [plt.Line2D([], [], color=COL[d], lw=2, marker="o", ms=6, mec="white", mew=1,
                          label=NAME[d]) for d in DESIGNS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, y),
               labelcolor=INK2, fontsize=10)


def fig_single(base, trajs, results, path):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.6))
    fig.subplots_adjust(top=0.9, hspace=0.32, wspace=0.24)
    legend(fig)
    ax = axs[0, 0]
    for d in DESIGNS:
        tr, r = trajs[d], results[d]
        iom = 1 if d == "fixed" else 2
        Y = tr.sol.sol(np.linspace(0, tr.t_end, 800))
        ax.plot(np.degrees(Y[0]), landing_x(Y[0], Y[iom], base), color=COL[d], lw=2)
        ax.plot(r.phi_rel_deg, r.R, "o", color=COL[d], ms=7, mec="white", mew=1.5)
    ax.set(xlabel="release angle of the long arm  φ  [deg]", ylabel="range from pivot  [m]",
           title="Range vs release angle (dot = optimum)")
    style(ax)

    ax = axs[0, 1]
    bs = base
    ax.plot([-bs.a * np.cos(bs.phi0), bs.b * np.cos(bs.phi0)], [bs.y_end0, 0], color=AXIS, lw=3,
            solid_capstyle="round")
    ax.plot(0, bs.H, "o", color=INK2, ms=6)
    ax.axhline(0, color=AXIS, lw=1.5)
    for d in DESIGNS:
        tr, r = trajs[d], results[d]
        iom = 1 if d == "fixed" else 2
        tt = np.linspace(0, r.t_rel, 100)
        Y = tr.sol.sol(tt)
        ax.plot(bs.b * np.cos(Y[0]), bs.H + bs.b * np.sin(Y[0]), color=COL[d], lw=1.2, alpha=0.6)
        y = tr.sol.sol(r.t_rel)
        ph, om = y[0], y[iom]
        u, w = -bs.b * om * np.sin(ph), bs.b * om * np.cos(ph)
        yr = bs.H + bs.b * np.sin(ph)
        tf = (w + np.sqrt(w * w + 2 * G * yr)) / G
        t = np.linspace(0, tf, 200)
        ax.plot(bs.b * np.cos(ph) + u * t, yr + w * t - 0.5 * G * t**2, color=COL[d], lw=2)
        ax.plot(r.R, 0, "o", color=COL[d], ms=7, mec="white", mew=1.5)
        ax.annotate(f"{r.R:.1f} m", (r.R, 0), textcoords="offset points",
                    xytext=(8, 8), ha="left", color=INK, fontsize=9)
    ax.set(xlabel="x [m]  (axes not to scale)", ylabel="height [m]", title="Projectile paths")
    ax.set_ylim(bottom=-0.5)
    ax.set_xlim(right=1.18 * max(results[d].R for d in DESIGNS))
    style(ax)

    ax = axs[1, 0]
    for d in DESIGNS:
        tr, r = trajs[d], results[d]
        tt = np.linspace(0, tr.t_end, 400)
        ax.plot(tt, np.degrees(tr.sol.sol(tt)[0]), color=COL[d], lw=2)
        ax.plot(r.t_rel, r.phi_rel_deg, "o", color=COL[d], ms=7, mec="white", mew=1.5)
    ax.set(xlabel="time after impact [s]", ylabel="long-arm angle  φ  [deg]",
           title="Arm motion (dot = optimal release)")
    style(ax)

    ax = axs[1, 1]
    for d in DESIGNS:
        tr, r = trajs[d], results[d]
        tt = np.linspace(0, tr.t_end, 400)
        Y = tr.sol.sol(tt)
        if d == "fixed":
            vw = base.a * np.abs(Y[1])
            vw_r = base.a * abs(tr.sol.sol(r.t_rel)[1])
        else:
            vw = np.sqrt((base.a * Y[2]) ** 2 + (base.l * Y[3]) ** 2
                         + 2 * base.a * base.l * np.sin(Y[0] - Y[1]) * Y[2] * Y[3])
            y = tr.sol.sol(r.t_rel)
            vw_r = np.sqrt((base.a * y[2]) ** 2 + (base.l * y[3]) ** 2
                           + 2 * base.a * base.l * np.sin(y[0] - y[1]) * y[2] * y[3])
        ax.plot(tt, vw, color=COL[d], lw=2)
        ax.plot(r.t_rel, vw_r, "o", color=COL[d], ms=7, mec="white", mew=1.5)
    ax.set(xlabel="time after impact [s]", ylabel="counterweight speed [m/s]",
           title="Counterweight speed (dot = optimal release)")
    style(ax)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_scans(base, defs, data, path):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
    fig.subplots_adjust(top=0.9, hspace=0.38, wspace=0.28)
    legend(fig)
    for ax, (label, _, xs, logx), res in zip(axs.ravel(), defs, data):
        for d in DESIGNS:
            R = np.array([r.R for r in res[d]])
            ax.plot(xs, R, color=COL[d], lw=2)
            idx = [i for i, r in enumerate(res[d]) if r.restricted]
            if idx:  # open markers: window cut short by slack rope / ground contact
                ax.plot(np.array(xs)[idx], R[idx], "o", mfc="white", mec=COL[d], ms=6, mew=1.5)
        if logx:
            ax.set_xscale("log")
        ax.set(xlabel=label, ylabel="max range [m]")
        style(ax)
    fig.text(0.5, 0.01, "Open markers: rope went slack or the weight hit the ground, so the value is "
             "a lower bound for the hinged design.", ha="center", color=INK2, fontsize=9)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_ratio(base, maps, rows_drop, rows_rest, path):
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
    cmap.set_bad("#f9f9f9")
    fig, axs = plt.subplots(2, 2, figsize=(12, 9.6))
    fig.subplots_adjust(top=0.94, wspace=0.34, hspace=0.36, bottom=0.095)
    for ax, (xs, ys, Z, xl, yl, logx, title) in zip(axs[0], maps):
        L = np.log2(np.ma.masked_invalid(Z))
        lim = 2.0
        pc = ax.pcolormesh(xs, ys, L, cmap=cmap, vmin=-lim, vmax=lim, shading="nearest")
        if np.isfinite(Z).sum() > 4 and np.nanmin(L) < 0 < np.nanmax(L):
            ax.contour(xs, ys, np.nan_to_num(L, nan=5), levels=[0], colors=INK, linewidths=1,
                       linestyles="--")
        if logx:
            ax.set_xscale("log")
        ax.set(xlabel=xl, ylabel=yl, title=title)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2); ax.title.set_color(INK)
        cb = fig.colorbar(pc, ax=ax, ticks=[-2, -1, 0, 1, 2], pad=0.02)
        cb.ax.set_yticklabels(["¼×", "½×", "1×", "2×", "4×"])
        cb.set_label("R_hinged / R_fixed   (blue: fixed better, red: hinged better)", color=INK2,
                     fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK2, labelsize=9)
    for ax, rows, what in ((axs[1, 0], rows_drop, "dropped counterweight, h in [0, 4] m"),
                           (axs[1, 1], rows_rest, "released from rest, h = 0")):
        lo, hi = 1e-1, 1e3
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.5)
        for rf, rh, p in rows:
            if np.isfinite(rf.R) and np.isfinite(rh.R) and rf.R > 1e-3 and rh.R > 1e-3:
                ax.plot(rf.R, rh.R, "o", ms=4.5, color=ORANGE, alpha=0.6,
                        mfc="white" if rh.restricted else ORANGE, mew=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="fixed: max range [m]",
               ylabel="hinged: max range [m]",
               title=f"{len(rows)} random designs, {what}")
        style(ax)
    fig.text(0.5, 0.012, "Above the diagonal the hinged design wins. Open markers: rope went slack or "
             "the weight hit the ground, so the hinged value is a lower bound.", ha="center",
             color=INK2, fontsize=9)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_optimal(Ms, opt, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    legend(fig, y=0.99)
    fig.subplots_adjust(top=0.82, wspace=0.25)
    for ax, (start, title) in zip(axs, (("drop", "Dropped counterweight (h = 1.5 m)"),
                                        ("rest", "Released from rest (h = 0)"))):
        for d in DESIGNS:
            ax.plot(Ms, [opt[start][d][i][1].R for i in range(len(Ms))], "o-", color=COL[d],
                    lw=2, ms=6, mec="white", mew=1)
        ax.set_xscale("log")
        ax.set(xlabel="counterweight mass  M / m", ylabel="max range, geometry optimised [m]",
               title=title)
        style(ax)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def summarise(rows, label):
    ok = [(rf, rh) for rf, rh, _ in rows if np.isfinite(rf.R) and np.isfinite(rh.R) and rf.R > 1e-3]
    ratios = np.array([rh.R / rf.R for rf, rh in ok])
    cut = np.array([rh.restricted for _, rh in ok])
    lose = ratios < 1
    print(f"  {label}: {len(ok)} designs | hinged wins {100 * np.mean(~lose):.1f} % | median ratio "
          f"{np.median(ratios):.2f} (10-90 %: {np.percentile(ratios, 10):.2f}-"
          f"{np.percentile(ratios, 90):.2f}) | fixed wins {lose.sum()}, of which "
          f"{np.sum(lose & cut)} inconclusive (hinged window cut short by slack/ground) | "
          f"best fixed {max(rf.R for rf, _ in ok):.1f} m, best hinged {max(rh.R for _, rh in ok):.1f} m")


def fmt_row(label, r: Result):
    return (f"  {label:<8s} R = {r.R:7.2f} m | release phi = {r.phi_rel_deg:6.1f} deg | "
            f"launch angle = {r.launch_deg:5.1f} deg | v = {r.v_rel:5.2f} m/s | "
            f"efficiency = {100 * r.eta:5.1f} % | weight KE left = {100 * r.ke_w_frac:5.1f} % "
            f"| window ended by: {r.limit}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarser grids / fewer samples")
    ap.add_argument("--outdir", default="trebuchet_results")
    ap.add_argument("--no-opt", action="store_true", help="skip the geometry optimisation")
    ap.add_argument("--n-random", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    base = Params()
    t0 = time.time()
    n_scan, n_map = (14, 10) if args.quick else (36, 18)
    n_rand = args.n_random or (150 if args.quick else 600)

    print("Baseline parameters:", base)
    print("\nSelf-tests")
    if not run_selftests(base):
        print("  -> a self-test failed; results below should not be trusted.")

    print("\nBaseline comparison")
    trajs = {d: simulate(d, base) for d in DESIGNS}
    results = {d: best_release(trajs[d]) for d in DESIGNS}
    for d in DESIGNS:
        print(fmt_row(d, results[d]))
    print(f"  range ratio hinged/fixed = {results['hinged'].R / results['fixed'].R:.2f}")
    r0 = {d: max_range(d, replace(base, h=0.0)) for d in DESIGNS}
    print("  same machines released from rest (h = 0, no impact):")
    for d in DESIGNS:
        print(fmt_row(d, r0[d]))
    print(f"  range ratio hinged/fixed (rest start) = {r0['hinged'].R / r0['fixed'].R:.2f}")
    fig_single(base, trajs, results, os.path.join(args.outdir, "1_baseline_case.png"))

    print("\nParameter scans (one parameter varied, others at baseline)")
    defs = scan_definitions(base, n_scan)
    data = []
    for label, builder, xs, _ in defs:
        res = scan(base, builder, xs)
        data.append(res)
        Rf = np.array([r.R for r in res["fixed"]])
        Rh = np.array([r.R for r in res["hinged"]])
        good = np.isfinite(Rf) & np.isfinite(Rh)
        print(f"  {label:<28s} hinged wins {np.sum(Rh[good] > Rf[good]):3d}/{good.sum():3d} points; "
              f"max fixed {np.nanmax(Rf):7.2f} m, max hinged {np.nanmax(Rh):7.2f} m")
    fig_scans(base, defs, data, os.path.join(args.outdir, "2_parameter_scans.png"))

    print("\nRatio maps and random-design study")
    Ms = np.geomspace(3, 300, n_map)
    ls = np.linspace(L_MIN * base.a, base.y_end0 - 0.05, n_map)
    hs = np.linspace(0, 4, n_map)
    Z1 = ratio_map(base, Ms, ls, lambda M, l: replace(base, M=M * base.m, l=l))
    Z2 = ratio_map(base, hs, ls, lambda h, l: replace(base, h=h, l=l))
    maps = [(Ms, ls, Z1, "counterweight mass  M / m", "rope length  l [m]", True,
             "Hinged / fixed range"),
            (hs, ls, Z2, "drop height  h [m]", "rope length  l [m]", False,
             "Hinged / fixed range")]
    rows_drop = random_study(base, n_rand, args.seed, h_max=4.0)
    rows_rest = random_study(base, n_rand, args.seed + 1, h_max=0.0)
    fig_ratio(base, maps, rows_drop, rows_rest, os.path.join(args.outdir, "3_ratio_maps.png"))
    summarise(rows_drop, "dropped counterweight")
    summarise(rows_rest, "released from rest   ")

    if not args.no_opt:
        print("\nGeometry-optimised maximal range (differential evolution over b/a, H/b, [l])")
        Mlist = np.array([5.0, 20.0, 50.0, 200.0]) if not args.quick else np.array([10.0, 50.0])
        opt = {"drop": {d: [] for d in DESIGNS}, "rest": {d: [] for d in DESIGNS}}
        for start, hh in (("drop", base.h), ("rest", 0.0)):
            print(f"  -- {start} start (h = {hh} m), rope length bounded to [{L_MIN} a, 0.95 y_end] --")
            for M in Mlist:
                for d in DESIGNS:
                    p, r = optimise_geometry(d, replace(base, M=M * base.m, h=hh),
                                             maxiter=8 if args.quick else 30,
                                             popsize=6 if args.quick else 12)
                    opt[start][d].append((p, r))
                    extra = f", l = {p.l:.2f}" if d == "hinged" else ""
                    print(f"  M/m = {M:5.0f}  {d:<7s} R = {r.R:7.2f} m  (b/a = {p.b / p.a:.2f}, "
                          f"H/b = {p.H / p.b:.2f}{extra}; efficiency {100 * r.eta:.1f} %; "
                          f"window ended by {r.limit})")
        fig_optimal(Mlist, opt, os.path.join(args.outdir, "4_optimised_range.png"))
    print(f"\nFigures written to {args.outdir}/   (total {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
