"""
Project 3 - Two-compartment pharmacokinetic model
dA1/dt = -(k10+k12) A1 + k21 A2
dA2/dt =  k12 A1 - k21 A2
Euler, Heun, RK4 vs. SciPy RK45 (MATLAB ode45 equivalent) and exact matrix exponential.
Software: Python 3, NumPy, SciPy (solve_ivp RK45, rtol=1e-12, atol=1e-14), Matplotlib.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm

K10, K12, K21 = 0.25, 0.15, 0.10
A0 = np.array([100.0, 0.0])
T0, TEND = 0.0, 40.0

def matrix(k10=K10, k12=K12, k21=K21):
    return np.array([[-(k10 + k12), k21], [k12, -k21]])

def make_F(k10=K10, k12=K12, k21=K21):
    M = matrix(k10, k12, k21)
    return lambda t, A: M @ A

def euler(F, h, A0, t0, tend):
    n = int(round((tend - t0) / h)) + 1
    t = t0 + h * np.arange(n)
    A = np.zeros((n, len(A0))); A[0] = A0
    for i in range(n - 1):
        A[i + 1] = A[i] + h * F(t[i], A[i])
    return t, A

def heun(F, h, A0, t0, tend):
    n = int(round((tend - t0) / h)) + 1
    t = t0 + h * np.arange(n)
    A = np.zeros((n, len(A0))); A[0] = A0
    for i in range(n - 1):
        k1 = F(t[i], A[i])
        k2 = F(t[i] + h, A[i] + h * k1)
        A[i + 1] = A[i] + h / 2 * (k1 + k2)
    return t, A

def rk4(F, h, A0, t0, tend):
    n = int(round((tend - t0) / h)) + 1
    t = t0 + h * np.arange(n)
    A = np.zeros((n, len(A0))); A[0] = A0
    for i in range(n - 1):
        k1 = F(t[i], A[i])
        k2 = F(t[i] + h / 2, A[i] + h / 2 * k1)
        k3 = F(t[i] + h / 2, A[i] + h / 2 * k2)
        k4 = F(t[i] + h, A[i] + h * k3)
        A[i + 1] = A[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, A

def reference(F, teval, A0=A0):
    sol = solve_ivp(F, (teval[0], teval[-1]), A0, method="RK45",
                    t_eval=teval, rtol=1e-12, atol=1e-14)
    return sol.y.T

def exact(M, teval, A0=A0):
    return np.array([expm(M * t) @ A0 for t in teval])

F = make_F()
M = matrix()
out = {}

# eigenvalues
lam = np.linalg.eigvals(M); lam = np.sort(lam.real)
out["eig"] = lam.tolist()
out["half_life_terminal"] = float(np.log(2) / -lam[1])
out["half_life_fast"] = float(np.log(2) / -lam[0])
out["euler_stab_h"] = float(2 / -lam[0])

# ---- plotting style
plt.rcParams.update({"font.size": 13, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "lines.linewidth": 2.2})
BLUE, RED, GRN, ORG = "#3333B2", "#D62728", "#2CA02C", "#FF7F0E"

# ---- Fig 1: solution on [0,40] (RK4 h=0.1 vs reference)
tf = np.linspace(0, 40, 801)
Aref = reference(F, tf)
t4, A4 = rk4(F, 0.1, A0, 0, 40)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(tf, Aref[:, 0], color=BLUE, label=r"$A_1(t)$ central")
ax.plot(tf, Aref[:, 1], color=RED, label=r"$A_2(t)$ peripheral")
ax.plot(t4[::40], A4[::40, 0], "o", color=BLUE, ms=6, mfc="none", label="RK4 ($h=0.1$)")
ax.plot(t4[::40], A4[::40, 1], "o", color=RED, ms=6, mfc="none")
ax.set_xlabel("time $t$"); ax.set_ylabel("amount of drug")
ax.legend(); fig.tight_layout(); fig.savefig("figs/fig_solution.png", dpi=200); plt.close(fig)

# peak of A2
i = np.argmax(Aref[:, 1]); out["A2_peak"] = float(Aref[i, 1]); out["A2_peak_t"] = float(tf[i])
out["A1_end"] = float(Aref[-1, 0]); out["A2_end"] = float(Aref[-1, 1]); out["tot_end"] = float(Aref[-1].sum())
# crossing A1 = A2
d = Aref[:, 0] - Aref[:, 1]
j = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
out["cross_t"] = float(tf[j[0]]) if len(j) else None
# values at selected times
sel = [0, 5, 10, 20, 30, 40]
out["table_vals"] = {str(s): (reference(F, np.array([0., s]))[-1]).tolist() for s in sel[1:]}

# ---- Fig 2: total amount and eliminated amount
tot = Aref.sum(axis=1)
elim = K10 * np.concatenate([[0], np.cumsum((Aref[1:, 0] + Aref[:-1, 0]) / 2 * np.diff(tf))])
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(tf, tot, color="k", label=r"$A_1+A_2$ (total in body)")
ax.plot(tf, elim, color=GRN, label="cumulative eliminated amount")
ax.plot(tf, tot + elim, "--", color="gray", label="total + eliminated = 100")
ax.set_xlabel("time $t$"); ax.set_ylabel("amount of drug"); ax.legend()
fig.tight_layout(); fig.savefig("figs/fig_total.png", dpi=200); plt.close(fig)
out["tot_vals"] = {str(s): float(np.interp(s, tf, tot)) for s in [5, 10, 20, 30, 40]}
out["mass_balance_max_dev"] = float(np.max(np.abs(tot + elim - 100)))

# ---- Fig 3: methods at coarse h
h = 2.0
te, Ae = euler(F, h, A0, 0, 40); th, Ah = heun(F, h, A0, 0, 40); tr, Ar = rk4(F, h, A0, 0, 40)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for k, (ax, nm) in enumerate(zip(axs, [r"$A_1(t)$", r"$A_2(t)$"])):
    ax.plot(tf, Aref[:, k], "k-", lw=2.5, label="RK45 reference")
    ax.plot(te, Ae[:, k], "o--", ms=5, color=RED, label="Euler")
    ax.plot(th, Ah[:, k], "s-.", ms=5, color=GRN, label="Heun")
    ax.plot(tr, Ar[:, k], "^:", ms=6, color=BLUE, label="RK4")
    ax.set_title(nm + f"  ($h={h}$)"); ax.set_xlabel("time $t$")
axs[0].set_ylabel("amount of drug"); axs[0].legend()
fig.tight_layout(); fig.savefig("figs/fig_methods.png", dpi=200); plt.close(fig)

# ---- Fig 4: error vs time (log) h = 0.5
h = 0.5
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
te, Ae = euler(F, h, A0, 0, 40); th, Ah = heun(F, h, A0, 0, 40); tr, Ar = rk4(F, h, A0, 0, 40)
Ar_ref = reference(F, te)
for k, ax in enumerate(axs):
    ax.semilogy(te[1:], np.abs(Ae[1:, k] - Ar_ref[1:, k]), color=RED, label="Euler")
    ax.semilogy(th[1:], np.abs(Ah[1:, k] - Ar_ref[1:, k]), color=GRN, label="Heun")
    ax.semilogy(tr[1:], np.abs(Ar[1:, k] - Ar_ref[1:, k]) + 1e-18, color=BLUE, label="RK4")
    ax.set_title(rf"$|A_{k+1}^{{num}}-A_{k+1}^{{ref}}|$  ($h={h}$)"); ax.set_xlabel("time $t$")
axs[0].set_ylabel("absolute error"); axs[0].legend()
fig.tight_layout(); fig.savefig("figs/fig_error_time.png", dpi=200); plt.close(fig)

# ---- convergence study on [0,40]
steps = np.array([2.0, 1.0, 0.5, 0.25, 0.125, 0.0625])
E = {"Euler": [], "Heun": [], "RK4": []}
Eex = {"Euler": [], "Heun": [], "RK4": []}
for h in steps:
    for nm, fn in [("Euler", euler), ("Heun", heun), ("RK4", rk4)]:
        t, A = fn(F, h, A0, 0, 40)
        ref = reference(F, t); ex = exact(M, t)
        E[nm].append(float(np.max(np.abs(A - ref))))
        Eex[nm].append(float(np.max(np.abs(A - ex))))
out["steps"] = steps.tolist(); out["maxerr"] = E; out["maxerr_exact"] = Eex
out["order"] = {nm: float(np.mean(np.log2(np.array(v[:-1]) / np.array(v[1:])))) for nm, v in E.items()}
out["order_last"] = {nm: float(np.log2(v[-2] / v[-1])) for nm, v in E.items()}
out["ref_vs_exact"] = float(np.max(np.abs(reference(F, tf) - exact(M, tf))))

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(steps, E["Euler"], "o-", color=RED, label=f"Euler (order ≈ {out['order']['Euler']:.2f})")
ax.loglog(steps, E["Heun"], "s-", color=GRN, label=f"Heun (order ≈ {out['order']['Heun']:.2f})")
ax.loglog(steps, E["RK4"], "^-", color=BLUE, label=f"RK4 (order ≈ {out['order']['RK4']:.2f})")
ax.loglog(steps, 2.2 * steps, "k:", alpha=.5, label=r"$O(h)$")
ax.loglog(steps, 0.45 * steps**2, "k--", alpha=.5, label=r"$O(h^2)$")
ax.loglog(steps, 0.05 * steps**4, "k-.", alpha=.5, label=r"$O(h^4)$")
ax.set_xlabel("step size $h$"); ax.set_ylabel(r"max error $\|E\|_\infty$ on $[0,40]$"); ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig("figs/fig_convergence.png", dpi=200); plt.close(fig)

# ---- cost vs accuracy: error vs number of F evaluations
fig, ax = plt.subplots(figsize=(8, 4.8))
nev = {"Euler": 1, "Heun": 2, "RK4": 4}
for nm, c, m in [("Euler", RED, "o"), ("Heun", GRN, "s"), ("RK4", BLUE, "^")]:
    ax.loglog(40 / steps * nev[nm], E[nm], m + "-", color=c, label=nm)
ax.set_xlabel("number of evaluations of $F$"); ax.set_ylabel("max error on $[0,40]$"); ax.legend()
fig.tight_layout(); fig.savefig("figs/fig_cost.png", dpi=200); plt.close(fig)

# ---- parametric study (RK4, h=0.05 -> checked against exact)
def study(label, param, values, fixed):
    res = []
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(values)))
    for v, c in zip(values, cols):
        k12, k21 = (v, fixed) if param == "k12" else (fixed, v)
        Fk = make_F(K10, k12, k21); Mk = matrix(K10, k12, k21)
        t, A = rk4(Fk, 0.05, A0, 0, 40)
        ex = exact(Mk, t)
        err = float(np.max(np.abs(A - ex)))
        lam = np.sort(np.linalg.eigvals(Mk).real)
        i = np.argmax(A[:, 1])
        res.append(dict(value=v, A2max=float(A[i, 1]), t_peak=float(t[i]),
                        A1_40=float(A[-1, 0]), A2_40=float(A[-1, 1]), tot_40=float(A[-1].sum()),
                        t_half_term=float(np.log(2) / -lam[1]), lam_slow=float(lam[1]), lam_fast=float(lam[0]),
                        ratio_inf=float(k12 / k21), rk4_err=err))
        lab = (r"$k_{12}$" if param=="k12" else r"$k_{21}$") + f" = {v}"
        axs[0].plot(t, A[:, 0], color=c, label=lab)
        axs[1].plot(t, A[:, 1], color=c)
        axs[2].plot(t, A.sum(axis=1), color=c)
    axs[0].set_title(r"central $A_1(t)$"); axs[1].set_title(r"peripheral $A_2(t)$"); axs[2].set_title(r"total $A_1+A_2$")
    for ax in axs: ax.set_xlabel("time $t$")
    axs[0].set_ylabel("amount of drug"); axs[0].legend(fontsize=10)
    fig.tight_layout(); fig.savefig(f"figs/fig_param_{param}.png", dpi=200); plt.close(fig)
    return res

out["param_k12"] = study("k12", "k12", [0.05, 0.15, 0.30, 0.60], K21)
out["param_k21"] = study("k21", "k21", [0.05, 0.10, 0.20, 0.40], K12)


# detailed value table at h=1 for the slides
tab = {}
for h in [2.0, 1.0, 0.5]:
    te, Ae = euler(F, h, A0, 0, 40); th, Ah = heun(F, h, A0, 0, 40); tr, Ar = rk4(F, h, A0, 0, 40)
    ref = reference(F, te)
    idx = [int(round(s / h)) for s in [10, 20, 40]]
    tab[str(h)] = {str(s): dict(ref=ref[k].tolist(), euler=Ae[k].tolist(), heun=Ah[k].tolist(), rk4=Ar[k].tolist())
                   for s, k in zip([10, 20, 40], idx)}
out["tab"] = tab

json.dump(out, open("results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("tab",)}, indent=1))
