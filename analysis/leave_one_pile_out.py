"""Leave-one-pile-out (LOPO) validation of all methods in Table 8 of the paper.

In each round one pile is held out. Scaling, tuning (five folds formed by pile) and training use the other piles only.

    python analysis/leave_one_pile_out.py Raw_data.xlsx                 # all 51 piles (about one hour)
    python analysis/leave_one_pile_out.py Raw_data.xlsx --piles 1 2 3   # quick check

The data file is not in this repository; it is available from the corresponding author on reasonable request.
Columns: D, L, R_c, N_c_avg, N_s_avg, N_tip, I_tc, sigma_v_tip (t/m2), Q (t), s (mm).
Extra packages: xgboost, openpyxl.
"""
import argparse
import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

FEATURES = ["D", "L", "R_c", "N_c_avg", "N_s_avg", "N_tip", "I_tc", "sigma_v_tip", "Q"]
LB, UB = np.array([-1.0, -2.0]), np.array([6.0, 1.5])          # bounds of log10(gamma) and log10(sigma)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def metrics(d, p):
    e, nz = d - p, d > 0
    return {"R2": 1 - (e**2).sum() / ((d - d.mean()) ** 2).sum(), "RMSE": rmse(d, p), "MAE": np.abs(e).mean(),
            "MAPE": 100 * np.mean(np.abs(e[nz] / d[nz]))}


def pile_folds(g, k=5, seed=42):
    return [b for _, b in GroupKFold(k, shuffle=True, random_state=seed).split(g, g, g)]


# ------------------------------------------------------------------ LSSVM with grouped hold-out errors
class LSSVMcv:
    """RBF LSSVM; the hold-out errors of all folds come exactly from one matrix inverse."""

    def __init__(self, X, y, folds):
        self.lo = X.min(0)
        r = X.max(0) - self.lo
        self.r = np.where(r > 0, r, 1.0)
        self.Z = (X - self.lo) / self.r
        self.D2, self.y0, self.yr = self.sq(self.Z, self.Z), y.min(), np.ptp(y)
        self.t, self.folds = (y - self.y0) / self.yr, folds

    @staticmethod
    def sq(A, B):
        return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T, 0)

    def solve(self, gamma, sigma):
        H = np.exp(self.D2 * (-0.5 / sigma**2))
        H[np.diag_indices(len(H))] += 1 / gamma
        c, info = dpotrf(H, lower=1, overwrite_a=1)
        if info:
            return None
        V, _ = dpotri(c, lower=1, overwrite_c=1)
        V = np.tril(V) + np.tril(V, -1).T
        o = V.sum(1)
        S = o.sum()
        b = o @ self.t / S
        return V, o, S, V @ self.t - o * b, b

    def fitness(self, z):
        """mean validation RMSE of the folds"""
        q = self.solve(10 ** z[0], 10 ** z[1])
        if q is None:
            return 1e3
        V, o, S, a, _ = q
        e = [np.linalg.solve(V[np.ix_(i, i)] - np.outer(o[i], o[i]) / S, a[i]) for i in self.folds]
        return float(np.mean([np.sqrt(np.mean(v**2)) for v in e]) * self.yr)

    def predict(self, z, X):
        *_, a, b = self.solve(10 ** z[0], 10 ** z[1])
        K = np.exp(self.sq((X - self.lo) / self.r, self.Z) * (-0.5 / 10 ** (2 * z[1])))
        return (K @ a + b) * self.yr + self.y0


def PSO(obj, pop=25, iters=30, seed=42, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0):
    rng = np.random.default_rng(seed)
    X = LB + rng.random((pop, 2)) * (UB - LB)
    vm = 0.2 * (UB - LB)
    V = rng.uniform(-vm, vm, (pop, 2))
    fit = np.array([obj(x) for x in X])
    pb, pf = X.copy(), fit.copy()
    g = np.argmin(pf)
    gb, gf = pb[g].copy(), pf[g]
    for t in range(iters):
        w = w_max - (w_max - w_min) * t / iters
        r1, r2 = rng.random((pop, 2)), rng.random((pop, 2))
        V = np.clip(w * V + c1 * r1 * (pb - X) + c2 * r2 * (gb - X), -vm, vm)
        X = np.clip(X + V, LB, UB)
        fit = np.array([obj(x) for x in X])
        im = fit < pf
        pb[im], pf[im] = X[im], fit[im]
        g = np.argmin(pf)
        if pf[g] < gf:
            gb, gf = pb[g].copy(), pf[g]
    return gb


def GWO(obj, pop=25, iters=30, seed=42):
    rng = np.random.default_rng(seed)
    X = LB + rng.random((pop, 2)) * (UB - LB)
    fit = np.array([obj(x) for x in X])
    o = np.argsort(fit)
    L, lf = [X[o[k]].copy() for k in range(3)], [fit[o[k]] for k in range(3)]
    for t in range(iters):
        a = 2 - 2 * t / iters
        for i in range(pop):
            new = np.zeros(2)
            for m in L:
                A, C = 2 * a * rng.random(2) - a, 2 * rng.random(2)
                new += m - A * np.abs(C * m - X[i])
            X[i] = np.clip(new / 3, LB, UB)
            fit[i] = obj(X[i])
        aX, af = np.vstack([X] + L), np.concatenate([fit, lf])
        o = np.argsort(af)
        L, lf = [aX[o[k]].copy() for k in range(3)], [af[o[k]] for k in range(3)]
    return L[0]


# ------------------------------------------------------------------ hyperbolic load-transfer method (Eqs. 27-28)
class LoadTransfer:
    def __init__(self, X, G):
        self.u, first = np.unique(G, return_index=True)
        self.P = X[first, :8].copy()
        self.P[:, 7] *= 9.81                                    # t/m2 -> kPa
        self.rows, self.Q = [np.where(G == p)[0] for p in self.u], X[:, 8] * 9.81      # t -> kN

    def predict(self, a_s, M_s, Ep=30e6, kb=0.011, n=25):
        D, L, Rc, Nc, Ns, Nt, Itc, sv = self.P.T[:, :, None]
        tu = a_s * 2.06 * (Rc * Nc + (1 - Rc) * Ns)
        qb = Itc * np.minimum(9 * 6.54 * Nt, 12000) + (1 - Itc) * np.minimum(5.8 * sv, 12000)
        A, U, dz, m = np.pi * D**2 / 4, np.pi * D, L / n, M_s * D
        w = 1e-7 * (0.30 * D / 1e-7) ** np.linspace(0, 1, 220)
        Q = qb * A * w / (kb * D + w)
        for _ in range(n):
            wm = w + Q * dz / 2 / (Ep * A)
            for _ in range(3):
                t = tu * wm / (m + wm)
                wm = w + (Q + t * U * dz / 4) * (dz / 2) / (Ep * A)
            Q2 = Q + tu * wm / (m + wm) * U * dz
            w, Q = w + (Q + Q2) / 2 * dz / (Ep * A), Q2
        s = np.empty(len(self.Q))
        for k, i in enumerate(self.rows):
            q, H = self.Q[i], np.r_[0, Q[k]]
            s[i] = np.where(q > H[-1], w[k, -1] * 1000 * q / H[-1], np.interp(q, H, np.r_[0, w[k] * 1000]))
        return np.clip(s, 0, 400)

    def calibrate(self, y, train):
        f = lambda z: rmse(self.predict(*np.exp(z))[train], y[train])
        r = minimize(f, np.log([3.0, 0.01]), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=600))
        return np.exp(r.x)


# ------------------------------------------------------------------ tree ensembles (Table S3)
def candidates(kind, n=20, seed=42):
    r, out = np.random.default_rng(seed), []
    for _ in range(n):
        if kind == "RF":
            out.append(dict(max_features=float(r.choice([0.33, 0.5, 0.7, 0.85, 1.0])),
                            min_samples_leaf=int(r.choice([1, 2, 3, 5, 8, 12])), max_depth=[None, 5, 8, 12, 16][r.integers(5)]))
        else:
            out.append(dict(n_estimators=int(r.integers(100, 801)), learning_rate=float(10 ** r.uniform(-2, -0.5)),
                            max_depth=int(r.integers(2, 8)), min_child_weight=float(r.choice([1, 2, 4, 8])),
                            subsample=float(r.uniform(0.6, 1)), colsample_bytree=float(r.uniform(0.5, 1)),
                            reg_lambda=float(10 ** r.uniform(-1, 1.5))))
    return out


def tree(kind, p, trees=100):
    if kind == "RF":
        return RandomForestRegressor(n_estimators=trees, random_state=0, n_jobs=1, **p)
    return xgb.XGBRegressor(random_state=0, n_jobs=1, tree_method="hist", **p)


def fit_tree(kind, X, y, folds):
    al = np.arange(len(y))
    cv = [np.mean([rmse(y[f], tree(kind, p).fit(X[np.setdiff1d(al, f)], y[np.setdiff1d(al, f)]).predict(X[f]))
                   for f in folds]) for p in candidates(kind)]
    return tree(kind, candidates(kind)[int(np.argmin(cv))], 500).fit(X, y)


# ------------------------------------------------------------------ validation
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--piles", type=int, nargs="*")
    ap.add_argument("--out", default="lopo_predictions.csv")
    arg = ap.parse_args()
    df = pd.read_excel(arg.data).dropna().reset_index(drop=True)
    X, y = df[FEATURES].values.astype(float), df["s"].values.astype(float)
    G = df.groupby(FEATURES[:-1], sort=False).ngroup().values + 1                      # pile number
    lt, res = LoadTransfer(X, G), {}
    for p in arg.piles or np.unique(G):
        a, b = np.where(G != p)[0], np.where(G == p)[0]
        folds, X0 = pile_folds(G[a]), X[b].copy()
        X0[:, 8] = 0
        r = {}
        m = LSSVMcv(X[a], y[a], folds)
        r["LSSVM"] = m.predict((0, 0), X[b])                                          # gamma = sigma = 1
        r["LSSVM-PSO"] = m.predict(PSO(m.fitness), X[b])
        r["LSSVM-GWO"] = m.predict(GWO(m.fitness), X[b])
        r["RF"] = fit_tree("RF", X[a], y[a], folds).predict(X[b])
        r["XGBoost"] = fit_tree("XGBoost", X[a], y[a], folds).predict(X[b])
        s = lt.predict(*lt.calibrate(y, G != p))
        r["Load transfer"] = s[b]
        c = LSSVMcv(X[a], (y - s)[a], folds)                                          # correction of the load-transfer settlement
        z = PSO(c.fitness)
        r["Guided LSSVM-PSO"] = s[b] + c.predict(z, X[b]) - c.predict(z, X0)
        res[p] = pd.DataFrame({"pile": p, "Q_t": X[b, 8], "s_mm": y[b], **r})
        print(p, {k: round(rmse(y[b], v), 2) for k, v in r.items()}, flush=True)
    R = pd.concat(res.values(), ignore_index=True)
    R.to_csv(arg.out, index=False)
    print(pd.DataFrame({k: metrics(R["s_mm"].values, R[k].values) for k in R.columns[3:]}).T.round(3).to_string())


if __name__ == "__main__":
    main()
