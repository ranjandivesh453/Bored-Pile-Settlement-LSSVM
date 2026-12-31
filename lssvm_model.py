"""LSSVM regressor (RBF kernel) and loaders for the trained bored-pile settlement models.

The trained models were saved from the Jupyter notebook as scikit-learn objects
(TransformedTargetRegressor -> Pipeline(MinMaxScaler, LSSVM)) in ``models/*.joblib``.
Because the LSSVM class was defined inside the notebook, it must be importable
under the same name before the ``.joblib`` files are unpickled. If unpickling
fails (for example with a different scikit-learn version), the same model is
rebuilt from ``models/<name>_weights.npz`` (alpha, b, scaled support vectors)
and ``models/model_params.json`` (scalers, gamma, sigma).

Two sets of models are provided:
* ``tested``: models of the 80/20 split, for load steps of piles that are already in the database;
* ``new``: models for a new pile, tuned with cross-validation folds formed by pile and trained on all
  51 piles: the guided LSSVM-PSO (load-transfer settlement plus an LSSVM correction), the calibrated
  load-transfer method alone, and LSSVM-PSO. Their 90% interval comes from leave-one-pile-out errors.

The models were trained with Q in t and stress in t/m2; ``to_model_units`` converts from MN and kPa.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

MODEL_DIR = Path(__file__).resolve().parent / "models"
TESTED_NAMES = ["LSSVM", "LSSVM-PSO", "LSSVM-GWO"]
NEW_NAMES = ["Guided LSSVM-PSO", "Load transfer", "LSSVM-PSO"]
G_ACC = 9.81                       # 1 t = 9.81 kN, 1 t/m2 = 9.81 kPa
UNIT = np.array([1, 1, 1, 1, 1, 1, 1, 1 / G_ACC, 1000 / G_ACC])   # kPa -> t/m2 and MN -> t


def to_model_units(X):
    """X with sigma'_v,tip in kPa and Q in MN (columns 8 and 9) -> units used in training."""
    return np.atleast_2d(np.asarray(X, float)) * UNIT


class LSSVM(BaseEstimator, RegressorMixin):
    """Least Squares Support Vector Machine regressor with RBF kernel."""

    def __init__(self, gamma=1.0, sigma=1.0):
        self.gamma = gamma
        self.sigma = sigma

    def _kernel(self, A, B):
        sq = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None, :] - 2 * A @ B.T
        return np.exp(-np.maximum(sq, 0) / (2 * self.sigma**2))

    def fit(self, X, y):
        from scipy.linalg import solve
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        n = len(y)
        A = np.zeros((n + 1, n + 1))
        A[0, 1:] = 1.0
        A[1:, 0] = 1.0
        A[1:, 1:] = self._kernel(X, X) + np.eye(n) / self.gamma
        sol = solve(A, np.concatenate([[0.0], y]), assume_a="sym")
        self.b_, self.alpha_, self.X_fit_ = sol[0], sol[1:], X
        return self

    def predict(self, X):
        return self._kernel(np.asarray(X, float), self.X_fit_) @ self.alpha_ + self.b_


class SettlementModel:
    """predict(X) with X in SI units (m, kPa, MN) -> settlement (mm)."""

    def __init__(self, name, xmin, xscale, ymin, yscale, sigma, gamma, alpha, b, X_fit, q90, source):
        self.name, self.source = name, source
        self.xmin, self.xscale = np.asarray(xmin, float), np.asarray(xscale, float)
        self.ymin, self.yscale = float(ymin), float(yscale)
        self.sigma, self.gamma, self.q90 = float(sigma), float(gamma), float(q90)
        self.core = LSSVM(gamma=gamma, sigma=sigma)
        self.core.alpha_, self.core.b_, self.core.X_fit_ = np.asarray(alpha, float), float(b), np.asarray(X_fit, float)

    def predict(self, X):
        ys = self.core.predict(to_model_units(X) * self.xscale + self.xmin)
        return (ys - self.ymin) / self.yscale

    def training_inputs(self):
        """Training inputs in SI units (inverse of the MinMax scaling)."""
        return (self.core.X_fit_ - self.xmin) / self.xscale / UNIT


class LoadTransfer:
    """Hyperbolic load-transfer (t-z, q-z) method with two calibrated parameters (a_s, M_s)."""

    def __init__(self, p):
        self.p, self.q90, self.name, self.source = p, float(p["q90"]), "Load transfer", "calibrated on 51 piles"

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        out = np.empty(len(X))
        for u in np.unique(X[:, :8], axis=0):                 # one curve per pile
            k = (X[:, :8] == u).all(1)
            Q, w = self.curve(*u)
            q = X[k, 8] * 1000                                 # MN -> kN
            s = np.interp(q, Q, w)
            out[k] = np.where(q > Q[-1], w[-1] * q / Q[-1], s)
        return out

    def curve(self, D, L, Rc, Nc, Ns, Nt, Itc, sv):
        """Head load (kN) and head settlement (mm); shaft friction and base resistance from SPT N (kPa)."""
        p, n = self.p, self.p["n_elements"]
        tu = p["a_s"] * 2.06 * (Rc * Nc + (1 - Rc) * Ns)
        qb = Itc * min(9 * 6.54 * Nt, 12000) + (1 - Itc) * min(5.8 * sv, 12000)
        A, U, dz, m = np.pi * D**2 / 4, np.pi * D, L / n, p["M_s"] * D
        EA = p["E_p_GPa"] * 1e6 * A
        w = np.geomspace(1e-7, 0.30 * D, 220)                  # base displacement (m)
        Q = qb * A * w / (p["k_b"] * D + w)
        for _ in range(n):
            wm = w + Q * dz / 2 / EA
            for _ in range(3):
                t = tu * wm / (m + wm)
                wm = w + (Q + t * U * dz / 4) * (dz / 2) / EA
            t = tu * wm / (m + wm)
            Q2 = Q + t * U * dz
            w = w + (Q + Q2) / 2 * dz / EA
            Q = Q2
        return np.r_[0, Q], np.r_[0, w * 1000]


class GuidedModel:
    """Load-transfer settlement plus an LSSVM-PSO correction trained on its residuals.

    The correction is taken relative to its value at zero load, so every curve starts from zero."""

    def __init__(self, lt, corr):
        self.lt, self.corr, self.q90, self.name = lt, corr, corr.q90, "Guided LSSVM-PSO"
        self.gamma, self.sigma, self.core, self.source = corr.gamma, corr.sigma, corr.core, corr.source

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        X0 = X.copy()
        X0[:, 8] = 0
        return np.maximum(self.lt.predict(X) + self.corr.predict(X) - self.corr.predict(X0), 0)

    def training_inputs(self):
        return self.corr.training_inputs()


def _from_joblib(name, params):
    import joblib
    import __main__
    # the notebook pickled the class as __main__.LSSVM
    __main__.LSSVM = LSSVM
    sys.modules["__main__"].LSSVM = LSSVM
    m = joblib.load(MODEL_DIR / f"{name}.joblib")
    pipe = m.regressor_
    sc, ls, ty = pipe.named_steps["scaler"], pipe.named_steps["lssvm"], m.transformer_
    return SettlementModel(name, sc.min_, sc.scale_, ty.min_[0], ty.scale_[0], ls.sigma, ls.gamma,
                           ls.alpha_, ls.b_, ls.X_fit_, params["q90"], "joblib")


def _from_npz(name, params, suffix=""):
    w = np.load(MODEL_DIR / f"{name}{suffix}_weights.npz")
    return SettlementModel(name, params["xmin"], params["xscale"], params["ymin"], params["yscale"],
                           params["sigma"], params["gamma"], w["alpha"], w["b"], w["X_support_scaled"],
                           params["q90"], "npz")


def load_models():
    """Return the feature names, the two sets of models and their accuracy."""
    P = json.loads((MODEL_DIR / "model_params.json").read_text())
    tested = {}
    for name in TESTED_NAMES:
        p = P["models"][name]
        try:
            tested[name] = _from_joblib(name, p)
        except Exception:  # different sklearn version, etc.
            tested[name] = _from_npz(name, p)
    N = P["models_new_pile"]
    lt = LoadTransfer(N["Load transfer"])
    corr = _from_npz("Guided-LSSVM-PSO", N["Guided LSSVM-PSO"], "_new_pile")
    new = {"Guided LSSVM-PSO": GuidedModel(lt, corr), "Load transfer": lt,
           "LSSVM-PSO": _from_npz("LSSVM-PSO", N["LSSVM-PSO"], "_new_pile")}
    return P["features"], {"tested": tested, "new": new}, P["performance"]
