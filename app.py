"""Bored Pile Settlement Predictor — Streamlit GUI for the trained LSSVM, LSSVM-PSO and LSSVM-GWO models.

Run locally:   pip install -r requirements.txt   then   streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lssvm_model import NEW_NAMES, TESTED_NAMES, load_models

QMAX = 32.4        # highest test load, MN

st.set_page_config(page_title="Bored Pile Settlement Predictor", page_icon="🏗️", layout="wide")

# ----------------------------------------------------------------------------- style
NAVY, TEAL, AMBER, PLUM, GREY, RED = "#12345a", "#1a9c8c", "#e0893a", "#6d4c9f", "#7b8794", "#d9402b"
MODEL_COL = {"Guided LSSVM-PSO": NAVY, "Load transfer": TEAL, "LSSVM-PSO": AMBER, "LSSVM-GWO": PLUM, "LSSVM": GREY}
MODEL_DASH = {"Guided LSSVM-PSO": "solid", "Load transfer": "dash", "LSSVM-PSO": "solid", "LSSVM-GWO": "dash", "LSSVM": "dot"}
st.markdown(f"""
<style>
.block-container {{padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1300px;}}
.hero {{border-radius: 16px; padding: 20px 26px; color: #fff; margin-bottom: 10px;
  background: linear-gradient(110deg, #0f2b4c 0%, #14456e 45%, #13867c 100%);}}
.hero h1 {{font-family: Georgia, 'Times New Roman', serif; font-size: 30px; margin: 0 0 4px 0; color: #fff;}}
.hero p {{margin: 0; opacity: .92; font-size: 14.5px;}}
.badge {{display: inline-block; border: 1px solid rgba(255,255,255,.6); border-radius: 999px; padding: 3px 12px;
  font-size: 12.5px; font-weight: 600; margin: 8px 8px 0 0; background: rgba(255,255,255,.1);}}
.kpi {{border-radius: 12px; padding: 12px 14px; color: #fff; min-height: 128px;}}
.kpi .t {{font-size: 13px; font-weight: 600; opacity: .95;}}
.kpi .v {{font-family: Georgia, serif; font-size: 27px; font-weight: 700; margin-top: 2px; white-space: nowrap;}}
.kpi .v small {{font-size: 15px;}}
.kpi .s {{font-size: 12px; opacity: .9;}}
.k1 {{background: linear-gradient(135deg, #0f2b4c, #1d5b8f);}}
.k2 {{background: linear-gradient(135deg, #0f8a7a, #2cc0a6);}}
.k3 {{background: linear-gradient(135deg, #d0702a, #f0a25a);}}
.k4 {{background: linear-gradient(135deg, #5a3d8a, #8a67c4);}}
.sec {{font-family: Georgia, serif; font-size: 18px; font-weight: 700; border-left: 4px solid {AMBER};
  padding-left: 10px; margin: 6px 0 8px 0;}}
.chip {{display: inline-block; border-radius: 999px; padding: 3px 11px; font-size: 12.5px; font-weight: 700;
  border: 1.5px solid; margin: 0 6px 6px 0;}}
.ok {{color: #1f8a4c; background: #e6f4ec; border-color: #1f8a4c;}}
.warn {{color: #b26a00; background: #fdf1de; border-color: #b26a00;}}
.bad {{color: #b3261e; background: #fbe7e5; border-color: #b3261e;}}
.note {{color: #5b6b80; font-size: 12.5px;}}
</style>
<div class="hero">
  <h1>🏗️ Bored Pile Settlement Predictor</h1>
  <p>Pile-head settlement from pile geometry, SPT soil profile and applied load ·
     LSSVM models optimized by PSO and GWO · 90% conformal prediction intervals</p>
  <span class="badge">51 static load tests · 750 points</span><span class="badge">Bangkok subsoil · first loading</span>
  <span class="badge">Research prototype</span>
</div>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- models
@st.cache_resource
def get_models():
    F, M, PERF = load_models()
    Xtr = M["new"]["LSSVM-PSO"].training_inputs()
    _, first = np.unique(np.round(Xtr[:, :8], 6), axis=0, return_index=True)
    piles = Xtr[np.sort(first), :8]                                  # tested piles, numbered as in the database
    lo, hi = Xtr.min(0), Xtr.max(0)
    b, a = np.polyfit(piles[:, 1], piles[:, 7], 1)                    # sigma'_v,tip vs L
    sd = float(np.std(piles[:, 7] - (a + b * piles[:, 1])))
    z = (Xtr - lo) / np.where(hi > lo, hi - lo, 1)
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
    nn95 = float(np.quantile(d.min(1), 0.95))
    return F, M, PERF, Xtr, piles, lo, hi, (a, b, sd), nn95


F, SETS, PERF, XTR, PILES, LO, HI, (A0, A1, RSD), NN95 = get_models()
META = {  # label, unit, step, format
    "D": ("D – pile diameter", "m", 0.05, "%.2f"),
    "L": ("L – pile length", "m", 0.5, "%.2f"),
    "R_c": ("R_c – clay ratio along shaft", "–", 0.01, "%.3f"),
    "N_c_avg": ("N_c,avg – average SPT N in clay", "blows/0.3 m", 0.5, "%.2f"),
    "N_s_avg": ("N_s,avg – average SPT N in sand", "blows/0.3 m", 0.5, "%.2f"),
    "N_tip": ("N_tip – SPT N at pile tip", "blows/0.3 m", 1.0, "%.2f"),
    "I_tc": ("I_tc – tip-clay index", "–", 0.05, "%.3f"),
    "sigma_v_tip": ("σ′_v,tip – effective stress at tip", "kPa", 5.0, "%.1f"),
    "Q": ("Q – applied load", "MN", 0.1, "%.1f"),
}

SYM = {"D": "$D$", "L": "$L$", "R_c": "$R_c$", "N_c_avg": "$N_{c,avg}$", "N_s_avg": "$N_{s,avg}$", "N_tip": "$N_{tip}$",
       "I_tc": "$I_{tc}$", "sigma_v_tip": r"$\sigma'_{v,tip}$"}
TXT = {"D": "D", "L": "L", "R_c": "Rc", "N_c_avg": "Nc,avg", "N_s_avg": "Ns,avg", "N_tip": "Ntip", "I_tc": "Itc", "sigma_v_tip": "σ′v,tip", "Q": "Q"}

# ----------------------------------------------------------------------------- inputs
left, right = st.columns([1, 2.15], gap="medium")
with left:
    case = st.radio("What is predicted?", ["New pile", "Tested pile (interpolation)"], horizontal=True,
                    help="New pile: models tuned with folds formed by pile; interval from the leave-one-pile-out errors of the 51 piles. "
                         "Tested pile: models of the 80/20 split, valid only for load steps of the 51 tested piles.")
    NEW = case == "New pile"; M = SETS["new" if NEW else "tested"]
    MODEL_NAMES = NEW_NAMES if NEW else TESTED_NAMES; BEST = "Guided LSSVM-PSO" if NEW else "LSSVM-PSO"
    st.markdown('<div class="sec">Pile and soil inputs</div>', unsafe_allow_html=True)
    opts = ["Custom input"] + [f"Pile {i+1} · D {p[0]:.2f} m · L {p[1]:.1f} m" for i, p in enumerate(PILES)]
    choice = st.selectbox("Start from a tested pile", opts, index=3)
    if choice != "Custom input" and st.session_state.get("_pile") != choice:
        p = PILES[opts.index(choice) - 1]
        for k, v in zip(F[:8], p):
            st.session_state[k] = float(round(v, 4))
        st.session_state["_pile"] = choice
    st.session_state.setdefault("Q", 15.7)
    c = st.columns(3)
    x = []
    for j, k in enumerate(F[:8]):
        lab, unit, step, fmt = META[k]
        with c[j % 3]:
            x.append(st.number_input(f"{SYM[k]} ({unit.replace('blows/0.3 m', 'blows')})", key=k, step=step, format=fmt, help=f"{lab} ({unit})"))
    q = st.slider("Q – applied load (MN)", 0.0, QMAX, step=0.1, key="Q")
    x.append(q)
    x = np.array(x, float)
    main = st.selectbox("Main model", [BEST] + [n for n in MODEL_NAMES if n != BEST],
                        format_func=lambda n: n + (" (selected model)" if n == BEST else ""))

    # applicability domain
    st.markdown('<div class="sec">Applicability domain</div>', unsafe_allow_html=True)
    chips, worst = [], "ok"
    for j, k in enumerate(F):
        if x[j] < LO[j] - 1e-9 or x[j] > HI[j] + 1e-9:
            chips.append(("bad", f"✗ {TXT[k]} outside {LO[j]:.4g}–{HI[j]:.4g}")); worst = "bad"
    if worst == "ok":
        chips.append(("ok", "✓ All inputs within tested ranges"))
    exp_s = A0 + A1 * x[1]
    if abs(x[7] - exp_s) > 3 * RSD:
        chips.append(("warn", f"⚠ σ′v,tip unusual for L = {x[1]:.1f} m (expected ≈ {exp_s:.0f} kPa)")); worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    else:
        chips.append(("ok", "✓ σ′v,tip consistent with L"))
    z = (x - LO) / np.where(HI > LO, HI - LO, 1); zt = (XTR - LO) / np.where(HI > LO, HI - LO, 1)
    if np.sqrt(((zt - z) ** 2).sum(1)).min() > 1.5 * NN95:
        chips.append(("warn", "⚠ Far from tested combinations")); worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    else:
        chips.append(("ok", "✓ Close to tested data"))
    chips.append({"ok": ("ok", "✓ Inside applicability domain"), "warn": ("warn", "⚠ Near the edge of the domain"),
                  "bad": ("bad", "✗ Extrapolation: use with caution")}[worst])
    st.markdown("".join(f'<span class="chip {c_}">{t}</span>' for c_, t in chips), unsafe_allow_html=True)
    st.markdown('<p class="note">Predictions outside the tested ranges are extrapolations.</p>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------- predictions
pred = {n: float(M[n].predict(x)[0]) for n in MODEL_NAMES}
second = "Load transfer" if NEW else "LSSVM-GWO"
other = second if main != second else BEST
qm = M[main].q90
top = float(min(QMAX, max(5.0, np.ceil(max(x[8] * 1.25, 10.0)))))
Qs = np.linspace(0, top, 61)
curve = {n: M[n].predict(np.column_stack([np.tile(x[:8], (len(Qs), 1)), Qs])) for n in MODEL_NAMES}


def layout(fig, xt, yt, h=430):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), template="simple_white",
                      font=dict(family="Times New Roman, serif", size=14),
                      legend=dict(orientation="h", y=-0.2, x=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", xaxis_title=xt, yaxis_title=yt)
    fig.update_xaxes(showgrid=True, gridcolor="#e3e8ee", mirror=True, ticks="inside", showline=True)
    fig.update_yaxes(showgrid=True, gridcolor="#e3e8ee", mirror=True, ticks="inside", showline=True)
    return fig


with right:
    k = st.columns(4)
    cards = [("k1", "Predicted settlement", f"{pred[main]:.2f}", f"{main}" + (" · selected model" if main == BEST else "")),
             ("k2", "90% interval", f"{max(0, pred[main]-qm):.1f}–{pred[main]+qm:.1f}", f"± {qm:.2f} mm, " + ("leave-one-pile-out errors" if NEW else "150 testing points of tested piles")),
             ("k3", f"{other} prediction", f"{pred[other]:.2f}", f"difference {pred[other]-pred[main]:+.2f} mm"),
             ("k4", "Applied load", f"{x[8]:.1f}", f"σ′v,tip = {x[7]:.0f} kPa")]
    for col, (cls, t, v, s) in zip(k, cards):
        unit = "MN" if cls == "k4" else "mm"
        col.markdown(f'<div class="kpi {cls}"><div class="t">{t}</div><div class="v">{v} <small>{unit}</small></div>'
                     f'<div class="s">{s}</div></div>', unsafe_allow_html=True)
    m = M[main]
    if main == "Load transfer":
        st.caption(f"Load transfer: α_s = {m.p['a_s']:.2f}, M_s = {m.p['M_s']:.4f}, calibrated on 51 piles")
    else:
        st.caption(f"{main}: γ = {m.gamma:.3g}, σ = {m.sigma:.4g}, {len(m.core.alpha_)} support vectors")

    t1, t2, t3 = st.tabs(["Settlement prediction", "Load–settlement curve", "Model comparison"])

    def curve_fig(models, h):
        fig = go.Figure()
        c0 = curve[main]
        fig.add_trace(go.Scatter(x=np.r_[Qs, Qs[::-1]], y=np.r_[c0 + qm, np.maximum(c0 - qm, 0)[::-1]], fill="toself", mode="lines",
                                 fillcolor="rgba(18,52,90,0.15)", line=dict(width=0), name="90% interval", hoverinfo="skip"))
        for n in models:
            fig.add_trace(go.Scatter(x=Qs, y=curve[n], name=n + (" (main)" if n == main else ""),
                                     line=dict(color=MODEL_COL[n], dash=MODEL_DASH[n], width=3 if n == main else 2)))
        fig.add_trace(go.Scatter(x=[x[8]], y=[pred[main]], mode="markers", name="Current load",
                                 marker=dict(size=13, color=TEAL, line=dict(color="white", width=2))))
        return layout(fig, "Applied load, Q (MN)", "Settlement, s (mm)", h)

    with t1:
        a, b = st.columns(2)
        with a:
            st.markdown('<div class="sec">Applicability domain</div>', unsafe_allow_html=True)
            Ls = np.array([38, 72]); fig = go.Figure()
            fig.add_trace(go.Scatter(x=np.r_[Ls, Ls[::-1]], y=np.r_[A0 + A1 * Ls + 3 * RSD, (A0 + A1 * Ls - 3 * RSD)[::-1]],
                                     fill="toself", mode="lines", fillcolor="rgba(26,156,140,0.18)", line=dict(width=0), name="Tested range (±3 SD)", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=PILES[:, 1], y=PILES[:, 7], mode="markers", name="Tested pile",
                                     marker=dict(size=9, color="white", line=dict(color=NAVY, width=1.6))))
            fig.add_trace(go.Scatter(x=[x[1]], y=[x[7]], mode="markers", name="Current input",
                                     marker=dict(symbol="diamond", size=16, color=AMBER, line=dict(color="#4a2a0c", width=1.4))))
            st.plotly_chart(layout(fig, "Pile length, L (m)", "σ′v,tip (kPa)"), width="stretch")
        with b:
            st.markdown('<div class="sec">Predicted load–settlement curve</div>', unsafe_allow_html=True)
            st.plotly_chart(curve_fig([main], 430), width="stretch")

    with t2:
        st.markdown('<div class="sec">Load–settlement curve of the current pile</div>', unsafe_allow_html=True)
        st.plotly_chart(curve_fig(MODEL_NAMES, 440), width="stretch")
        tbl = pd.DataFrame({"Q (MN)": np.round(Qs[::2], 2)})
        for n in MODEL_NAMES:
            tbl[f"{n} (mm)"] = np.round(curve[n][::2], 3)
        tbl[f"{main} lower 90% (mm)"] = np.round(np.maximum(curve[main][::2] - qm, 0), 3)
        tbl[f"{main} upper 90% (mm)"] = np.round(curve[main][::2] + qm, 3)
        st.dataframe(tbl, width="stretch", hide_index=True, height=320)
        st.download_button("⬇ Download table (CSV)", tbl.to_csv(index=False).encode(), "load_settlement_prediction.csv", "text/csv")

    with t3:
        a, b = st.columns(2)
        with a:
            st.markdown('<div class="sec">Prediction of each model</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=MODEL_NAMES, y=[pred[n] for n in MODEL_NAMES],
                                   marker_color=[MODEL_COL[n] for n in MODEL_NAMES],
                                   error_y=dict(type="data", array=[M[n].q90 for n in MODEL_NAMES], color="#15233a", thickness=1.6),
                                   text=[f"{pred[n]:.2f} mm" for n in MODEL_NAMES], textposition="inside", insidetextanchor="start"))
            fig.update_layout(showlegend=False)
            st.plotly_chart(layout(fig, "", "Settlement, s (mm)"), width="stretch")
        with b:
            st.markdown('<div class="sec">Accuracy</div>', unsafe_allow_html=True)
            P = PERF["new" if NEW else "tested"]
            st.dataframe(pd.DataFrame({"Model": MODEL_NAMES, "R²": [P[n]["R2"] for n in MODEL_NAMES], "RMSE": [P[n]["RMSE"] for n in MODEL_NAMES],
                                       "MAE": [P[n]["MAE"] for n in MODEL_NAMES], "a20": [P[n]["a20"] for n in MODEL_NAMES]}),
                         hide_index=True, width="stretch")
            st.caption("RMSE and MAE in mm. " + ("Leave-one-pile-out validation, 51 piles." if NEW else "150 random testing points of tested piles (interpolation)."))
        st.markdown('<div class="sec">One-at-a-time sensitivity at the current input</div>', unsafe_allow_html=True)
        p10, p90 = np.percentile(XTR, 10, axis=0), np.percentile(XTR, 90, axis=0)
        rows = []
        for j, kk in enumerate(F):
            lo_, hi_ = x.copy(), x.copy(); lo_[j], hi_[j] = p10[j], p90[j]
            rows.append((TXT[kk], float(M[main].predict(lo_)[0]) - pred[main], float(M[main].predict(hi_)[0]) - pred[main]))
        rows.sort(key=lambda r: max(abs(r[1]), abs(r[2])))
        fig = go.Figure()
        fig.add_trace(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h", name="Input at 10th percentile", marker_color=TEAL))
        fig.add_trace(go.Bar(y=[r[0] for r in rows], x=[r[2] for r in rows], orientation="h", name="Input at 90th percentile", marker_color=AMBER))
        fig.update_layout(barmode="overlay")
        st.plotly_chart(layout(fig, "Change in predicted settlement (mm)", "", 360), width="stretch")
        st.caption("Inputs are varied one at a time, so correlated inputs (L and σ′v,tip) can create combinations outside the tested data.")

st.markdown('<p class="note" style="text-align:center">For the first loading of bored piles in Bangkok subsoil within the tested ranges. '
            'For research use; verify with load tests before design.</p>', unsafe_allow_html=True)
