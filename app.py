"""
FYP demo: Evaluating SHAP and LIME explanations in credit scoring
Run with:  streamlit run app.py

Needs only the "results" folder. Run make_demo.py once first to create the demo loan files.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

RES_DIR = "results"


st.set_page_config(page_title="XAI Evaluation in Credit Scoring", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_data
def load_table(name, **kw):
    return pd.read_csv(os.path.join(RES_DIR, name), **kw)


METHOD_COLORS = {"SHAP": "#257de0", "LIME": "#f47230", "Random": "#9e9e9e", "SHAP (Kernel)": "#7fb3ee"}


def num(v, signed=False, pct=False):
    """Readable number for labels."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if pct:
        return f"{v:.1%}"
    a = abs(v)
    f = "{:+.3f}" if signed else "{:.3f}"
    if 0 < a < 0.001:
        f = "{:+.1e}" if signed else "{:.1e}"
    elif a >= 100:
        f = "{:+.0f}" if signed else "{:.0f}"
    return f.format(v)


def grouped_bar(df, ylabel="", pct=False):
    """df: rows = models, columns = methods. Grouped bars with the value on top of each bar."""
    df = df.dropna(how="all", axis=1)
    methods = list(df.columns)
    x = np.arange(len(df))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, m in enumerate(methods):
        bars = ax.bar(x + (k - (len(methods) - 1) / 2) * w, df[m].values, w * 0.92,
                      label=m, color=METHOD_COLORS.get(m, "#888888"))
        for b, v in zip(bars, df[m].values):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, num(v, pct=pct), ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7.5, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if pct:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.margins(y=0.15)
    ax.legend(fontsize=8, frameon=False, ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def curve_chart(cc, col, title):
    """Deletion / insertion curves in probability of default, with labels at 0, 5, 10 and 20 features."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    start_done = False
    for m, g in cc.groupby("Method"):
        g = g.sort_values("Features removed")
        ax.plot(g["Features removed"], g[col], marker="o", markersize=3, linewidth=2 if m != "Random" else 1.2,
                color=METHOD_COLORS.get(m, "#888888"), label=m)
        for k in (0, 5, 10, 20):
            r = g[g["Features removed"] == k]
            if k == 0 and start_done:          # all lines start at the same point: label it once
                continue
            if len(r):
                ax.annotate(f"{float(r[col].iloc[0]):.1%}", (k, float(r[col].iloc[0])),
                            textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7,
                            color=METHOD_COLORS.get(m, "#888888"))
        start_done = True
    ax.set_xlabel("Number of top features changed", fontsize=8)
    ax.set_ylabel("Probability of default", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def bar_chart(names, values, title, order=None):
    """order: list of feature positions, most important first. Default = top 10 by size."""
    if order is None:
        order = np.argsort(np.abs(values))[::-1][:10]
    order = list(order)[::-1]          # reversed so the first feature is drawn at the top
    fig, ax = plt.subplots(figsize=(5.5, max(4, 0.22 * len(order))))
    colors = ["#c0392b" if values[i] > 0 else "#2e6fb5" for i in order]
    vals = values[order]
    ax.barh([names[i] for i in order], vals, color=colors, height=0.6)
    ax.axvline(0, color="#999999", linewidth=0.8)
    span = max(np.abs(vals).max(), 1e-9)
    for y, v in enumerate(vals):                      # value label at the end of each bar
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), y, num(v, signed=True),
                va="center", ha="left" if v >= 0 else "right", fontsize=7, color="#333333")
    lo, hi = min(vals.min(), 0), max(vals.max(), 0)
    ax.set_xlim(lo - 0.3 * span if lo < 0 else lo, hi + 0.3 * span if hi > 0 else hi)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Contribution  (red = raises default risk, blue = lowers it)", fontsize=8)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- page
st.title("Evaluating SHAP and LIME Explanations in Credit Scoring")
st.caption("Final Year Project demo · Khoo Song Hui")

tab1, tab2, tab3 = st.tabs(["1. Three demo loans", "2. Framework results", "3. Fairness of explanations"])

# ---- Tab 1: three fixed demo loans (pre-computed by make_demo.py)
with tab1:
    try:
        loans = load_table("demo_loans.csv")
        expl = load_table("demo_explanations.csv")
        loaded = True
    except FileNotFoundError:
        st.error("Demo files not found. Run `python make_demo.py` once first.")
        loaded = False

    if loaded:
        c1, c2 = st.columns([1, 2])
        with c1:
            loan = st.radio("Loan", list(loans["Loan"].unique()))
            model_list = list(loans["Model"].unique())
            model_name = st.selectbox("Model", model_list,
                                      index=model_list.index("XGBoost") if "XGBoost" in model_list else 0)
        row = loans[(loans["Loan"] == loan) & (loans["Model"] == model_name)].iloc[0]
        with c2:
            m1, m2, m3 = st.columns(3)
            m1.metric("Probability of default", f"{row['PD']:.1%}")
            m2.metric("Decision", row["Decision"], help=f"Threshold {row['Threshold']:.3f} (Youden's J)")
            m3.metric("Actual outcome", row["Actual"])

        e = expl[(expl["Loan"] == loan) & (expl["Model"] == model_name)].reset_index(drop=True)
        names = e["Feature"].tolist()
        s_vals, l_vals = e["SHAP"].values, e["LIME"].values
        mode = st.radio("Feature order", ["Each method's own top 10", "Same features for both (SHAP's top 10)",
                                          "Choose my own features", "All features"], horizontal=True)
        if mode == "Each method's own top 10":
            s_order = l_order = None
        elif mode == "All features":
            s_order = l_order = list(np.argsort(-np.abs(s_vals)))
        elif mode.startswith("Same"):
            s_order = l_order = list(np.argsort(-np.abs(s_vals))[:10])
        else:
            default = [names[j] for j in np.argsort(-np.abs(s_vals))[:5]]
            chosen = st.multiselect("Features to show (in this order, top first)", names, default=default)
            s_order = l_order = [names.index(f) for f in chosen] or None
        a, b = st.columns(2)
        a.pyplot(bar_chart(names, s_vals, "SHAP", s_order))
        b.pyplot(bar_chart(names, l_vals, "LIME", l_order))

        top_s = set(np.argsort(-np.abs(s_vals))[:5])
        top_l = set(np.argsort(-np.abs(l_vals))[:5])
        shared = [names[j] for j in top_s & top_l]
        st.info(f"**Top-5 agreement between SHAP and LIME:** {len(shared)} of 5 features shared "
                f"(Jaccard = {len(top_s & top_l) / len(top_s | top_l):.2f}). "
                f"Shared: {', '.join(shared) if shared else 'none'}")

        # ---- explanation quality of this loan
        st.divider()
        st.subheader("Testing the quality of these explanations")
        try:
            met = load_table("demo_metrics.csv")
            cur = load_table("demo_curves.csv")
        except FileNotFoundError:
            st.warning("Run `python make_demo.py` again to create demo_metrics.csv and demo_curves.csv.")
        else:
            mm = met[(met["Loan"] == loan) & (met["Model"] == model_name)].set_index("Method")
            mm = mm.drop(columns=["Loan", "Model"]).T
            st.dataframe(mm.style.format("{:.3f}", na_rep="–"), use_container_width=True)
            st.caption("Random = random attributions (a sanity check: real explanations should clearly beat it). "
                       "Stability = 5 runs with different random seeds.")

            if "Baseline PD" not in cur.columns:
                st.warning("demo_curves.csv is from an older version. Run `python make_demo.py` again and "
                           "upload the new demo_curves.csv and demo_metrics.csv to the results folder.")
            else:
                q1, q2 = st.columns(2)
                cc = cur[(cur["Loan"] == loan) & (cur["Model"] == model_name)]
                base_pd = float(cc["Baseline PD"].iloc[0])
                with q1:
                    st.markdown("**Deletion**: remove the top features one by one (drops faster = more faithful)")
                    st.pyplot(curve_chart(cc, "Deletion PD", "Deletion"))
                with q2:
                    st.markdown("**Insertion**: add the top features back one by one (rises faster = more faithful)")
                    st.pyplot(curve_chart(cc, "Insertion PD", "Insertion"))
                with st.expander("All values of the deletion and insertion curves"):
                    tbl = cc.pivot(index="Features removed", columns="Method", values=["Deletion PD", "Insertion PD"])
                    st.dataframe(tbl.style.format("{:.1%}"), use_container_width=True)
                st.caption(f"Y-axis = probability of default. 'Removed' features are set to their training median. "
                           f"This loan's PD is {row['PD']:.1%}; with every feature at the median the PD is {base_pd:.1%}.")
                if abs(row["PD"] - base_pd) < 0.05:
                    st.caption("This loan's PD is close to the all-median PD, so there is little to remove and the "
                               "normalised deletion/insertion AUC is unreliable for this single loan.")


        with st.expander("Feature values and LIME rules for the top 10 features"):
            top = e.reindex(e["SHAP"].abs().sort_values(ascending=False).index)[:10]
            st.markdown("**Top 10 by SHAP**")
            st.dataframe(top[["Feature", "Value", "SHAP"]], hide_index=True, use_container_width=True)
            top = e.reindex(e["LIME"].abs().sort_values(ascending=False).index)[:10]
            st.markdown("**Top 10 by LIME**")
            st.dataframe(top[["LIME rule", "LIME"]], hide_index=True, use_container_width=True)

# ---- Tab 2: evaluation framework results (LendingClub)
with tab2:
    st.subheader("Results of the evaluation framework on LendingClub")
    summ = load_table("06_summary_all_dimensions.csv")
    st.dataframe(summ, use_container_width=True, hide_index=True)
    st.caption("↑ higher is better, ↓ lower is better. 'Random' is a random-attribution baseline.")

    metric = st.selectbox("Compare a metric", [c for c in summ.columns if c not in ("Model", "Method")])
    chart = summ[summ["Method"] != "Random"].pivot(index="Model", columns="Method", values=metric)
    st.pyplot(grouped_bar(chart, metric))

    st.markdown("""
**Key findings**
- SHAP was more faithful and more stable than LIME for every model.
- SHAP and LIME often disagreed, sharing only 1–2 of their top-5 features.
- Neither method was simple: 24–32 of 85 features carried more than 1% of the attribution.
- Tree SHAP was the fastest; Kernel SHAP for the SVM was the slowest.
- **SHAP + XGBoost** gave the best balance of accuracy and explanation quality.
""")

# ---- Tab 3: fairness (Taiwan)
with tab3:
    st.subheader("Is explanation quality equal across groups? (Taiwan dataset)")

    tests = load_table("10_fairness_all_tests.csv")
    sig = tests[tests["Significant (5%)"] == True]
    k1, k2 = st.columns(2)
    k1.metric("Tests run", len(tests))
    k2.metric("Significant after Benjamini–Hochberg", len(sig))
    st.dataframe(sig[["Attribute", "Method", "Model", "Metric", "Gap", "p (BH-adjusted)", "Worst group"]],
                 use_container_width=True, hide_index=True)

    attr = st.selectbox("Protected attribute", ["Sex", "Age", "Education", "Marriage"])
    met = st.selectbox("Metric", sorted(tests["Metric"].unique()))
    sub = tests[(tests["Attribute"] == attr) & (tests["Metric"] == met)]
    st.pyplot(grouped_bar(sub.pivot(index="Model", columns="Method", values="Gap"), f"Group gap ({met})"))
    st.caption("Group gap = highest group mean − lowest group mean. Smaller means more equal.")

    st.markdown("**Share of attribution given to protected attributes**")
    share = load_table("08_protected_attribution_share.csv", index_col=0)
    share.columns = ["Share"]
    share["Method"] = [i.split(" | ")[0] for i in share.index]
    share["Model"] = [i.split(" | ")[1] for i in share.index]
    st.pyplot(grouped_bar(share.pivot(index="Model", columns="Method", values="Share"),
                          "Share of total |attribution|", pct=True))
    st.caption("LIME placed 2.4–3.7 times more weight on sex, age, education and marital status than SHAP.")
