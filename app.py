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


def bar_chart(names, values, title, order=None):
    """order: list of feature positions, most important first. Default = top 10 by size."""
    if order is None:
        order = np.argsort(np.abs(values))[::-1][:10]
    order = list(order)[::-1]          # reversed so the first feature is drawn at the top
    fig, ax = plt.subplots(figsize=(5.5, max(4, 0.22 * len(order))))
    colors = ["#c0392b" if values[i] > 0 else "#2e6fb5" for i in order]
    ax.barh([names[i] for i in order], values[order], color=colors, height=0.6)
    ax.axvline(0, color="#999999", linewidth=0.8)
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

            q1, q2 = st.columns(2)
            cc = cur[(cur["Loan"] == loan) & (cur["Model"] == model_name)]
            with q1:
                st.markdown("**Deletion curve** (drops faster = more faithful)")
                st.line_chart(cc.pivot(index="Features removed", columns="Method", values="Deletion"))
            with q2:
                st.markdown("**Insertion curve** (rises faster = more faithful)")
                st.line_chart(cc.pivot(index="Features removed", columns="Method", values="Insertion"))
            st.caption("The most important features are replaced with their median value one at a time, "
                       "and the change in the model's prediction is tracked (1 = original prediction, "
                       "0 = prediction when all features are at the median).")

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
    st.bar_chart(chart)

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
    st.bar_chart(sub.pivot(index="Model", columns="Method", values="Gap"))
    st.caption("Group gap = highest group mean − lowest group mean. Smaller means more equal.")

    st.markdown("**Share of attribution given to protected attributes**")
    share = load_table("08_protected_attribution_share.csv", index_col=0)
    share.columns = ["Share"]
    share["Method"] = [i.split(" | ")[0] for i in share.index]
    share["Model"] = [i.split(" | ")[1] for i in share.index]
    st.bar_chart(share.pivot(index="Model", columns="Method", values="Share"))
    st.caption("LIME placed 2.4–3.7 times more weight on sex, age, education and marital status than SHAP.")
