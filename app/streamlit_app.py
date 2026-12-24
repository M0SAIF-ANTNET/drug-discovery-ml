"""EGFR bioactivity predictor - a two-screen Streamlit interface.

Screen 1 (Predict): one SMILES box, example molecules, the predicted probability
and the active / inactive call at the model's decision threshold, plus the
structure that was scored.
Screen 2 (Model): which model is loaded, its held-out test metrics and the ROC,
precision-recall and confusion-matrix figures produced by the evaluation step.

Nothing on these screens is recomputed or typed by hand: the numbers come from
``reports/results/app_model_summary.json`` and the figures from
``reports/figures/``, both written by ``python -m src.evaluation.export_app_artifacts``.

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.model_service import ModelUnavailable, load_bundle, load_summary  # noqa: E402
from app.services.prediction_service import draw_molecule, predict_smiles  # noqa: E402

EXAMPLES = {
    "Gefitinib (known EGFR inhibitor)": "COc1cc2ncnc(Nc3cccc(Cl)c3F)c2cc1N1CCN(C)CC1",
    "Erlotinib (known EGFR inhibitor)": "C#Cc1cccc(Nc2ncnc3cc(OCCO)c(OCCO)cc23)c1",
    "Aspirin (not an EGFR inhibitor)": "CC(=O)Oc1ccccc1C(=O)O",
}

st.set_page_config(page_title="EGFR bioactivity predictor", page_icon="🧪", layout="wide")

st.markdown(
    """
    <style>
      .block-container {max-width: 1080px; padding-top: 2.2rem;}
      .verdict {border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: .6rem;}
      .verdict-active {background: #e7f4ec; border: 1px solid #b7ddc6;}
      .verdict-inactive {background: #f7efed; border: 1px solid #e6c8c1;}
      .verdict h2 {margin: 0; font-size: 1.5rem;}
      .verdict p {margin: .25rem 0 0 0; color: #444;}
      .prob {font-size: 2.6rem; font-weight: 600; line-height: 1;}
      .small {color: #666; font-size: .85rem;}
      #MainMenu, header, footer, .stDeployButton {visibility: hidden; height: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle()


@st.cache_data(show_spinner=False)
def get_summary():
    return load_summary()


def verdict_block(probability: float, threshold: float) -> None:
    active = probability >= threshold
    css = "verdict-active" if active else "verdict-inactive"
    call = "Predicted active" if active else "Predicted inactive"
    st.markdown(
        f"""
        <div class="verdict {css}">
          <div class="prob">{probability:.3f}</div>
          <h2>{call}</h2>
          <p>Predicted probability of being active against EGFR.
             Decision threshold {threshold:.2f}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def screen_predict(bundle, summary) -> None:
    st.title("Predict EGFR activity from a SMILES string")
    st.caption(
        f"{bundle.label} trained on {summary['dataset']['n_compounds']:,} ChEMBL CHEMBL203 "
        f"compounds. Active means pIC50 \u2265 {summary['target'].get('active_pIC50_threshold', 6.0):.1f} "
        f"(IC50 \u2264 1 \u00b5M)."
    )

    if "smiles_input" not in st.session_state:
        st.session_state["smiles_input"] = EXAMPLES["Gefitinib (known EGFR inhibitor)"]
    st.session_state.setdefault("prediction", None)
    st.session_state.setdefault("batch_rows", None)
    st.session_state.setdefault("batch_errors", [])

    st.write("**Example molecules**")
    columns = st.columns(len(EXAMPLES))
    for column, (name, smiles) in zip(columns, EXAMPLES.items()):
        if column.button(name, width="stretch"):
            st.session_state["smiles_input"] = smiles

    smiles = st.text_input(
        "SMILES",
        key="smiles_input",
        placeholder="e.g. COc1cc2ncnc(Nc3cccc(Cl)c3F)c2cc1N1CCN(C)CC1",
    )
    if st.button("Predict", type="primary"):
        if not smiles.strip():
            st.session_state["prediction"] = None
            st.warning("Enter a SMILES string first.")
        else:
            try:
                st.session_state["prediction"] = predict_smiles(smiles, bundle)
            except ValueError as error:
                st.session_state["prediction"] = None
                st.error(str(error))

    result = st.session_state["prediction"]
    if result is not None:
        st.divider()
        left, right = st.columns([1.05, 1])
        with left:
            verdict_block(result.probability, bundle.decision_threshold)
            st.markdown(
                f"<span class='small'>Canonical SMILES: {result.canonical_smiles}</span>",
                unsafe_allow_html=True,
            )
        with right:
            st.image(draw_molecule(result.molecule), width="stretch")

    st.divider()
    with st.expander("Score several compounds at once", expanded=bool(st.session_state["batch_rows"])):
        st.caption("One SMILES per line. Results are ranked by predicted probability.")
        batch = st.text_area("SMILES list", height=120, key="batch_input", label_visibility="collapsed")
        if st.button("Rank compounds"):
            lines = [line.strip() for line in batch.splitlines() if line.strip()]
            if not lines:
                st.warning("Add at least one SMILES string.")
            else:
                predictions, errors = predict_smiles(lines, bundle, return_errors=True)
                st.session_state["batch_rows"] = [
                    {
                        "SMILES": item.canonical_smiles,
                        "probability": round(item.probability, 4),
                        "call": "active" if item.probability >= bundle.decision_threshold else "inactive",
                    }
                    for item in sorted(predictions, key=lambda item: item.probability, reverse=True)
                ]
                st.session_state["batch_errors"] = errors

    if st.session_state["batch_rows"]:
        st.dataframe(st.session_state["batch_rows"], width="stretch", hide_index=True)
    if st.session_state["batch_errors"]:
        st.warning(
            f"{len(st.session_state['batch_errors'])} line(s) could not be parsed: "
            + ", ".join(st.session_state["batch_errors"][:3])
        )


def screen_model(bundle, summary) -> None:
    st.title("The model behind the prediction")

    metrics = summary["test_metrics"]
    cross_validation = summary["cross_validation"]
    st.markdown(
        f"**{summary['model']['label']}** - selected by cross-validated ROC-AUC among eight "
        f"classifiers (dummy, logistic regression, decision tree, random forest, LightGBM, "
        f"SVM, k-NN, naive Bayes)."
    )
    st.caption(
        f"Hyperparameters: {json.dumps(summary['model']['best_params'])}. "
        f"Features: {summary['model']['feature_params'].get('n_bits', 2048)} Morgan bits "
        f"(radius {summary['model']['feature_params'].get('radius', 2)}) + 33 RDKit descriptors."
    )

    columns = st.columns(4)
    columns[0].metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}", help="Held-out scaffold split")
    columns[1].metric("Test PR-AUC", f"{metrics['pr_auc']:.3f}", help="Average precision")
    columns[2].metric("Test F1", f"{metrics['f1']:.3f}", help="At threshold 0.50")
    columns[3].metric("Test MCC", f"{metrics['matthews_corrcoef']:.3f}", help="Balanced measure of both classes")

    st.caption(
        f"Cross-validation: ROC-AUC {cross_validation['roc_auc']:.3f}, PR-AUC {cross_validation['pr_auc']:.3f}. "
        f"Test set: {summary['dataset']['n_test']:,} compounds "
        f"({metrics['n_active']:,} active, {metrics['n_inactive']:,} inactive)."
    )

    left, right = st.columns(2)
    left.image(summary["figures"]["roc"], width="stretch")
    right.image(summary["figures"]["pr"], width="stretch")

    left, right = st.columns([1.1, 1])
    with left:
        st.image(summary["figures"]["confusion_matrix"], width="stretch")
    with right:
        st.write("**At the 0.50 threshold**")
        st.write(f"Precision: {metrics['precision']:.3f}")
        st.write(f"Recall: {metrics['recall']:.3f}")
        matrix = metrics["confusion_matrix"]
        st.write(f"True positives: {matrix['tp']:,} of {metrics['n_active']:,} actives")
        st.write(f"False positives: {matrix['fp']:,} of {metrics['n_inactive']:,} inactives")
        st.caption(
            "The model is tuned for recall: it recovers most true actives and over-calls a "
            "share of inactive compounds, which is the right trade-off for a screening "
            "shortlist that a chemist reviews."
        )


def main() -> None:
    try:
        bundle = get_bundle()
    except ModelUnavailable as error:
        st.error(error.message)
        st.info(error.remedy)
        st.stop()
        return

    try:
        summary = get_summary()
    except (FileNotFoundError, json.JSONDecodeError) as error:
        st.error(f"Model summary could not be read: {error}")
        st.info("Run `python -m src.evaluation.export_app_artifacts` to regenerate it.")
        st.stop()
        return

    with st.sidebar:
        st.markdown("### EGFR bioactivity")
        screen = st.radio("Screen", ["Predict", "Model"], label_visibility="collapsed")
        st.divider()
        st.caption(
            "Course project: machine learning for drug discovery. "
            "Predictions are a screening aid, not experimental evidence."
        )

    if screen == "Predict":
        screen_predict(bundle, summary)
    else:
        screen_model(bundle, summary)


main()
