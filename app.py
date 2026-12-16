from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from src.dna_analyzer import analyze_sequence, sliding_window_gc
from src.features import extract_sequence_features
from src.report_generator import build_markdown_report
from src.sequence_io import parse_fasta_text, validate_sequence

st.set_page_config(page_title="GeneVision AI", layout="wide")

SAMPLE_FASTA = """>sample_promoter_candidate_chr1
GCGCGGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAGGCGCGCGCGGCGCGCGCGTATAAAAG
>sample_non_promoter_chr2
ATATATATTTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATTAATT
"""


@st.cache_resource
def load_model_artifact(path: str = "models/genevision_model.joblib"):
    p = Path(path)
    return joblib.load(p) if p.exists() else None


st.title("GeneVision AI — Explainable DNA Sequence Analysis")
st.caption("Educational & research prototype for eukaryotic promoter classification and sequence exploration.")

artifact = load_model_artifact()

st.sidebar.header("1. Sequence Input")
input_mode = st.sidebar.radio("Choose input source:", ["Sample FASTA", "Upload FASTA File", "Paste FASTA"])

fasta_raw = ""
if input_mode == "Sample FASTA":
    fasta_raw = SAMPLE_FASTA
elif input_mode == "Upload FASTA File":
    uploaded = st.sidebar.file_uploader("Upload .fa / .fasta / .txt", type=["fa", "fasta", "fna", "txt"])
    if uploaded:
        fasta_raw = uploaded.read().decode("utf-8", errors="replace")
else:
    fasta_raw = st.sidebar.text_area("Paste FASTA sequence:", value=SAMPLE_FASTA, height=180)

if not fasta_raw.strip():
    st.info("Select a sample FASTA, upload a file, or paste a FASTA sequence in the sidebar to begin.")
    st.stop()

try:
    records = parse_fasta_text(fasta_raw)
except ValueError as e:
    st.error(f"FASTA Parsing Error: {e}")
    st.stop()

record_map = {rec_id: seq for rec_id, seq in records}
selected_id = st.sidebar.selectbox("Select sequence record:", list(record_map.keys()))
raw_seq = record_map[selected_id]

try:
    val_info = validate_sequence(raw_seq, allow_ambiguous=True)
    stats = analyze_sequence(val_info["sequence"])
except ValueError as e:
    st.error(f"Sequence Validation Error: {e}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sequence ID", selected_id)
c2.metric("Length (bp)", stats["length"])
c3.metric("GC Content", f"{stats['gc_percent']}%")
c4.metric("Ambiguous Bases", val_info["ambiguous_count"])

tab1, tab2, tab3, tab4 = st.tabs(
    ["Sequence Explorer", "Promoter Classifier & SHAP", "Model Benchmark", "Export Report"]
)

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        base_df = pd.DataFrame(
            {"Base": ["A", "T", "G", "C", "N"], "Count": [stats["counts"][b] for b in ["A", "T", "G", "C", "N"]]}
        )
        fig_bases = px.bar(base_df, x="Base", y="Count", title="Nucleotide Composition", color="Base")
        st.plotly_chart(fig_bases, use_container_width=True)

    with col_b:
        win_size = st.slider("Sliding Window Size (bp)", 10, min(100, stats["length"]), min(30, stats["length"]))
        gc_prof = pd.DataFrame(sliding_window_gc(val_info["sequence"], window=win_size, step=max(1, win_size // 3)))
        fig_gc = px.line(gc_prof, x="start", y="gc_percent", title="Sliding-Window GC% Profile")
        st.plotly_chart(fig_gc, use_container_width=True)

    feats = extract_sequence_features(val_info["sequence"], k_values=[2])
    dinuc_df = pd.DataFrame(
        [{"Dinucleotide": k.replace("kmer_", ""), "Frequency": v} for k, v in feats.items() if k.startswith("kmer_")]
    )
    fig_kmer = px.bar(dinuc_df, x="Dinucleotide", y="Frequency", title="Dinucleotide (2-mer) Frequencies")
    st.plotly_chart(fig_kmer, use_container_width=True)

    with st.expander("View Complement & Reverse Complement"):
        st.text_area("Reverse Complement", stats["reverse_complement"], height=100)

prediction_payload = None
with tab2:
    if artifact is None:
        st.warning("No trained model found at `models/genevision_model.joblib`. Run `python -m src.train_models` first.")
    else:
        expected_len = artifact["expected_length"]
        st.info(
            f"Active Model: **{artifact['model_name']}** | Organism: **{artifact['organism']}** ({artifact['assembly']}) | Expected Window: **{expected_len} bp**"
        )
        if stats["length"] != expected_len:
            st.warning(
                f"Input length ({stats['length']} bp) differs from training window ({expected_len} bp). Interpret predictions cautiously."
            )

        seq_feats = extract_sequence_features(val_info["sequence"], k_values=artifact["k_values"])
        X_input = pd.DataFrame([seq_feats])[artifact["feature_names"]]
        prob = float(artifact["model"].predict_proba(X_input)[0, 1])
        pred_label = "Promoter-like (1)" if prob >= 0.5 else "Non-promoter (0)"

        m1, m2 = st.columns(2)
        m1.metric("Predicted Class", pred_label)
        m2.metric("Model Score (Promoter Probability)", f"{prob:.4f}")

        bg = artifact["background_data"]
        explainer = shap.Explainer(
            lambda x: artifact["model"].predict_proba(pd.DataFrame(x, columns=artifact["feature_names"]))[:, 1], bg
        )
        sv = explainer(X_input).values[0]
        contrib = sorted(zip(artifact["feature_names"], sv), key=lambda x: abs(x[1]), reverse=True)[:10]
        prediction_payload = {"predicted_label": pred_label, "probability": prob, "top_contributions": contrib}

        shap_df = pd.DataFrame(contrib, columns=["Feature", "SHAP_Contribution"]).iloc[::-1]
        fig_shap = go.Figure(
            go.Bar(
                x=shap_df["SHAP_Contribution"],
                y=shap_df["Feature"],
                orientation="h",
                marker_color=["#2ca02c" if v > 0 else "#d62728" for v in shap_df["SHAP_Contribution"]],
            )
        )
        fig_shap.update_layout(title="Top 10 Feature Contributions (Local SHAP)", xaxis_title="Impact on Promoter Score")
        st.plotly_chart(fig_shap, use_container_width=True)
        st.caption("Note: SHAP values describe model behavior on sequence features, not biological causation.")

with tab3:
    if artifact is None:
        st.warning("Train models first to view held-out benchmark metrics.")
    else:
        metrics_df = pd.DataFrame(artifact["metrics"]).T.drop(columns=["confusion_matrix"])
        st.subheader("Held-Out Chromosome Split Evaluation")
        st.dataframe(metrics_df, use_container_width=True)

        st.subheader("Global Top 15 Features (Mean |SHAP|)")
        g_df = pd.DataFrame(
            list(artifact["global_shap_top15"].items()), columns=["Feature", "Mean_Abs_SHAP"]
        ).iloc[::-1]
        st.plotly_chart(px.bar(g_df, x="Mean_Abs_SHAP", y="Feature", orientation="h"), use_container_width=True)

with tab4:
    report_md = build_markdown_report(selected_id, val_info, stats, prediction_payload, artifact)
    st.markdown(report_md)
    st.download_button(
        label="Download Reproducible Report (.md)",
        data=report_md,
        file_name=f"{selected_id}_genevision_report.md",
        mime="text/markdown",
    )
