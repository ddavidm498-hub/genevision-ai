from datetime import datetime, timezone
from typing import Dict


def build_markdown_report(
    record_id: str,
    seq_validation: Dict,
    seq_stats: Dict,
    prediction_result: Dict | None,
    model_meta: Dict | None,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# GeneVision AI — Sequence Analysis Report",
        f"- **Generated:** {timestamp}",
        f"- **Sequence ID:** `{record_id}`",
        f"- **Length:** {seq_stats['length']} bp",
        f"- **Strict ACGT:** {seq_validation['is_strict_acgt']} (Ambiguous bases: {seq_validation['ambiguous_count']})",
        "",
        "## 1. Sequence Composition",
        f"- **GC Content:** {seq_stats['gc_percent']}%",
        f"- **AT Content:** {seq_stats['at_percent']}%",
        f"- **Base Counts:** A={seq_stats['counts']['A']}, T={seq_stats['counts']['T']}, G={seq_stats['counts']['G']}, C={seq_stats['counts']['C']}, N={seq_stats['counts']['N']}",
        f"- **Reverse Complement (first 60 bp):** `{seq_stats['reverse_complement'][:60]}...`",
        "",
    ]

    if prediction_result and model_meta:
        lines.extend(
            [
                "## 2. Promoter Classifier Output",
                f"- **Model:** {model_meta['model_name']} ({model_meta['organism']}, {model_meta['assembly']})",
                f"- **Predicted Class:** {prediction_result['predicted_label']}",
                f"- **Promoter Score:** {prediction_result['probability']:.4f} (Threshold: 0.50)",
                "",
                "### Top Local Feature Contributions (SHAP)",
            ]
        )
        for feat, val in prediction_result["top_contributions"]:
            lines.append(f"- `{feat}`: {val:+.5f}")
        lines.extend(
            [
                "",
                "> **Disclaimer:** Research prototype only. Feature importance reflects statistical model behavior, not biological causation or clinical diagnosis.",
            ]
        )

    return chr(10).join(lines)
