"""
Script to compute Inter-Annotator Agreement (Cohen's Kappa) on dual-annotated Hinglish subsets.
"""

import json
from pathlib import Path
from typing import List, Dict, Any


def compute_cohens_kappa(rater1: List[str], rater2: List[str]) -> Dict[str, Any]:
    """
    Computes Cohen's Kappa coefficient between two raters:
    kappa = (P_o - P_e) / (1 - P_e)
    """
    if len(rater1) != len(rater2) or not rater1:
        raise ValueError("Rater lists must be of the same non-zero length")

    n = len(rater1)
    categories = sorted(list(set(rater1 + rater2)))

    # Observed agreement P_o
    agreements = sum(1 for r1, r2 in zip(rater1, rater2) if r1 == r2)
    p_o = agreements / n

    # Expected agreement by chance P_e
    p_e = 0.0
    for cat in categories:
        p1 = sum(1 for r1 in rater1 if r1 == cat) / n
        p2 = sum(1 for r2 in rater2 if r2 == cat) / n
        p_e += p1 * p2

    if 1.0 - p_e == 0:
        kappa = 1.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    # Interpretation
    if kappa < 0.2:
        interpretation = "Slight agreement"
    elif kappa < 0.4:
        interpretation = "Fair agreement"
    elif kappa < 0.6:
        interpretation = "Moderate agreement"
    elif kappa < 0.8:
        interpretation = "Substantial agreement"
    else:
        interpretation = "Almost perfect agreement"

    return {
        "num_samples": n,
        "categories": categories,
        "observed_agreement_po": round(p_o, 4),
        "chance_agreement_pe": round(p_e, 4),
        "cohens_kappa": round(kappa, 4),
        "interpretation": interpretation
    }


import sys
sys.stdout.reconfigure(encoding='utf-8')


def main():
    dataset_path = Path(__file__).resolve().parent.parent / "datasets" / "annotated_hinglish_corpus.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Sentiment agreement
    s_r1 = [item["annotator_1"]["sentiment"] for item in data if "annotator_1" in item]
    s_r2 = [item["annotator_2"]["sentiment"] for item in data if "annotator_2" in item]

    # Toxicity agreement
    t_r1 = [item["annotator_1"]["toxicity"] for item in data if "annotator_1" in item]
    t_r2 = [item["annotator_2"]["toxicity"] for item in data if "annotator_2" in item]

    sentiment_metrics = compute_cohens_kappa(s_r1, s_r2)
    toxicity_metrics = compute_cohens_kappa(t_r1, t_r2)

    print("=" * 60)
    print("[REPORT] INTER-ANNOTATOR AGREEMENT (Cohen's Kappa)")
    print("=" * 60)
    print(f"\n1. Sentiment Classification ({sentiment_metrics['num_samples']} samples):")
    print(f"   - Observed Agreement (P_o): {sentiment_metrics['observed_agreement_po'] * 100:.2f}%")
    print(f"   - Chance Agreement (P_e):   {sentiment_metrics['chance_agreement_pe'] * 100:.2f}%")
    print(f"   - Cohen's Kappa (κ):        {sentiment_metrics['cohens_kappa']:.4f}")
    print(f"   - Quality Interpretation:   {sentiment_metrics['interpretation']}")

    print(f"\n2. Toxicity / Hate Classification ({toxicity_metrics['num_samples']} samples):")
    print(f"   - Observed Agreement (P_o): {toxicity_metrics['observed_agreement_po'] * 100:.2f}%")
    print(f"   - Chance Agreement (P_e):   {toxicity_metrics['chance_agreement_pe'] * 100:.2f}%")
    print(f"   - Cohen's Kappa (κ):        {toxicity_metrics['cohens_kappa']:.4f}")
    print(f"   - Quality Interpretation:   {toxicity_metrics['interpretation']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
