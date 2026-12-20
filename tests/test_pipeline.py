"""Verification tests for preprocessing, feature ordering, clustering, and Streamlit app."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation_pipeline import MODEL_FEATURES, load_artifacts, predict_customer_segment


def test_artifacts_and_feature_order() -> None:
    artifacts = load_artifacts(PROJECT_ROOT / "models")
    assert artifacts["feature_list"] == MODEL_FEATURES, (
        f"Feature order mismatch: {artifacts['feature_list']} != {MODEL_FEATURES}"
    )
    assert artifacts["kmeans"].n_clusters == 6
    assert len(artifacts["profiles"]) == 6


def test_diverse_customer_predictions() -> None:
    artifacts = load_artifacts(PROJECT_ROOT / "models")

    samples = [
        {
            "label": "Young Affluent High-Spender",
            "inputs": {
                "Customer_Age": 32,
                "Income": 82000,
                "Total_Children": 0,
                "Total_Spending": 1600,
                "Total_Purchases": 21,
            },
            "expected_name": "Young Affluent High-Spenders",
        },
        {
            "label": "Senior High-Income Loyalist",
            "inputs": {
                "Customer_Age": 62,
                "Income": 78000,
                "Total_Children": 0,
                "Total_Spending": 1450,
                "Total_Purchases": 20,
            },
            "expected_name": "Senior High-Income Loyalists",
        },
        {
            "label": "Frequent Deal-Seeking Family",
            "inputs": {
                "Customer_Age": 47,
                "Income": 64000,
                "Total_Children": 1,
                "Total_Spending": 920,
                "Total_Purchases": 19,
            },
            "expected_name": "Frequent Deal-Seeking Families",
        },
        {
            "label": "Budget-Conscious Large Family",
            "inputs": {
                "Customer_Age": 49,
                "Income": 40000,
                "Total_Children": 2,
                "Total_Spending": 120,
                "Total_Purchases": 6,
            },
            "expected_name": "Budget-Conscious Large Families",
        },
        {
            "label": "Young Low-Income Browser",
            "inputs": {
                "Customer_Age": 33,
                "Income": 28000,
                "Total_Children": 1,
                "Total_Spending": 95,
                "Total_Purchases": 5,
            },
            "expected_name": "Young Low-Income Browsers",
        },
    ]

    for s in samples:
        pred_a = predict_customer_segment(s["inputs"], artifacts)
        # Reordered dict keys must produce identical output
        reversed_inputs = dict(reversed(list(s["inputs"].items())))
        pred_b = predict_customer_segment(reversed_inputs, artifacts)
        assert pred_a["cluster_id"] == pred_b["cluster_id"], "Key order affected prediction!"
        assert pred_a["pca1"] == pred_b["pca1"] and pred_a["pca2"] == pred_b["pca2"]
        assert pred_a["segment_name"] == s["expected_name"], (
            f"{s['label']} mapped to {pred_a['segment_name']} instead of {s['expected_name']}"
        )
        print(
            f"[PASS] {s['label']} -> C{pred_a['cluster_id']} ({pred_a['segment_name']}) "
            f"| PCA=({pred_a['pca1']:.2f}, {pred_a['pca2']:.2f})"
        )


def test_training_consistency_on_dataset() -> None:
    artifacts = load_artifacts(PROJECT_ROOT / "models")
    df = pd.read_csv(PROJECT_ROOT / "dataset" / "clustered_customers.csv")
    X = df[artifacts["feature_list"]]
    X_scaled = artifacts["scaler"].transform(X)
    preds = artifacts["kmeans"].predict(X_scaled)
    assert (preds == df["Cluster"].values).all(), "Saved clustered dataset differs from model predictions!"
    print(f"[PASS] Verified 100% prediction consistency across all {len(df)} dataset rows.")


def test_streamlit_app_renders_cleanly() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit raised exception: {at.exception}"
    assert len(at.title) >= 1 and "Customer Segmentation" in at.title[0].value
    assert len(at.metric) == 4

    # Simulate changing customer inputs and clicking Predict button
    at.slider[0].set_value(32)           # Age = 32
    at.number_input[0].set_value(85000)  # Income = 85,000
    at.number_input[1].set_value(0)      # Kidhome = 0
    at.number_input[2].set_value(0)      # Teenhome = 0
    at.number_input[3].set_value(900)    # Wines = 900
    at.number_input[4].set_value(600)    # Meat = 600
    at.button[0].click().run()
    assert not at.exception, f"Streamlit raised exception after submit: {at.exception}"
    assert len(at.success) == 1
    assert "Young Affluent High-Spenders" in at.success[0].value
    print("[PASS] Streamlit AppTest form submission verified with 0 warnings/exceptions.")


if __name__ == "__main__":
    test_artifacts_and_feature_order()
    test_diverse_customer_predictions()
    test_training_consistency_on_dataset()
    test_streamlit_app_renders_cleanly()
    print("\nAll verification checks passed!")
