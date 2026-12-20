"""End-to-end training script for the Customer Segmentation project.

Runs data cleaning, feature engineering, EDA plot export, K-Means training,
cluster profiling, PCA visualization, and Joblib model export.
"""

from __future__ import annotations

from pathlib import Path

from src.segmentation_pipeline import OPTIMAL_K, train_and_export_artifacts
from src.visualizations import generate_eda_plots, generate_ml_and_cluster_plots


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_csv = project_root / "dataset" / "marketing_campaign.csv"
    vis_dir = project_root / "visualizations"

    results = train_and_export_artifacts(
        raw_csv_path=raw_csv,
        project_root=project_root,
        n_clusters=OPTIMAL_K,
    )

    eda_paths = generate_eda_plots(results["featured_df"], vis_dir)
    centroids_pca = results["pca"].transform(results["kmeans"].cluster_centers_)
    ml_paths = generate_ml_and_cluster_plots(
        df_clustered=results["featured_df"],
        metrics_df=results["metrics_df"],
        profiles=results["profiles"],
        kmeans_centers_pca=centroids_pca,
        pca_variance=results["pca_variance"],
        out_dir=vis_dir,
        optimal_k=OPTIMAL_K,
    )

    print("=== CLEANING AUDIT ===")
    for k, v in results["audit"].items():
        print(f"  {k}: {v}")

    print("\n=== CLUSTER EVALUATION METRICS (k=2..10) ===")
    print(results["metrics_df"].to_string(index=False))

    print(f"\n=== PCA VARIANCE EXPLAINED: {results['pca_variance'].sum() * 100:.2f}% ===")

    print("\n=== CLUSTER SEGMENT PROFILES (k=6) ===")
    for cid, prof in sorted(results["profiles"].items()):
        s = prof["stats"]
        print(
            f"  Cluster {cid} | {prof['name']} ({int(s['Count'])} customers, {s['Share_Pct']:.1f}%) | "
            f"Age={s['Mean_Age']:.1f}, Income=${s['Mean_Income']:,.0f}, Kids={s['Mean_Children']:.2f}, "
            f"Spend=${s['Mean_Spending']:,.0f}, Purchases={s['Mean_Purchases']:.1f}, Tenure={s['Mean_Tenure']:.0f}d"
        )

    print(f"\nSaved {len(eda_paths) + len(ml_paths)} visualizations to {vis_dir}")
    print(f"Saved Joblib models to {project_root / 'models'}")


if __name__ == "__main__":
    main()
