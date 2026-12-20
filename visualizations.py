"""Generate and save all EDA, ML evaluation, cluster analysis, and PCA plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.segmentation_pipeline import CHANNEL_COLUMNS, SPENDING_COLUMNS

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = sns.color_palette("Set2", 6)


def _save(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    path = out_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_eda_plots(df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Generate and save all 7 Phase 5 Exploratory Data Analysis charts."""
    vis_dir = Path(out_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Age distribution histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["Customer_Age"], bins=24, kde=True, color="#2563EB", ax=ax)
    mean_age = df["Customer_Age"].mean()
    med_age = df["Customer_Age"].median()
    ax.axvline(mean_age, color="#DC2626", linestyle="--", linewidth=2, label=f"Mean: {mean_age:.1f}")
    ax.axvline(med_age, color="#059669", linestyle="-.", linewidth=2, label=f"Median: {med_age:.1f}")
    ax.set_title("Customer Age Distribution (Snapshot Year 2014)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Customer Age (Years)")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    saved.append(_save(fig, vis_dir, "01_age_distribution.png"))

    # 2. Income distribution histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["Income"], bins=30, kde=True, color="#0D9488", ax=ax)
    mean_inc = df["Income"].mean()
    med_inc = df["Income"].median()
    ax.axvline(mean_inc, color="#DC2626", linestyle="--", linewidth=2, label=f"Mean: ${mean_inc:,.0f}")
    ax.axvline(med_inc, color="#7C3AED", linestyle="-.", linewidth=2, label=f"Median: ${med_inc:,.0f}")
    ax.set_title("Customer Annual Income Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Annual Income ($)")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    saved.append(_save(fig, vis_dir, "02_income_distribution.png"))

    # 3. Spending behaviour box plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    spend_melted = df[SPENDING_COLUMNS].melt(var_name="Category", value_name="Amount")
    spend_melted["Category"] = spend_melted["Category"].str.replace("Mnt", "").str.replace("Products", "").str.replace("Prods", "")
    sns.boxplot(data=spend_melted, x="Category", y="Amount", palette="viridis", ax=axes[0], hue="Category", legend=False)
    axes[0].set_title("Spending Distribution by Product Category", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Product Category")
    axes[0].set_ylabel("2-Year Spending ($)")

    sns.boxplot(y=df["Total_Spending"], color="#F59E0B", ax=axes[1])
    axes[1].set_title("Total Customer Spending", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Total 2-Year Spending ($)")
    saved.append(_save(fig, vis_dir, "03_spending_behaviour_boxplot.png"))

    # 4. Education and income analysis
    order_edu = df.groupby("Education")["Income"].median().sort_values(ascending=False).index
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.boxplot(data=df, x="Education", y="Income", order=order_edu, hue="Education", palette="Blues_d", legend=False, ax=axes[0])
    axes[0].set_title("Income Distribution by Education Level", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Education")
    axes[0].set_ylabel("Annual Income ($)")

    edu_spend = df.groupby("Education")["Total_Spending"].mean().reindex(order_edu).reset_index()
    sns.barplot(data=edu_spend, x="Education", y="Total_Spending", hue="Education", palette="crest", legend=False, ax=axes[1])
    for i, val in enumerate(edu_spend["Total_Spending"]):
        axes[1].text(i, val + 15, f"${val:,.0f}", ha="center", fontweight="bold", fontsize=9)
    axes[1].set_title("Average Total Spending by Education Level", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Education")
    axes[1].set_ylabel("Mean Total Spending ($)")
    saved.append(_save(fig, vis_dir, "04_education_income_analysis.png"))

    # 5. Marital status analysis
    order_mar = df["Marital_Status"].value_counts().index
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.countplot(data=df, x="Marital_Status", order=order_mar, hue="Marital_Status", palette="Set2", legend=False, ax=axes[0])
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=9)
    axes[0].set_title("Customer Count by Marital Status", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Marital Status")
    axes[0].set_ylabel("Count")

    mar_stats = df.groupby("Marital_Status")[["Income", "Total_Spending"]].mean().reindex(order_mar).reset_index()
    sns.barplot(data=mar_stats, x="Marital_Status", y="Total_Spending", hue="Marital_Status", palette="Set2", legend=False, ax=axes[1])
    for i, val in enumerate(mar_stats["Total_Spending"]):
        axes[1].text(i, val + 15, f"${val:,.0f}", ha="center", fontweight="bold", fontsize=9)
    axes[1].set_title("Average Total Spending by Marital Status", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Marital Status")
    axes[1].set_ylabel("Mean Total Spending ($)")
    saved.append(_save(fig, vis_dir, "05_marital_status_analysis.png"))

    # 6. Correlation heatmap
    corr_cols = [
        "Customer_Age",
        "Income",
        "Total_Children",
        "Total_Spending",
        "Total_Purchases",
        "Customer_Tenure",
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "NumWebVisitsMonth",
        "Recency",
    ]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Engineered & Behavioral Features", fontsize=14, fontweight="bold")
    saved.append(_save(fig, vis_dir, "06_correlation_heatmap.png"))

    # 7. Customer purchase pattern analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    channel_means = df[["NumStorePurchases", "NumWebPurchases", "NumCatalogPurchases", "NumDealsPurchases"]].mean()
    channel_labels = ["In-Store", "Web", "Catalog", "Deals"]
    sns.barplot(x=channel_labels, y=channel_means.values, hue=channel_labels, palette="mako", legend=False, ax=axes[0])
    for i, val in enumerate(channel_means.values):
        axes[0].text(i, val + 0.12, f"{val:.2f}", ha="center", fontweight="bold")
    axes[0].set_title("Average Purchases per Customer by Channel", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Mean Number of Purchases")

    cat_means = df[SPENDING_COLUMNS].mean().sort_values(ascending=False)
    cat_labels = [c.replace("Mnt", "").replace("Products", "").replace("Prods", "") for c in cat_means.index]
    sns.barplot(x=cat_labels, y=cat_means.values, hue=cat_labels, palette="rocket", legend=False, ax=axes[1])
    for i, val in enumerate(cat_means.values):
        axes[1].text(i, val + 6, f"${val:,.0f}", ha="center", fontweight="bold")
    axes[1].set_title("Average 2-Year Spend by Product Category", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Mean Spend ($)")
    saved.append(_save(fig, vis_dir, "07_purchase_pattern_analysis.png"))

    return saved


def generate_ml_and_cluster_plots(
    df_clustered: pd.DataFrame,
    metrics_df: pd.DataFrame,
    profiles: dict[int, dict[str, Any]],
    kmeans_centers_pca: np.ndarray,
    pca_variance: np.ndarray,
    out_dir: str | Path,
    optimal_k: int = 6,
) -> list[Path]:
    """Generate Elbow/Silhouette plot, Cluster comparison plot, and 2D PCA plot."""
    vis_dir = Path(out_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 8. Elbow Method & Silhouette Score
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    axes[0].plot(metrics_df["k"], metrics_df["Inertia"], marker="o", linewidth=2.5, color="#2563EB")
    opt_inertia = metrics_df.loc[metrics_df["k"] == optimal_k, "Inertia"].iloc[0]
    axes[0].scatter([optimal_k], [opt_inertia], color="#DC2626", s=130, zorder=5, label=f"Selected k={optimal_k}")
    axes[0].axvline(optimal_k, color="#DC2626", linestyle="--", alpha=0.6)
    axes[0].set_title("Elbow Method (Within-Cluster Inertia)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_xticks(metrics_df["k"])
    axes[0].legend()

    axes[1].plot(metrics_df["k"], metrics_df["Silhouette_Score"], marker="s", linewidth=2.5, color="#059669")
    opt_sil = metrics_df.loc[metrics_df["k"] == optimal_k, "Silhouette_Score"].iloc[0]
    axes[1].scatter([optimal_k], [opt_sil], color="#DC2626", s=130, zorder=5, label=f"k={optimal_k} (Sil={opt_sil:.4f})")
    axes[1].axvline(optimal_k, color="#DC2626", linestyle="--", alpha=0.6)
    axes[1].set_title("Silhouette Score Comparison Across k", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(metrics_df["k"])
    axes[1].legend()
    saved.append(_save(fig, vis_dir, "08_elbow_and_silhouette.png"))

    # 9. Cluster profiles comparison
    summary_rows = []
    for cid, prof in sorted(profiles.items()):
        s = prof["stats"]
        summary_rows.append(
            {
                "Cluster": f"C{cid}: {prof['name']}",
                "Short": f"C{cid}",
                "Mean_Income": s["Mean_Income"],
                "Mean_Spending": s["Mean_Spending"],
                "Mean_Purchases": s["Mean_Purchases"],
                "Mean_Children": s["Mean_Children"],
                "Mean_Age": s["Mean_Age"],
                "Share_Pct": s["Share_Pct"],
            }
        )
    prof_df = pd.DataFrame(summary_rows)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    sns.barplot(data=prof_df, x="Short", y="Mean_Income", hue="Short", palette="Set2", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Average Annual Income by Cluster", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Cluster")
    axes[0, 0].set_ylabel("Income ($)")
    for i, v in enumerate(prof_df["Mean_Income"]):
        axes[0, 0].text(i, v + 1200, f"${v:,.0f}", ha="center", fontsize=9, fontweight="bold")

    sns.barplot(data=prof_df, x="Short", y="Mean_Spending", hue="Short", palette="Set2", legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("Average 2-Year Spending by Cluster", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Cluster")
    axes[0, 1].set_ylabel("Total Spending ($)")
    for i, v in enumerate(prof_df["Mean_Spending"]):
        axes[0, 1].text(i, v + 25, f"${v:,.0f}", ha="center", fontsize=9, fontweight="bold")

    sns.barplot(data=prof_df, x="Short", y="Mean_Purchases", hue="Short", palette="Set2", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Average Total Purchases by Cluster", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Cluster")
    axes[1, 0].set_ylabel("Total Purchases")
    for i, v in enumerate(prof_df["Mean_Purchases"]):
        axes[1, 0].text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")

    sns.barplot(data=prof_df, x="Short", y="Share_Pct", hue="Short", palette="Set2", legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Customer Segment Distribution (%)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Cluster")
    axes[1, 1].set_ylabel("Share of Customers (%)")
    for i, v in enumerate(prof_df["Share_Pct"]):
        axes[1, 1].text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    legend_lines = [f"C{cid}: {prof['name']}" for cid, prof in sorted(profiles.items())]
    fig.suptitle(
        "Customer Segment Profiles (k=6) | " + "  •  ".join(legend_lines[:3]) + "\n" + "  •  ".join(legend_lines[3:]),
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    saved.append(_save(fig, vis_dir, "09_cluster_profiles_comparison.png"))

    # 10. 2D PCA Cluster Scatter Plot
    fig, ax = plt.subplots(figsize=(11, 7))
    color_list = sns.color_palette("tab10", len(profiles))
    for cid in sorted(profiles.keys()):
        subset = df_clustered[df_clustered["Cluster"] == cid]
        ax.scatter(
            subset["PCA1"],
            subset["PCA2"],
            s=36,
            alpha=0.72,
            color=color_list[cid],
            label=f"Cluster {cid}: {profiles[cid]['name']} (n={len(subset)})",
            edgecolors="white",
            linewidth=0.4,
        )

    ax.scatter(
        kmeans_centers_pca[:, 0],
        kmeans_centers_pca[:, 1],
        s=260,
        c="#111827",
        marker="*",
        label="Cluster Centroids",
        zorder=10,
    )
    for cid, (cx, cy) in enumerate(kmeans_centers_pca):
        ax.annotate(
            f"C{cid}",
            (cx, cy),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=10,
            fontweight="bold",
            color="#111827",
        )

    pc1_pct = pca_variance[0] * 100
    pc2_pct = pca_variance[1] * 100
    ax.set_title(
        f"2D PCA Visualization of Customer Segments (Total Variance Explained: {pc1_pct + pc2_pct:.2f}%)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel(f"Principal Component 1 ({pc1_pct:.2f}% Variance)")
    ax.set_ylabel(f"Principal Component 2 ({pc2_pct:.2f}% Variance)")
    ax.legend(loc="best", frameon=True, fontsize=9)
    saved.append(_save(fig, vis_dir, "10_pca_2d_clusters.png"))

    return saved
