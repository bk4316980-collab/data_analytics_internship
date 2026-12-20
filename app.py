"""Interactive Streamlit Dashboard for Customer Segmentation Using Machine Learning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation_pipeline import load_artifacts, predict_customer_segment

MODELS_DIR = PROJECT_ROOT / "models"
DATASET_PATH = PROJECT_ROOT / "dataset" / "clustered_customers.csv"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
VIS_DIR = PROJECT_ROOT / "visualizations"

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_model_artifacts():
    return load_artifacts(MODELS_DIR)


@st.cache_data
def get_clustered_data() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


@st.cache_data
def get_metadata() -> dict:
    with open(METADATA_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def plot_pca_with_customer(
    df_clustered: pd.DataFrame,
    artifacts: dict,
    metadata: dict,
    prediction: dict | None = None,
) -> plt.Figure:
    """Plot 2D PCA clusters and overlay the predicted customer point."""
    profiles = artifacts["profiles"]
    pca_var = metadata["pca_explained_variance_ratio"]
    centroids = np.array(metadata["centroids_pca"])

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    palette = sns.color_palette("tab10", len(profiles))

    for cid in sorted(profiles.keys()):
        subset = df_clustered[df_clustered["Cluster"] == cid]
        ax.scatter(
            subset["PCA1"],
            subset["PCA2"],
            s=28,
            alpha=0.55,
            color=palette[cid],
            label=f"C{cid}: {profiles[cid]['name']} ({len(subset)})",
        )

    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        s=190,
        c="#111827",
        marker="X",
        label="Cluster Centroids",
        zorder=9,
    )

    if prediction is not None:
        ax.scatter(
            [prediction["pca1"]],
            [prediction["pca2"]],
            s=360,
            c="#EF4444",
            edgecolors="#FFFFFF",
            linewidth=2.0,
            marker="*",
            label=f"Predicted Customer -> C{prediction['cluster_id']}",
            zorder=12,
        )

    ax.set_title(
        f"2D PCA Customer Map ({pca_var[0]*100 + pca_var[1]*100:.2f}% Variance Explained)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(f"PC1 ({pca_var[0]*100:.2f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca_var[1]*100:.2f}% Variance)")
    ax.legend(loc="best", fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


def plot_customer_vs_cluster(
    customer_features: dict[str, float],
    cluster_stats: dict[str, float],
    segment_name: str,
) -> plt.Figure:
    """Compare the entered customer against their predicted segment averages."""
    metrics = [
        ("Age", "Customer_Age", "Mean_Age"),
        ("Income ($K)", "Income", "Mean_Income"),
        ("Children", "Total_Children", "Mean_Children"),
        ("Spending ($)", "Total_Spending", "Mean_Spending"),
        ("Purchases", "Total_Purchases", "Mean_Purchases"),
    ]
    labels = [m[0] for m in metrics]
    cust_vals = [
        customer_features["Customer_Age"],
        customer_features["Income"] / 1000.0,
        customer_features["Total_Children"],
        customer_features["Total_Spending"],
        customer_features["Total_Purchases"],
    ]
    seg_vals = [
        cluster_stats["Mean_Age"],
        cluster_stats["Mean_Income"] / 1000.0,
        cluster_stats["Mean_Children"],
        cluster_stats["Mean_Spending"],
        cluster_stats["Mean_Purchases"],
    ]

    # Normalize each bar relative to max(cust, seg) for clean side-by-side comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(labels))
    width = 0.36
    max_pair = [max(c, s, 1e-6) for c, s in zip(cust_vals, seg_vals)]
    cust_norm = [c / m * 100 for c, m in zip(cust_vals, max_pair)]
    seg_norm = [s / m * 100 for s, m in zip(seg_vals, max_pair)]

    bars1 = ax.bar(x - width / 2, cust_norm, width, label="Entered Customer", color="#2563EB")
    bars2 = ax.bar(x + width / 2, seg_norm, width, label=f"{segment_name} Avg", color="#10B981")

    for bar, raw_val in zip(bars1, cust_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{raw_val:,.1f}", ha="center", fontsize=8)
    for bar, raw_val in zip(bars2, seg_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{raw_val:,.1f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Relative Scale (% of Pair Max)")
    ax.set_title("Customer Profile vs. Predicted Segment Average", fontsize=12, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return fig


def main() -> None:
    artifacts = get_model_artifacts()
    df_clustered = get_clustered_data()
    metadata = get_metadata()
    profiles = artifacts["profiles"]

    st.title("🎯 Customer Segmentation Dashboard")
    st.caption(
        "K-Means Clustering & PCA Analytics on the Kaggle Customer Personality Analysis Dataset "
        f"({len(df_clustered):,} cleaned customer profiles • {len(profiles)} segments)"
    )

    # Top KPI summary strip
    k6_metrics = next(m for m in metadata["cluster_metrics"] if m["k"] == metadata["optimal_k"])
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Customers Analyzed", f"{len(df_clustered):,}")
    kpi2.metric("Optimal Clusters (k)", f"{metadata['optimal_k']}")
    kpi3.metric("Silhouette Score", f"{k6_metrics['Silhouette_Score']:.4f}")
    kpi4.metric("2D PCA Variance", f"{metadata['pca_total_variance_pct']:.2f}%")

    # Sidebar: Customer Information Input Form
    with st.sidebar:
        st.header("🧾 Customer Input Form")
        with st.form("customer_prediction_form"):
            st.subheader("1. Customer Profile")
            customer_label = st.text_input("Customer Name / ID", value="Sample Customer")
            education = st.selectbox(
                "Education Level",
                ["Graduation", "PhD", "Master", "2n Cycle", "Basic"],
                index=0,
            )
            marital_status = st.selectbox(
                "Marital Status",
                ["Married", "Together", "Single", "Divorced", "Widow"],
                index=0,
            )

            st.subheader("2. Demographics & Income")
            age = st.slider("Customer Age (Years)", min_value=18, max_value=80, value=45)
            income = st.number_input(
                "Annual Income ($)",
                min_value=1500,
                max_value=120000,
                value=62000,
                step=500,
            )

            st.subheader("3. Family Information")
            col_k, col_t = st.columns(2)
            kidhome = col_k.number_input("Kids at Home", min_value=0, max_value=5, value=1)
            teenhome = col_t.number_input("Teens at Home", min_value=0, max_value=5, value=0)
            total_children = int(kidhome + teenhome)

            st.subheader("4. 2-Year Spending ($)")
            c1, c2 = st.columns(2)
            mnt_wines = c1.number_input("Wines ($)", min_value=0, max_value=2000, value=420, step=10)
            mnt_meat = c2.number_input("Meat ($)", min_value=0, max_value=2000, value=250, step=10)
            mnt_fruits = c1.number_input("Fruits ($)", min_value=0, max_value=500, value=40, step=5)
            mnt_fish = c2.number_input("Fish ($)", min_value=0, max_value=500, value=55, step=5)
            mnt_sweet = c1.number_input("Sweets ($)", min_value=0, max_value=500, value=35, step=5)
            mnt_gold = c2.number_input("Gold ($)", min_value=0, max_value=500, value=60, step=5)
            total_spending = int(
                mnt_wines + mnt_meat + mnt_fruits + mnt_fish + mnt_sweet + mnt_gold
            )

            st.subheader("5. Purchase Behaviour & Tenure")
            p1, p2, p3 = st.columns(3)
            web_purchases = p1.number_input("Web", min_value=0, max_value=30, value=6)
            catalog_purchases = p2.number_input("Catalog", min_value=0, max_value=30, value=4)
            store_purchases = p3.number_input("Store", min_value=0, max_value=30, value=8)
            total_purchases = int(web_purchases + catalog_purchases + store_purchases)
            deals_purchases = st.number_input("Deal Purchases", min_value=0, max_value=20, value=3)
            customer_tenure = st.slider(
                "Customer Tenure (Days Enrolled)", min_value=1, max_value=750, value=365
            )

            submitted = st.form_submit_button(
                "🔮 Predict Customer Segment", width="stretch"
            )

        st.info(
            f"**Computed Inputs:** Children = `{total_children}` | "
            f"Total Spending = `${total_spending:,}` | Total Purchases = `{total_purchases}`"
        )

    # Always compute prediction (initializes on load + updates on button click)
    customer_payload = {
        "Customer_Age": age,
        "Income": income,
        "Total_Children": total_children,
        "Total_Spending": total_spending,
        "Total_Purchases": total_purchases,
    }
    prediction = predict_customer_segment(customer_payload, artifacts)

    if submitted:
        st.success(
            f"Prediction complete for **{customer_label}**: "
            f"**Cluster {prediction['cluster_id']} — {prediction['segment_name']}**"
        )

    tab_predict, tab_overview, tab_eda = st.tabs(
        ["🔮 Segment Prediction", "📊 Overall Segment Distribution", "📈 EDA & Clustering Metrics"]
    )

    with tab_predict:
        col_left, col_right = st.columns([1.15, 1.35])

        with col_left:
            st.subheader("Predicted Customer Segment")
            st.markdown(
                f"### Cluster {prediction['cluster_id']}: {prediction['segment_name']}\n"
                f"**Category Tag:** `{prediction['segment_tag']}`  \n"
                f"**Customer:** {customer_label} ({education}, {marital_status}, "
                f"{customer_tenure} days tenure)"
            )
            st.write(prediction["description"])

            st.subheader("💡 Business Recommendations")
            for rec in prediction["recommendations"]:
                st.markdown(f"- {rec}")

            seg_tenure = prediction["profile_stats"]["Mean_Tenure"]
            if customer_tenure < 180:
                st.markdown(
                    f"- **Tenure Note ({customer_tenure}d vs segment avg {seg_tenure:.0f}d):** "
                    "Relatively new customer — prioritize welcome onboarding and second-order incentives."
                )
            elif customer_tenure > 450:
                st.markdown(
                    f"- **Tenure Note ({customer_tenure}d vs segment avg {seg_tenure:.0f}d):** "
                    "Long-tenured customer — include loyalty milestone rewards and retention perks."
                )

            if deals_purchases >= 4:
                st.markdown(
                    "- **Deal Affinity:** Above-average deal usage — respond well to time-limited bundle promos."
                )

        with col_right:
            st.subheader("📍 Position in 2D PCA Cluster Map")
            fig_pca = plot_pca_with_customer(df_clustered, artifacts, metadata, prediction)
            st.pyplot(fig_pca)
            plt.close(fig_pca)

        st.divider()
        st.subheader("⚖️ Entered Customer vs. Segment Average")
        fig_comp = plot_customer_vs_cluster(
            prediction["input_features"],
            prediction["profile_stats"],
            prediction["segment_name"],
        )
        st.pyplot(fig_comp)
        plt.close(fig_comp)

    with tab_overview:
        st.subheader("Overall Customer Segment Distribution")
        dist_rows = []
        for cid, prof in sorted(profiles.items()):
            s = prof["stats"]
            dist_rows.append(
                {
                    "Cluster": cid,
                    "Segment Name": prof["name"],
                    "Customers": int(s["Count"]),
                    "Share (%)": round(s["Share_Pct"], 1),
                    "Avg Age": round(s["Mean_Age"], 1),
                    "Avg Income ($)": round(s["Mean_Income"], 0),
                    "Avg Children": round(s["Mean_Children"], 2),
                    "Avg Spending ($)": round(s["Mean_Spending"], 0),
                    "Avg Purchases": round(s["Mean_Purchases"], 1),
                    "Avg Tenure (Days)": round(s["Mean_Tenure"], 0),
                }
            )
        dist_df = pd.DataFrame(dist_rows)
        st.dataframe(dist_df, width="stretch", hide_index=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            fig_bar, ax_bar = plt.subplots(figsize=(7.5, 4.5))
            sns.barplot(
                data=dist_df,
                x="Share (%)",
                y="Segment Name",
                hue="Segment Name",
                palette="Set2",
                legend=False,
                ax=ax_bar,
            )
            ax_bar.set_title("Customer Share by Segment (%)", fontweight="bold")
            for i, v in enumerate(dist_df["Share (%)"]):
                ax_bar.text(v + 0.3, i, f"{v:.1f}%", va="center", fontweight="bold")
            fig_bar.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

        with c_chart2:
            fig_sc, ax_sc = plt.subplots(figsize=(7.5, 4.5))
            sns.scatterplot(
                data=df_clustered,
                x="Income",
                y="Total_Spending",
                hue="Segment_Name",
                palette="tab10",
                alpha=0.65,
                s=32,
                ax=ax_sc,
            )
            ax_sc.set_title("Income vs. Total Spending by Segment", fontweight="bold")
            ax_sc.set_xlabel("Annual Income ($)")
            ax_sc.set_ylabel("Total 2-Year Spending ($)")
            ax_sc.legend(fontsize=7.5, loc="upper left")
            fig_sc.tight_layout()
            st.pyplot(fig_sc)
            plt.close(fig_sc)

    with tab_eda:
        st.subheader("K-Means Evaluation & Exploratory Analysis Charts")
        metrics_df = pd.DataFrame(metadata["cluster_metrics"])
        st.markdown("**Cluster Evaluation Metrics (`k = 2..10`)**")
        st.dataframe(metrics_df, width="stretch", hide_index=True)

        chart_options = {
            "Elbow Method & Silhouette Score": "08_elbow_and_silhouette.png",
            "Cluster Profiles Comparison": "09_cluster_profiles_comparison.png",
            "2D PCA Cluster Map": "10_pca_2d_clusters.png",
            "Correlation Heatmap": "06_correlation_heatmap.png",
            "Customer Purchase Pattern Analysis": "07_purchase_pattern_analysis.png",
            "Age Distribution": "01_age_distribution.png",
            "Income Distribution": "02_income_distribution.png",
            "Spending Behaviour Box Plots": "03_spending_behaviour_boxplot.png",
            "Education & Income Analysis": "04_education_income_analysis.png",
            "Marital Status Analysis": "05_marital_status_analysis.png",
        }
        chosen_chart = st.selectbox("Select Visualization", list(chart_options.keys()))
        img_path = VIS_DIR / chart_options[chosen_chart]
        if img_path.exists():
            st.image(str(img_path), width="stretch")


if __name__ == "__main__":
    main()
