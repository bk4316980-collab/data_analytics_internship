"""Core data cleaning, feature engineering, clustering, and prediction utilities.

This module serves as the single source of truth for preprocessing, feature
engineering, model training, artifact export, and live inference so that the
training script, Jupyter notebook, tests, and Streamlit dashboard stay 100%
consistent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SPENDING_COLUMNS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]

CHANNEL_COLUMNS = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
]

MODEL_FEATURES = [
    "Customer_Age",
    "Income",
    "Total_Children",
    "Total_Spending",
    "Total_Purchases",
]

REFERENCE_YEAR = 2014
MIN_VALID_BIRTH_YEAR = 1920
RANDOM_STATE = 42
OPTIMAL_K = 6


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the tab-separated Kaggle marketing campaign dataset."""
    return pd.read_csv(csv_path, sep="\t")


def clean_customer_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean missing values, duplicate profiles, invalid ages, and extreme outliers.

    Returns the cleaned DataFrame along with an audit log dictionary tracking
    every cleaning step for transparent reporting.
    """
    audit: dict[str, Any] = {"raw_rows": int(len(df)), "raw_cols": int(df.shape[1])}
    cleaned = df.copy()

    # 1. Missing values (Income has 24 nulls in raw dataset)
    missing_income = int(cleaned["Income"].isna().sum())
    cleaned = cleaned.dropna(subset=["Income"]).copy()
    audit["dropped_missing_income"] = missing_income

    # 2. Duplicate records ignoring synthetic ID column
    feature_cols_no_id = [col for col in cleaned.columns if col != "ID"]
    duplicate_profiles = int(cleaned.duplicated(subset=feature_cols_no_id).sum())
    cleaned = cleaned.drop_duplicates(subset=feature_cols_no_id, keep="first").copy()
    audit["dropped_duplicate_profiles"] = duplicate_profiles

    # 3. Invalid birth years (e.g., 1893, 1899, 1900 -> age > 110 in 2014)
    invalid_birth_rows = int((cleaned["Year_Birth"] < MIN_VALID_BIRTH_YEAR).sum())
    cleaned = cleaned[cleaned["Year_Birth"] >= MIN_VALID_BIRTH_YEAR].copy()
    audit["dropped_invalid_birth_year"] = invalid_birth_rows

    # 4. Extreme Income outliers via 1.5 * IQR upper fence (removes 666,666 & extreme spikes)
    q1 = float(cleaned["Income"].quantile(0.25))
    q3 = float(cleaned["Income"].quantile(0.75))
    iqr = q3 - q1
    income_upper_fence = q3 + 1.5 * iqr
    income_outliers = int((cleaned["Income"] > income_upper_fence).sum())
    cleaned = cleaned[cleaned["Income"] <= income_upper_fence].copy()
    audit["income_q1"] = round(q1, 2)
    audit["income_q3"] = round(q3, 2)
    audit["income_upper_fence"] = round(income_upper_fence, 2)
    audit["dropped_income_outliers"] = income_outliers

    # 5. Standardize inconsistent Marital_Status labels
    cleaned["Marital_Status"] = cleaned["Marital_Status"].replace(
        {"Alone": "Single", "Absurd": "Other", "YOLO": "Other"}
    )

    # 6. Drop constant zero-variance columns if present
    constant_cols = [c for c in ["Z_CostContact", "Z_Revenue"] if c in cleaned.columns]
    if constant_cols:
        cleaned = cleaned.drop(columns=constant_cols)
    audit["dropped_constant_cols"] = constant_cols
    audit["cleaned_rows"] = int(len(cleaned))
    audit["cleaned_cols"] = int(cleaned.shape[1])

    return cleaned.reset_index(drop=True), audit


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create demographic, spending, tenure, and purchase-behavior features."""
    featured = df.copy()
    featured["Dt_Customer"] = pd.to_datetime(featured["Dt_Customer"], format="%d-%m-%Y")
    reference_date = featured["Dt_Customer"].max() + pd.Timedelta(days=1)

    featured["Customer_Age"] = REFERENCE_YEAR - featured["Year_Birth"]
    featured["Total_Children"] = featured["Kidhome"] + featured["Teenhome"]
    featured["Total_Spending"] = featured[SPENDING_COLUMNS].sum(axis=1)
    featured["Customer_Tenure"] = (reference_date - featured["Dt_Customer"]).dt.days
    featured["Customer_Tenure_Months"] = (featured["Customer_Tenure"] / 30.44).round(1)

    featured["Total_Purchases"] = featured[CHANNEL_COLUMNS].sum(axis=1)
    total_with_deals = featured["Total_Purchases"] + featured["NumDealsPurchases"]
    featured["Deal_Purchase_Ratio"] = np.where(
        total_with_deals > 0, featured["NumDealsPurchases"] / total_with_deals, 0.0
    ).round(3)
    featured["Avg_Spend_Per_Purchase"] = np.where(
        featured["Total_Purchases"] > 0,
        featured["Total_Spending"] / featured["Total_Purchases"],
        0.0,
    ).round(2)

    channel_map = {
        "NumWebPurchases": "Web",
        "NumCatalogPurchases": "Catalog",
        "NumStorePurchases": "Store",
    }
    featured["Preferred_Channel"] = (
        featured[CHANNEL_COLUMNS].idxmax(axis=1).map(channel_map)
    )
    featured["Relationship_Status"] = featured["Marital_Status"].apply(
        lambda s: "Partner" if s in {"Married", "Together"} else "Single"
    )
    featured["Education_Level"] = featured["Education"].replace(
        {"2n Cycle": "Master", "Basic": "Basic"}
    )

    return featured


def evaluate_cluster_counts(
    scaled_features: np.ndarray, k_range: range = range(2, 11)
) -> pd.DataFrame:
    """Compute Inertia, Silhouette, Davies-Bouldin, and Calinski-Harabasz scores."""
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=25)
        labels = model.fit_predict(scaled_features)
        rows.append(
            {
                "k": int(k),
                "Inertia": round(float(model.inertia_), 2),
                "Silhouette_Score": round(float(silhouette_score(scaled_features, labels)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(scaled_features, labels)), 4),
                "Calinski_Harabasz": round(
                    float(calinski_harabasz_score(scaled_features, labels)), 2
                ),
            }
        )
    return pd.DataFrame(rows)


def assign_segment_metadata(df_clustered: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Derive data-driven segment names, descriptions, and recommendations from actual cluster stats."""
    stats = (
        df_clustered.groupby("Cluster")
        .agg(
            Count=("Cluster", "size"),
            Mean_Age=("Customer_Age", "mean"),
            Mean_Income=("Income", "mean"),
            Mean_Children=("Total_Children", "mean"),
            Mean_Spending=("Total_Spending", "mean"),
            Mean_Purchases=("Total_Purchases", "mean"),
            Mean_Tenure=("Customer_Tenure", "mean"),
            Mean_Deals=("NumDealsPurchases", "mean"),
            Mean_Web=("NumWebPurchases", "mean"),
            Mean_Catalog=("NumCatalogPurchases", "mean"),
            Mean_Store=("NumStorePurchases", "mean"),
            Mean_WebVisits=("NumWebVisitsMonth", "mean"),
            Mean_Wines=("MntWines", "mean"),
            Mean_Meat=("MntMeatProducts", "mean"),
            Mean_Recency=("Recency", "mean"),
        )
        .round(2)
    )
    stats["Share_Pct"] = (stats["Count"] / len(df_clustered) * 100).round(2)

    profiles: dict[int, dict[str, Any]] = {}
    used_names: set[str] = set()

    # Deterministic assignment based on observed statistical characteristics
    for cid, row in stats.iterrows():
        inc = float(row["Mean_Income"])
        spend = float(row["Mean_Spending"])
        age = float(row["Mean_Age"])
        kids = float(row["Mean_Children"])
        purch = float(row["Mean_Purchases"])
        deals = float(row["Mean_Deals"])
        visits = float(row["Mean_WebVisits"])

        if inc >= 70000 and spend >= 1200 and age < 45:
            name = "Young Affluent High-Spenders"
            tag = "High-Income & Highest-Spending"
            desc = (
                f"Young high-income customers (avg age {age:.1f}, avg income ${inc:,.0f}) "
                f"with minimal dependents ({kids:.2f} children), generating the highest average "
                f"spending (${spend:,.0f}) and {purch:.1f} purchases without relying on discounts."
            )
            recs = [
                "Offer exclusive VIP tiers, early access to premium wine/meat collections, and curated concierge bundles.",
                "Prioritize premium brand storytelling and quality over discount coupons (low deal sensitivity).",
                "Target via catalog and in-store experiential tastings to sustain high average order values.",
            ]
        elif inc >= 70000 and spend >= 1200 and age >= 45:
            name = "Senior High-Income Loyalists"
            tag = "High-Income & Premium Catalog/Store Buyers"
            desc = (
                f"Established high-income mature customers (avg age {age:.1f}, avg income ${inc:,.0f}) "
                f"with almost no children at home ({kids:.2f}), strong spending (${spend:,.0f}), "
                f"and the highest purchase frequency ({purch:.1f}) led by catalog and store channels."
            )
            recs = [
                "Send personalized printed/digital catalogs featuring fine wines, gourmet meats, and gold gift sets.",
                "Reward loyalty with white-glove store service, complimentary delivery, and multi-bottle case offers.",
                "Highlight heritage, provenance, and effortless reorder subscriptions.",
            ]
        elif spend >= 650 and kids >= 0.8 and purch >= 15:
            name = "Frequent Deal-Seeking Families"
            tag = "Frequent Purchasers & Omnichannel Families"
            desc = (
                f"Middle-aged family households (avg age {age:.1f}, {kids:.2f} children, avg income ${inc:,.0f}) "
                f"making frequent purchases ({purch:.1f} orders, avg spend ${spend:,.0f}), leading all segments "
                f"in web orders ({row['Mean_Web']:.1f}), deal purchases ({deals:.1f}), and tenure ({row['Mean_Tenure']:.0f} days)."
            )
            recs = [
                "Run loyalty point multipliers, multi-buy family bundle deals, and targeted email/web promo codes.",
                "Cross-sell high-margin categories alongside staple meat and wine family baskets.",
                "Use automated web retargeting and VIP family membership perks to retain long-tenured buyers.",
            ]
        elif kids >= 1.5 and spend < 250:
            name = "Budget-Conscious Large Families"
            tag = "Budget-Conscious & High-Dependent Households"
            desc = (
                f"Value-focused households with the most dependents (avg {kids:.2f} children, avg age {age:.1f}) "
                f"and moderate-low income (${inc:,.0f}), keeping spending disciplined (${spend:,.0f}) while "
                f"actively seeking deals ({deals:.1f}) and browsing online ({visits:.1f} visits/month)."
            )
            recs = [
                "Promote budget family value packs, bulk essentials, and clear percentage-off discount coupons.",
                "Convert high monthly web browsing into orders via free-shipping thresholds and flash deal alerts.",
                "Focus messaging on everyday affordability and household savings.",
            ]
        elif inc < 38000 and spend < 200:
            name = "Young Low-Income Browsers"
            tag = "Low-Spending & High Web Engagement"
            desc = (
                f"Younger entry-level shoppers (avg age {age:.1f}) with the lowest average income (${inc:,.0f}) "
                f"and lowest spending (${spend:,.0f}) across {purch:.1f} purchases, despite generating the "
                f"highest monthly website traffic ({visits:.1f} visits/month)."
            )
            recs = [
                "Introduce low-ticket starter packs, entry-price bundles, and first-order welcome discounts.",
                "Use lightweight digital campaigns and referral credits to convert frequent website browsers.",
                "Avoid pushing expensive luxury SKUs; focus on accessible impulse and trial items.",
            ]
        else:
            name = "Mature Moderate Spenders"
            tag = "Steady Moderate-Income Segment"
            desc = (
                f"Mature moderate-income customers (avg age {age:.1f}, avg income ${inc:,.0f}, "
                f"{kids:.2f} children) showing balanced, steady spending (${spend:,.0f}) across "
                f"{purch:.1f} purchases in store and online."
            )
            recs = [
                "Encourage basket expansion through personalized 'frequently bought together' recommendations.",
                "Re-engage periodic buyers with seasonal wine/fruit specials and moderate loyalty incentives.",
                "Nurture into higher-spending tiers via curated mid-price tasting packs.",
            ]

        if name in used_names:
            name = f"{name} ({cid})"
        used_names.add(name)

        profiles[int(cid)] = {
            "cluster_id": int(cid),
            "name": name,
            "tag": tag,
            "description": desc,
            "recommendations": recs,
            "stats": {k: float(v) for k, v in row.to_dict().items()},
        }

    return profiles


def train_and_export_artifacts(
    raw_csv_path: str | Path,
    project_root: str | Path,
    n_clusters: int = OPTIMAL_K,
) -> dict[str, Any]:
    """Run cleaning, feature engineering, K-Means, PCA, and save all artifacts."""
    root = Path(project_root)
    dataset_dir = root / "dataset"
    models_dir = root / "models"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(raw_csv_path)
    cleaned_df, audit = clean_customer_data(raw_df)
    featured_df = engineer_features(cleaned_df)

    # Save cleaned dataset prior to clustering
    cleaned_csv = dataset_dir / "cleaned_customer_data.csv"
    featured_df.to_csv(cleaned_csv, index=False)

    X = featured_df[MODEL_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    metrics_df = evaluate_cluster_counts(X_scaled, range(2, 11))

    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=25)
    clusters = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    centroids_pca = pca.transform(kmeans.cluster_centers_)

    featured_df["Cluster"] = clusters
    featured_df["PCA1"] = X_pca[:, 0]
    featured_df["PCA2"] = X_pca[:, 1]

    profiles = assign_segment_metadata(featured_df)
    featured_df["Segment_Name"] = featured_df["Cluster"].map(
        lambda c: profiles[int(c)]["name"]
    )

    clustered_csv = dataset_dir / "clustered_customers.csv"
    featured_df.to_csv(clustered_csv, index=False)

    # Export ML artifacts with Joblib
    joblib.dump(kmeans, models_dir / "kmeans_model.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(MODEL_FEATURES, models_dir / "feature_list.joblib")
    joblib.dump(pca, models_dir / "pca_model.joblib")
    joblib.dump(profiles, models_dir / "cluster_profiles.joblib")

    # Also save JSON metadata for transparent reporting
    summary_meta = {
        "audit": audit,
        "model_features": MODEL_FEATURES,
        "optimal_k": n_clusters,
        "cluster_metrics": metrics_df.to_dict(orient="records"),
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "pca_total_variance_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
        "centroids_pca": centroids_pca.tolist(),
        "profiles": profiles,
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(summary_meta, fh, indent=2)

    return {
        "raw_df": raw_df,
        "featured_df": featured_df,
        "metrics_df": metrics_df,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "profiles": profiles,
        "audit": audit,
        "pca_variance": pca.explained_variance_ratio_,
    }


def load_artifacts(models_dir: str | Path) -> dict[str, Any]:
    """Load exported K-Means, StandardScaler, PCA, feature list, and profiles."""
    mdir = Path(models_dir)
    return {
        "kmeans": joblib.load(mdir / "kmeans_model.joblib"),
        "scaler": joblib.load(mdir / "scaler.joblib"),
        "feature_list": joblib.load(mdir / "feature_list.joblib"),
        "pca": joblib.load(mdir / "pca_model.joblib"),
        "profiles": joblib.load(mdir / "cluster_profiles.joblib"),
    }


def predict_customer_segment(
    customer_inputs: dict[str, float | int],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Predict segment and 2D PCA coordinates using exact trained feature ordering."""
    feature_list: list[str] = artifacts["feature_list"]
    missing = [feat for feat in feature_list if feat not in customer_inputs]
    if missing:
        raise ValueError(f"Missing required model features: {missing}")

    input_df = pd.DataFrame(
        [[float(customer_inputs[feat]) for feat in feature_list]],
        columns=feature_list,
    )
    scaled = artifacts["scaler"].transform(input_df)
    cluster_id = int(artifacts["kmeans"].predict(scaled)[0])
    pca_coords = artifacts["pca"].transform(scaled)[0]
    profile = artifacts["profiles"][cluster_id]

    return {
        "cluster_id": cluster_id,
        "segment_name": profile["name"],
        "segment_tag": profile["tag"],
        "description": profile["description"],
        "recommendations": profile["recommendations"],
        "profile_stats": profile["stats"],
        "pca1": float(pca_coords[0]),
        "pca2": float(pca_coords[1]),
        "input_features": input_df.iloc[0].to_dict(),
    }
