# Project Report: Customer Segmentation Using Machine Learning

**Project Domain:** Unsupervised Machine Learning & Customer Analytics  
**Algorithm:** K-Means Clustering with StandardScaler & 2D PCA Visualization  
**Dataset:** Kaggle Customer Personality Analysis (`marketing_campaign.csv`)  
**Tech Stack:** Python 3.11, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit, Jupyter Notebook

---

## 1. Executive Summary

Understanding diverse customer behaviors enables retail and marketing teams to tailor product recommendations, pricing promotions, and channel engagement rather than relying on one-size-fits-all campaigns. In this project, we built an end-to-end machine learning segmentation system on the Kaggle Customer Personality Analysis dataset (`2,240` raw records).

After systematic data cleaning (`2,023` validated unique customer records) and feature engineering (`Customer_Age`, `Total_Children`, `Total_Spending`, `Customer_Tenure`, and purchase-behavior metrics), **K-Means clustering** (`k = 6`) identified six distinct, actionable customer segments supported by a **Silhouette Score peak of `0.3140`** and a **Davies-Bouldin local minimum of `1.1277`**. Two-dimensional **Principal Component Analysis (PCA)** retained **`80.07%`** of feature variance, and an interactive **Streamlit** dashboard was developed and verified to classify new customer inputs in real time.

---

## 2. Problem Statement & Objectives

1. Clean and validate raw retail CRM data containing missing incomes, duplicate profiles, impossible birth years, and extreme outliers.
2. Engineer meaningful demographic, household, monetary, tenure, and behavioral indicators.
3. Conduct Exploratory Data Analysis (EDA) across age, income, education, marital status, spending categories, and purchase channels.
4. Standardize features and determine the optimal number of clusters using the **Elbow Method** and **Silhouette Score**.
5. Profile each segment strictly from empirical cluster statistics and generate targeted business recommendations.
6. Export reusable models using **Joblib** and deploy an interactive **Streamlit** dashboard that guarantees identical preprocessing and feature ordering.

---

## 3. Data Understanding & Cleaning Audit (Phases 2–3)

The raw dataset (`dataset/marketing_campaign.csv`, tab-separated) contains **`2,240` rows and `29` columns**. Inspection revealed several data quality issues handled systematically in `src/segmentation_pipeline.py`:

| Cleaning Step | Condition / Rule | Records Affected | Remaining Rows |
| :--- | :--- | :---: | :---: |
| Raw Dataset Loaded | `sep="\t"` | — | 2,240 |
| Missing Income Values | Drop `Income.isna()` | -24 | 2,216 |
| Exact Profile Duplicates | `drop_duplicates()` ignoring synthetic `ID` | -182 | 2,034 |
| Invalid Birth Years | Remove `Year_Birth < 1920` (`1893`, `1899`, `1900`) | -3 | 2,031 |
| Extreme Income Outliers | Remove `Income > Q3 + 1.5 × IQR` (`$117,963.25`, incl. `$666,666`) | -8 | **2,023** |
| Zero-Variance Columns | Drop `Z_CostContact` (`3`) & `Z_Revenue` (`11`) | -2 cols | **27 cols** |
| Label Standardization | Map `Alone → Single`; `Absurd`, `YOLO → Other` | 7 rows updated | 2,023 |

---

## 4. Feature Engineering (Phase 4)

From the cleaned dataset, the following features were created:
- **`Customer_Age`**: `2014 - Year_Birth` (aligned to the dataset snapshot date `2014-06-29`; range `18–74`, mean `45.11`).
- **`Total_Children`**: `Kidhome + Teenhome` (total household dependents).
- **`Total_Spending`**: Sum of 2-year spending across `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, and `MntGoldProds` (mean `$607.36`, median `$397.00`, max `$2,525.00`).
- **`Customer_Tenure`**: Days since enrollment relative to `2014-06-30` (`max(Dt_Customer) + 1 day`).
- **Purchase Behaviour Features**:
  - `Total_Purchases`: `NumWebPurchases + NumCatalogPurchases + NumStorePurchases`.
  - `Avg_Spend_Per_Purchase`: `Total_Spending / Total_Purchases`.
  - `Deal_Purchase_Ratio`: Proportion of transactions made with promotional deals.
  - `Preferred_Channel`: Primary channel (`Store`, `Web`, or `Catalog`).

---

## 5. Exploratory Data Analysis Findings (Phase 5)

Seven visualizations saved in `visualizations/` reveal the underlying customer dynamics:

1. **Age Distribution (`01_age_distribution.png`):** Customer ages range from `18` to `74` with mean **`45.1`** and median **`44.0`** years.
2. **Income Distribution (`02_income_distribution.png`):** Income averages **`$51,677`** (median **`$51,411`**, IQR **`$35,402–$68,211`**).
3. **Spending Behaviour (`03_spending_behaviour_boxplot.png`):** Right-skewed spending led by Wines (`$306.35` avg) and Meat (`$165.93` avg).
4. **Education & Income (`04_education_income_analysis.png`):** **PhD** customers lead in average income (**`$54,958`**) and spending (**`$663`**), followed by **Graduation** (`$623` spend) and **Master** (`$620` spend), while **Basic** averages `$19,913` income and `$84` spend.
5. **Marital Status (`05_marital_status_analysis.png`):** **Married** (`785`) and **Together** (`509`) represent ~64% of customers, while **Widow** customers (`70`) show higher average spend (`$750`).
6. **Correlation Heatmap (`06_correlation_heatmap.png`):** Strong positive correlations appear between `Income` & `Total_Spending` (**`+0.82`**), `Total_Spending` & `Total_Purchases` (**`+0.82`**), and `Income` & `Total_Purchases` (**`+0.77`**). Negative correlations appear between `Total_Children` & `Total_Spending` (**`-0.51`**) and `Income` & `NumWebVisitsMonth` (**`-0.64`**). `Customer_Tenure` shows near-zero correlation with `Income` (`-0.02`) and weak correlation with `Total_Spending` (`+0.17`).
7. **Purchase Patterns (`07_purchase_pattern_analysis.png`):** In-Store (`5.81` avg orders) and Web (`4.12` avg orders) dominate transaction volume, ahead of Catalog (`2.64`) and Deals (`2.33`).

---

## 6. Feature Scaling & K-Means Clustering (Phases 6–7)

### Selected Features & Scaling
The five core numerical features selected for clustering are:
`["Customer_Age", "Income", "Total_Children", "Total_Spending", "Total_Purchases"]`.

Because `Income` (`$1,730–$113,734`) spans scales thousands of times larger than `Total_Children` (`0–3`), **StandardScaler** was applied (`mean = 0`, `std = 1`) before fitting K-Means so Euclidean distances weight every feature equally.

### Cluster Count Comparison (`k = 2..10`)

| `k` | Inertia (WCSS) | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 5,428.29 | 0.4018 | 1.0128 | 1,744.90 |
| 3 | 4,421.79 | 0.3236 | 1.1873 | 1,300.41 |
| 4 | 3,690.65 | 0.2918 | 1.2674 | 1,171.50 |
| 5 | 3,179.81 | 0.2978 | 1.1684 | 1,100.32 |
| **6** | **2,792.34** | **0.3140** | **1.1277** | **1,057.88** |
| 7 | 2,565.40 | 0.3087 | 1.1852 | 988.81 |
| 8 | 2,398.12 | 0.3022 | 1.1591 | 926.29 |
| 9 | 2,257.98 | 0.2905 | 1.2117 | 876.01 |
| 10 | 2,132.24 | 0.2895 | 1.1430 | 837.37 |

**Model Selection Rationale:** Although `k = 2` yields the highest Silhouette (`0.4018`), it collapses the customer base into a coarse binary high-vs-low split. Across granular segmentations (`k >= 4`), **`k = 6`** exhibits a clear local maximum in **Silhouette Score (`0.3140`)** and a local minimum in **Davies-Bouldin Index (`1.1277`)**, supported by the Elbow bend at `2,792.34` inertia.

![Elbow and Silhouette](../visualizations/08_elbow_and_silhouette.png)

---

## 7. Cluster Profiles & Business Recommendations (Phase 8)

| Cluster | Segment Name | Count (%) | Age | Income | Children | Spending | Purchases | Key Behavioral Distinction |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | Frequent Deal-Seeking Families | 425 (21.0%) | 46.8 | $63,057 | 1.17 | $890 | 19.0 | Highest web orders (`6.6`), deals (`3.6`), & tenure (`402d`) |
| **1** | Budget-Conscious Large Families | 352 (17.4%) | 48.8 | $41,040 | 2.11 | $129 | 6.7 | Most children (`2.11`), low spend, deal-driven (`3.1`) |
| **2** | Senior High-Income Loyalists | 242 (12.0%) | 58.7 | $75,568 | 0.14 | $1,375 | 19.6 | Oldest (`58.7`), highest purchases (`19.6`) & catalog (`6.1`) |
| **3** | Young Low-Income Browsers | 514 (25.4%) | 35.0 | $29,786 | 0.89 | $104 | 6.0 | Lowest income/spend, highest monthly web visits (`6.9`) |
| **4** | Young Affluent High-Spenders | 240 (11.9%) | 34.1 | $76,763 | 0.07 | $1,459 | 19.4 | Highest income (`$76,763`) & spend (`$1,459`), lowest deals (`1.0`) |
| **5** | Mature Moderate Spenders | 250 (12.4%) | 55.3 | $45,107 | 0.73 | $276 | 10.0 | Steady moderate-income & moderate-spend older buyers |

### Targeted Marketing Actions
- **Young Affluent High-Spenders (C4) & Senior High-Income Loyalists (C2):** Focus on VIP loyalty tiers, curated premium wine/meat boxes, catalog personalization (C2), and experiential quality rather than discounts.
- **Frequent Deal-Seeking Families (C0):** Retain long-tenured omnichannel families using bundle promos, web loyalty points, and cross-sell alerts.
- **Budget-Conscious Large Families (C1):** Offer household value packs, multi-unit discounts, and free-shipping thresholds.
- **Young Low-Income Browsers (C3):** Convert high website traffic (`6.9` visits/mo) via affordable starter bundles and welcome promo codes.
- **Mature Moderate Spenders (C5):** Grow basket size through seasonal mid-tier pairings and personalized store recommendations.

![Cluster Profiles](../visualizations/09_cluster_profiles_comparison.png)

---

## 8. 2D PCA Visualization (Phase 9)

Applying `PCA(n_components=2)` to the 5 standardized clustering features explains **`80.07%`** of total dataset variance:
- **PC1 (`58.43%` variance):** Driven primarily by Income, Total Spending, and Total Purchases (separating low-spending segments C3/C1 on the left from affluent spenders C2/C4 on the right).
- **PC2 (`21.64%` variance):** Separates age and household family size (younger, child-free groups at the bottom vs. older or larger-family households toward the top).

![2D PCA Clusters](../visualizations/10_pca_2d_clusters.png)

---

## 9. Model Export, Testing & Web Dashboard (Phases 10–12)

- **Exported Artifacts (`models/`):** `kmeans_model.joblib`, `scaler.joblib`, `feature_list.joblib`, `pca_model.joblib`, `cluster_profiles.joblib`, and `model_metadata.json`.
- **Automated Verification (`tests/test_pipeline.py`):** Verified exact feature order consistency, prediction stability regardless of input key ordering, 100% prediction match across all `2,023` saved dataset rows, and interactive form submission in `app.py` via `streamlit.testing.v1.AppTest` with zero exceptions.
- **Live Streamlit Application (`app.py`):** Verified running on `http://localhost:8501`, featuring the customer input sidebar form, live cluster prediction, segment explanation, actionable business recommendations, live 2D PCA projection of the entered customer, customer-vs-segment comparison chart, and full segment distribution analytics.

![Streamlit Dashboard Output](screenshots/01_streamlit_dashboard_prediction.png)

---

## 10. Conclusion & Future Scope

The project delivers an accurate, reproducible, and interpretable customer segmentation workflow aligned with real retail behavior. Future enhancements could include RFM recency-weighted scoring, Gaussian Mixture Models or DBSCAN comparison for density-based sub-segments, and automated CRM retraining pipelines.
