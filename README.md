# Customer Segmentation Using Machine Learning

An end-to-end Machine Learning system that segments retail customers by demographics, income, household size, purchasing frequency, and spending behaviour using **K-Means Clustering**, **StandardScaler**, **PCA**, and an interactive **Streamlit** dashboard.

![Streamlit Dashboard](project_report/screenshots/01_streamlit_dashboard_prediction.png)

---

## Project Overview

- **Dataset:** [Kaggle Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) (`marketing_campaign.csv`, tab-separated, `2,240` raw rows × `29` columns)
- **Cleaned Dataset:** `2,023` unique valid customer profiles after handling missing values (`24`), duplicate profiles (`182`), invalid birth years `< 1920` (`3`), IQR income outliers (`8`), and constant zero-variance columns (`2`)
- **Clustering Algorithm:** `KMeans(n_clusters=6, random_state=42)` on standardized features (`Customer_Age`, `Income`, `Total_Children`, `Total_Spending`, `Total_Purchases`)
- **Evaluation:** `k = 6` achieves a local peak **Silhouette Score of `0.3140`** and a local minimum **Davies-Bouldin Index of `1.1277`**
- **2D PCA Projection:** Retains **`80.07%`** of total feature variance (`PC1 = 58.43%`, `PC2 = 21.64%`)

---

## Customer Segments Identified (`k = 6`)

| Cluster | Segment Name | Customers | Share | Avg Age | Avg Income | Avg Children | Avg Spending | Avg Purchases | Avg Tenure |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Frequent Deal-Seeking Families | 425 | 21.0% | 46.8 | $63,057 | 1.17 | $890 | 19.0 | 402 days |
| **1** | Budget-Conscious Large Families | 352 | 17.4% | 48.8 | $41,040 | 2.11 | $129 | 6.7 | 315 days |
| **2** | Senior High-Income Loyalists | 242 | 12.0% | 58.7 | $75,568 | 0.14 | $1,375 | 19.6 | 354 days |
| **3** | Young Low-Income Browsers | 514 | 25.4% | 35.0 | $29,786 | 0.89 | $104 | 6.0 | 347 days |
| **4** | Young Affluent High-Spenders | 240 | 11.9% | 34.1 | $76,763 | 0.07 | $1,459 | 19.4 | 365 days |
| **5** | Mature Moderate Spenders | 250 | 12.4% | 55.3 | $45,107 | 0.73 | $276 | 10.0 | 327 days |

### Visual Highlights

| Elbow & Silhouette Evaluation | 2D PCA Customer Map |
| :---: | :---: |
| ![Elbow and Silhouette](visualizations/08_elbow_and_silhouette.png) | ![2D PCA Clusters](visualizations/10_pca_2d_clusters.png) |

---

## Project Folder Structure

```text
Customer_Segmentation_Project/
├── dataset/
│   ├── marketing_campaign.csv        # Raw Kaggle dataset (tab-separated)
│   ├── cleaned_customer_data.csv     # Cleaned & feature-engineered dataset (2,023 rows)
│   └── clustered_customers.csv       # Clustered records with PCA1, PCA2 & Segment_Name
├── notebooks/
│   └── customer_segmentation.ipynb   # Complete executed notebook (Phases 2–10)
├── src/
│   ├── __init__.py
│   ├── segmentation_pipeline.py      # Shared cleaning, feature engineering, K-Means & prediction logic
│   └── visualizations.py             # Generates all 10 EDA, ML, Cluster & PCA plots
├── models/
│   ├── kmeans_model.joblib           # Trained K-Means model (k=6)
│   ├── scaler.joblib                 # Fitted StandardScaler
│   ├── feature_list.joblib           # Exact ordered clustering feature names
│   ├── pca_model.joblib              # Fitted 2D PCA transformer
│   ├── cluster_profiles.joblib       # Data-driven segment stats & recommendations
│   └── model_metadata.json           # Cleaning audit & k=2..10 metrics
├── visualizations/                   # 10 high-resolution PNG charts (EDA + ML + PCA)
├── project_report/
│   ├── Customer_Segmentation_Project_Report.md
│   └── screenshots/
├── tests/
│   └── test_pipeline.py              # Consistency, model & Streamlit AppTest verification
├── app.py                            # Interactive Streamlit dashboard
├── train.py                          # Reproducible training & chart generation entrypoint
├── requirements.txt
└── README.md
```

---

## Setup & How to Run Locally (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Re-run training, model export, and visualizations (optional — artifacts are already generated):**
   ```powershell
   python train.py
   ```

3. **Run automated verification tests (pipeline + prediction consistency + Streamlit AppTest):**
   ```powershell
   python tests\test_pipeline.py
   ```

4. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## Free Online Deployment (Streamlit Community Cloud)

Because `models/`, `dataset/`, `src/`, `app.py`, and `requirements.txt` are included in this repository, you can deploy the dashboard online for free in 4 steps:

1. Ensure this repository is pushed to GitHub (`https://github.com/pcilambarithi-art/internship`).
2. Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account.
3. Click **New app** and select:
   - **Repository:** `pcilambarithi-art/internship`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!** Streamlit Cloud will install `requirements.txt` automatically and give you a shareable public `https://...streamlit.app` URL.
