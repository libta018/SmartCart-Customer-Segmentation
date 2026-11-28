<div align="center">

# 🛒 SmartCart Customer Segmentation

**2,236 customers → 4 clear segments → smarter marketing.**
Enter a customer's details and instantly see which segment they belong to and what to do about it.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2.2-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Type](https://img.shields.io/badge/Unsupervised-Clustering-8A2BE2)
![Segments](https://img.shields.io/badge/Segments-4-brightgreen)

### 🔗 [Live Demo → YOUR-APP-LINK.streamlit.app](https://smartcart-customer-segmentation-ml-usl.streamlit.app/)

</div>

---

## 📌 The Problem

SmartCart is a growing e-commerce platform with customers in many countries. Today it sends **the same marketing to everyone**, which means:

1. 💸 Marketing budget is wasted on customers who will never respond.
2. 📉 High-value customers are not recognised or retained.
3. ⏳ Churn-prone users are spotted too late.

**Goal:** use **unsupervised machine learning** to group customers by buying behaviour, engagement and household profile, so each group gets the right offer.

---

## 🏆 Results at a Glance

| Metric | Value |
|---|---|
| 👥 Customers analysed | **2,236** (2,240 raw, 4 outliers removed) |
| 🧮 Features used for clustering | **18** (after feature engineering + encoding) |
| 🎯 Number of segments (K) | **4** (chosen by Elbow method, confirmed by Silhouette) |
| 📈 Silhouette score at K=4 | **≈ 0.40** (jumps from 0.368 at K=3) |
| 🌐 PCA (3 components) | **45%** of variance (23.2% + 11.4% + 10.4%) |
| 🤖 Algorithm | Agglomerative Clustering (Ward linkage) |

> **Biggest finding:** just **2 of the 4 segments (50.6% of customers) generate about 89% of total spending.**

---

## 👥 Meet the 4 Segments

| | Segment | Customers | Avg Income | Avg Spend | Campaign Response | Web Visits / month |
|:-:|---|---:|---:|---:|---:|---:|
| 0 | 💎 **Premium Couples** | 779 (34.8%) | 66,690 | 1,011 | 15.8% | 4.2 |
| 1 | 🧍 **Budget Solo Browsers** | 444 (19.9%) | 36,960 | 166 | 14.2% | 6.7 |
| 2 | 👑 **High-Value Solos** | 353 (15.8%) | 70,723 | 1,190 | **32.0%** | 3.7 |
| 3 | 🏠 **Budget Households** | 660 (29.5%) | 34,604 | 112 | 5.3% | 6.5 |

### What the numbers say

- 👑 **High-Value Solos** are only **16%** of customers but spend the most per head (**1,190**) and respond to campaigns **6× more** than Budget Households (32.0% vs 5.3%). → *Retention and VIP offers pay off here.*
- 💎 **Premium Couples** are the largest high-spend group (**779** customers, avg spend **1,011**). → *Loyalty rewards, catalog and premium cross-sell.*
- 🧍 **Budget Solo Browsers** visit the website the most (**6.7 / month**) but spend only **166**. → *Web discounts and deal alerts can convert browsers into buyers.*
- 🏠 **Budget Households** have the lowest response (**5.3%**) and spend (**112**), with more children at home (**1.27**). → *Avoid heavy campaigns; use value packs.*

### Share of customers vs share of spending

| Segment | % of customers | ≈ % of total spending |
|---|---:|---:|
| 💎 Premium Couples | 34.8% | **58%** |
| 👑 High-Value Solos | 15.8% | **31%** |
| 🏠 Budget Households | 29.5% | 5% |
| 🧍 Budget Solo Browsers | 19.9% | 5% |

---

## 📊 The Data

| Item | Value |
|---|---|
| Customer records | **2,240** |
| Raw attributes | **22** (demographics, spending, purchase channels, feedback) |
| Missing values | **24** in `Income` (1.1%) → filled with the median |
| Outliers removed | **4** (Age ≥ 90 or Income ≥ 600,000) |
| Final rows | **2,236** |

**Engineered features:** `Age`, `Customer_Tenure_Days`, `Total_Spending` (sum of 6 product categories), `Total_Children`, simplified `Education` (3 levels) and `Living_With` (Alone / Partner).

---

## 🛠️ How It Was Built

```
Raw CSV (2,240 rows, 22 columns)
   │
   ├─ 1. Fill missing Income            (median)
   ├─ 2. Feature engineering            (Age, Tenure, Total_Spending, Total_Children, Living_With)
   ├─ 3. Remove outliers                (Age < 90, Income < 600k)  → 2,236 rows
   ├─ 4. One-Hot encode                 (Education, Living_With)   → 18 features
   ├─ 5. StandardScaler                 (zero mean, unit variance)
   ├─ 6. PCA → 3 components             (for clustering + visualisation)
   ├─ 7. Pick K                         (Elbow + Silhouette  → K = 4)
   ├─ 8. Agglomerative (Ward)           → 4 segments, profiled & named
   └─ 9. KNN on PCA space               → lets the app assign NEW customers
                │
                ▼
        Streamlit app: raw input → same pipeline → segment + advice
```

> **Why KNN at the end?** `AgglomerativeClustering` has no `.predict()`. A KNN (k=15) learns its labels so new customers can be assigned instantly.

---

## ✨ App Features

| Tab | What you get |
|---|---|
| 🧍 **Single Customer** | Enter profile, spending and activity → segment name, description, **suggested marketing action**, match confidence, customer-vs-segment comparison, downloadable report |
| 📂 **Batch (CSV)** | Upload a customer CSV → every row gets a segment → bar chart + **download segmented CSV** |
| 📊 **Segments** | Overview table of all 4 segments with size, income, spend, response rate and recommended action |

---

## 🚀 Run It Yourself

```bash
git clone https://github.com/libta018/SmartCart-Customer-Segmentation.git
cd SmartCart-Customer-Segmentation
pip install -r requirements.txt
streamlit run app.py
```

> ⚠️ Use **Python 3.11**. The saved model files were created with `scikit-learn==1.2.2`; newer versions may fail to load them.

## ☁️ Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub (public).
2. Go to **share.streamlit.io** → **Create app** → *Deploy a public app from GitHub*.
3. Repository: `libta018/SmartCart-Customer-Segmentation` · Branch: `main` · Main file: `app.py`.
4. **Advanced settings → Python 3.11**.
5. Pick a unique app URL → **Deploy** (takes ~2–3 minutes).

## 📁 Project Structure

```
SmartCart-Customer-Segmentation/
├── app.py                # Streamlit app (UI + preprocessing + prediction)
├── scaler.pkl            # StandardScaler fitted on training data
├── pca.pkl               # PCA (3 components)
├── cluster_model.pkl     # KNN that assigns new customers to segments
├── feature_cols.pkl      # Exact feature order used in training
├── reference_date.pkl    # Date used to compute customer tenure
├── cluster_profile.csv   # Average profile of each segment
├── export_cell.py        # Notebook code that exports the files above
└── requirements.txt      # Pinned dependencies
```

---

## ⚠️ Honest Limitations

- **Segments split mainly by household type and spending.** The 4 clusters are essentially *Partner/Alone* × *High/Low spend*. A behaviour-only clustering (without marital status) may reveal different groups.
- **Silhouette ≈ 0.40** means moderate, not sharply separated, clusters.
- **PCA keeps only 45% of the variance** in 3 components, so some information is lost.
- **Approximation:** the app uses a KNN that mimics the Agglomerative labels, so a new customer's segment is an estimate.
- No ground truth exists for clustering; segment names are human interpretations of the averages.

## 🔮 Future Ideas

- Compare with **K-Means / DBSCAN / Gaussian Mixture** and report silhouette, Davies-Bouldin scores
- Remove the redundant `Living_With` column to test behaviour-based clusters
- Add **RFM** (Recency, Frequency, Monetary) scoring and churn-risk flags
- 3D interactive PCA plot of segments inside the app

---

<div align="center">

**Built with ❤️ by [Mohammed Talib](https://github.com/libta018)**
If you liked this, drop a ⭐ on the repo!

</div>
