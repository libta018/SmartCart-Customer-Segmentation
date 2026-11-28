import os
from datetime import datetime, timedelta

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SmartCart Customer Segments", page_icon="🛒", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load():
    g = lambda f: joblib.load(os.path.join(BASE, f))
    return (g("scaler.pkl"), g("pca.pkl"), g("cluster_model.pkl"), g("feature_cols.pkl"),
            datetime.strptime(g("reference_date.pkl"), "%Y-%m-%d").date(),
            pd.read_csv(os.path.join(BASE, "cluster_profile.csv"), index_col=0))


scaler, pca, clf, feature_cols, REF_DATE, profile = load()

# Segment ke naam cluster id se nahi, profile ke numbers se tay hote hain
# (Living_With + spending). Isliye retrain karne par cluster ids badal bhi jaayein to naam sahi rahenge.
PERSONAS = {
    ("Partner", "High"): ("💎 Premium Couples", "#ef4444", "Loyalty rewards, catalog + premium offers, cross-sell."),
    ("Alone", "Low"): ("🧍 Budget Solo Browsers", "#3b82f6", "Web discounts aur deal alerts, entry-level bundles."),
    ("Partner", "Low"): ("🏠 Budget Households", "#eab308", "Value packs, family offers; heavy marketing avoid karo."),
    ("Alone", "High"): ("👑 High-Value Solos", "#22c55e", "VIP treatment, early access, retention priority."),
}


def build_segments(prof):
    thr = prof["Total_Spending"].median()
    seg, col = {}, {}
    for k, p in prof.iterrows():
        live = "Alone" if p["Living_With_Alone"] > 0.5 else "Partner"
        lvl = "High" if p["Total_Spending"] > thr else "Low"
        name, color, action = PERSONAS[(live, lvl)]
        who = "Akele" if live == "Alone" else "Partner ke saath"
        desc = (f"{who}, income ~{p['Income']:,.0f}, spend ~{p['Total_Spending']:,.0f}, "
                f"web visits {p['NumWebVisitsMonth']:.1f}/month, campaign response {p['Response']:.0%}.")
        seg[int(k)] = (name, desc, action)
        col[int(k)] = color
    return seg, col


SEGMENTS, COLORS = build_segments(profile)
EDU_MAP = {"Basic": "Undergraduate", "2n Cycle": "Undergraduate", "Graduation": "Graduate",
           "Master": "Postgraduate", "PhD": "Postgraduate"}
LIVE_MAP = {"Married": "Partner", "Together": "Partner", "Single": "Alone", "Divorced": "Alone",
            "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"}
MNT = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]


def seg_name(k):
    return SEGMENTS.get(int(k), (f"Segment {k}",))[0]


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """Notebook jaisa feature engineering: raw columns -> model ke 18 features."""
    d = d.copy()
    d["Income"] = pd.to_numeric(d["Income"], errors="coerce")
    d["Income"] = d["Income"].fillna(d["Income"].median() if d["Income"].notna().any() else 0)
    f = pd.DataFrame(index=d.index)
    f["Income"] = d["Income"]
    for c in ["Recency", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases",
              "NumStorePurchases", "NumWebVisitsMonth", "Complain", "Response"]:
        f[c] = pd.to_numeric(d[c])
    f["Age"] = 2026 - pd.to_numeric(d["Year_Birth"])
    joined = pd.to_datetime(d["Dt_Customer"], dayfirst=True)
    f["Customer_Tenure_Days"] = (pd.Timestamp(REF_DATE) - joined).dt.days
    f["Total_Spending"] = d[MNT].apply(pd.to_numeric).sum(axis=1)
    f["Total_Children"] = pd.to_numeric(d["Kidhome"]) + pd.to_numeric(d["Teenhome"])
    edu = d["Education"].replace(EDU_MAP)
    live = d["Marital_Status"].replace(LIVE_MAP)
    for e in ["Graduate", "Postgraduate", "Undergraduate"]:
        f[f"Education_{e}"] = (edu == e).astype(float)
    for l in ["Alone", "Partner"]:
        f[f"Living_With_{l}"] = (live == l).astype(float)
    return f.reindex(columns=feature_cols)


def predict(feats: pd.DataFrame):
    Z = pca.transform(scaler.transform(feats))
    return clf.predict(Z), clf.predict_proba(Z)


# ---- UI helpers --------------------------------------------------------------
st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#4f46e5 0%,#9333ea 55%,#ec4899 100%);padding:26px 30px;
      border-radius:16px;color:#fff;margin-bottom:18px}
.hero h1{margin:0;font-size:2.0rem;color:#fff}
.hero p{margin:6px 0 0;opacity:.92;font-size:1.02rem}
.seg{background:rgba(128,128,128,.13);padding:16px 18px;border-radius:12px;margin-bottom:12px}
.seg .t{font-size:1.15rem;font-weight:700}
.seg .d{opacity:.85;margin-top:4px}
.seg .a{margin-top:8px;font-weight:600}
div[data-testid="stMetric"]{background:rgba(128,128,128,.10);padding:12px 14px;border-radius:12px}
</style>
""", unsafe_allow_html=True)


def card(cl, big=False):
    n, d, a = SEGMENTS.get(cl, (f"Segment {cl}", "", ""))
    c = COLORS.get(cl, "#888")
    st.markdown(
        f'<div class="seg" style="border-left:7px solid {c}"><div class="t">{n}</div>'
        f'<div class="d">{d}</div><div class="a">💡 {a}</div></div>', unsafe_allow_html=True)


def seg_chart(df, x, y, fmt=",.0f", height=280):
    names = [v[0] for v in SEGMENTS.values()]
    cols = [COLORS[k] for k in SEGMENTS]
    ch = (alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
          .encode(x=alt.X(x, sort=names, axis=alt.Axis(labelAngle=0, title=None, labelLimit=140)),
                  y=alt.Y(y, title=None),
                  color=alt.Color(x, scale=alt.Scale(domain=names, range=cols), legend=None),
                  tooltip=[x, alt.Tooltip(y, format=fmt)])
          .properties(height=height))
    st.altair_chart(ch)


# ---- Sidebar -----------------------------------------------------------------
total_customers = int(profile["Customers"].sum())
with st.sidebar:
    st.header("ℹ️ About")
    st.write("Customer segmentation using **Agglomerative Clustering** (Ward) on PCA-reduced features.")
    st.metric("Customers analysed", f"{total_customers:,}")
    st.metric("Segments", len(SEGMENTS))
    st.metric("Features used", len(feature_cols))
    st.caption("Silhouette ≈ 0.40 · PCA (3 comp.) keeps ~45% variance")

st.markdown('<div class="hero"><h1>🛒 SmartCart Customer Segmentation</h1>'
            '<p>Customer ki details daalo, jaano wo kis segment mein hai aur uske liye marketing strategy kya ho.</p></div>',
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🧍 Single Customer", "📂 Batch (CSV)", "📊 Segments"])

# ------------------------------------------------------------------ single ---
with tab1:
    a, b, c = st.columns(3)
    with a:
        st.markdown("#### 👤 Profile")
        year_birth = st.slider("Year of Birth", 1930, 2005, 1975)
        education = st.selectbox("Education", ["Graduation", "PhD", "Master", "2n Cycle", "Basic"])
        marital = st.selectbox("Marital Status", ["Married", "Together", "Single", "Divorced", "Widow"])
        income = st.number_input("Yearly Household Income", 0, 600000, 50000, step=1000)
        kid = st.slider("Small children at home", 0, 2, 0)
        teen = st.slider("Teenagers at home", 0, 2, 0)
        joined = st.date_input("Customer joined on", REF_DATE - timedelta(days=365), max_value=REF_DATE)
    with b:
        st.markdown("#### 🛍️ Amount spent (last 2 yrs)")
        spend = {m: st.number_input(m.replace("Mnt", "").replace("Prods", ""), 0, 5000, v, step=10)
                 for m, v in zip(MNT, [300, 30, 150, 40, 30, 50])}
        st.caption(f"Total spending: **{sum(spend.values()):,}**")
    with c:
        st.markdown("#### 📱 Activity")
        deals = st.slider("Purchases with discount", 0, 15, 2)
        web = st.slider("Web purchases", 0, 27, 4)
        cat = st.slider("Catalog purchases", 0, 28, 2)
        store = st.slider("Store purchases", 0, 13, 5)
        visits = st.slider("Web visits / month", 0, 20, 5)
        recency = st.slider("Days since last purchase", 0, 99, 50)
        complain = st.selectbox("Complained in last 2 yrs?", ["No", "Yes"])
        response = st.selectbox("Responded to last campaign?", ["No", "Yes"])

    if st.button("🔮 Find Segment", type="primary"):
        raw = pd.DataFrame([{
            "Year_Birth": year_birth, "Education": education, "Marital_Status": marital, "Income": income,
            "Kidhome": kid, "Teenhome": teen, "Dt_Customer": joined.strftime("%d-%m-%Y"), "Recency": recency,
            **spend, "NumDealsPurchases": deals, "NumWebPurchases": web, "NumCatalogPurchases": cat,
            "NumStorePurchases": store, "NumWebVisitsMonth": visits,
            "Complain": int(complain == "Yes"), "Response": int(response == "Yes")}])
        feats = build_features(raw)
        cl, pr = predict(feats)
        cl = int(cl[0])
        conf = float(pr[0].max())

        st.divider()
        st.subheader("Result")
        r1, r2 = st.columns([1, 1.2])
        with r1:
            card(cl)
            st.write("**Match confidence**")
            st.progress(conf)
            st.caption(f"{conf:.0%} of the 15 nearest customers belong to this segment")
        with r2:
            st.write("**Customer vs segment average**")
            metrics = ["Income", "Total_Spending", "Age", "NumWebVisitsMonth", "Total_Children", "Customer_Tenure_Days"]
            cust = feats.iloc[0][metrics]
            avg = profile.loc[cl, metrics] if cl in profile.index else cust
            cmp = pd.DataFrame({"Customer": cust.round(1), "Segment avg": avg.round(1)})
            cmp["% of segment avg"] = (cmp["Customer"] / cmp["Segment avg"].replace(0, float("nan")) * 100).fillna(0).round(0)
            st.dataframe(cmp, column_config={"% of segment avg": st.column_config.ProgressColumn(
                "% of segment avg", min_value=0, max_value=200, format="%d%%")})
        rep = raw.copy()
        rep["Cluster"] = cl
        rep["Segment"] = seg_name(cl)
        rep["Confidence"] = round(conf, 3)
        st.download_button("📥 Download Report", rep.to_csv(index=False).encode(), "segment_report.csv", "text/csv")

# ------------------------------------------------------------------- batch ---
with tab2:
    st.subheader("Upload customers CSV")
    st.caption("Original `smartcart_customers.csv` jaisi raw columns chahiye.")
    need = ["Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome", "Dt_Customer",
            "Recency", *MNT, "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases",
            "NumStorePurchases", "NumWebVisitsMonth", "Complain", "Response"]
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        miss = [c for c in need if c not in df.columns]
        if miss:
            st.error(f"Missing columns: {miss}")
        else:
            cl, _ = predict(build_features(df))
            out = df.copy()
            out["Cluster"] = cl
            out["Segment"] = [seg_name(k) for k in cl]
            counts = out["Segment"].value_counts()
            cols = st.columns(len(SEGMENTS))
            for col, (k, v) in zip(cols, SEGMENTS.items()):
                col.metric(v[0], f"{int(counts.get(v[0], 0)):,} ({counts.get(v[0], 0) / len(out):.0%})")
            cdf = pd.DataFrame({"Segment": [v[0] for v in SEGMENTS.values()],
                                "Customers": [int(counts.get(v[0], 0)) for v in SEGMENTS.values()]})
            seg_chart(cdf, "Segment", "Customers")
            st.dataframe(out.head(100))
            st.download_button("📥 Download Segmented CSV", out.to_csv(index=False).encode(),
                               "segmented_customers.csv", "text/csv")

# ------------------------------------------------------------------- info ---
with tab3:
    st.subheader("The 4 Segments")
    left, right = st.columns(2)
    rows = []
    for i, (k, (n, d, act)) in enumerate(SEGMENTS.items()):
        if k not in profile.index:
            continue
        p = profile.loc[k]
        rows.append({"Segment": n, "Customers": int(p["Customers"]), "Avg Spend": round(p["Total_Spending"]),
                     "Avg Income": round(p["Income"]), "Response %": round(p["Response"] * 100, 1),
                     "Web Visits": round(p["NumWebVisitsMonth"], 1),
                     "Spend Total": p["Customers"] * p["Total_Spending"]})
        with (left if i % 2 == 0 else right):
            card(k)
            m1, m2, m3 = st.columns(3)
            m1.metric("Customers", f"{int(p['Customers']):,}")
            m2.metric("Avg Spend", f"{p['Total_Spending']:,.0f}")
            m3.metric("Response", f"{p['Response']:.0%}")
    sdf = pd.DataFrame(rows)
    sdf["% of total spending"] = (sdf["Spend Total"] / sdf["Spend Total"].sum() * 100).round(1)
    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Customers per segment**")
        seg_chart(sdf, "Segment", "Customers")
    with c2:
        st.markdown("**Share of total spending (%)**")
        seg_chart(sdf, "Segment", "% of total spending", fmt=".1f")
    with c3:
        st.markdown("**Campaign response (%)**")
        seg_chart(sdf, "Segment", "Response %", fmt=".1f")
    st.dataframe(sdf.drop(columns=["Spend Total"]), hide_index=True)
