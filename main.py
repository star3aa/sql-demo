from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_data():
    orders = pd.read_csv(DATA_DIR / "訂單資料.csv")
    items = pd.read_csv(DATA_DIR / "訂單明細.csv")
    customers = pd.read_csv(DATA_DIR / "客戶資料.csv")
    products = pd.read_csv(DATA_DIR / "商品資料.csv", usecols=["product_id", "product_name", "category", "unit_price"])

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce", utc=True)
    for frame, column in ((items, "subtotal"), (orders, "shipping_fee")):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

    # 以訂單明細小計計算商品營收，並排除取消或未付款訂單。
    valid_orders = orders[
        orders["order_date"].notna()
        & ~orders["order_status"].fillna("").str.contains("取消", na=False)
        & ~orders["payment_status"].fillna("").str.contains("未付款|失敗", na=False)
    ]
    data = items.merge(valid_orders[["order_id", "customer_id", "order_date"]], on="order_id", how="inner")
    data = data.merge(customers, on="customer_id", how="left")
    data = data.merge(products, on="product_id", how="left")
    data["year"] = data["order_date"].dt.year
    data["month"] = data["order_date"].dt.to_period("M").astype(str)
    return valid_orders, data, customers


@st.cache_resource
def train_order_amount_model():
    orders, sales, _ = load_data()
    order_features = sales.groupby("order_id").agg(
        item_count=("quantity", "sum"),
        avg_discount=("discount", "mean"),
        product_count=("product_id", "nunique"),
        actual_amount=("subtotal", "sum"),
    ).reset_index()
    order_features = order_features.merge(
        sales[["order_id", "product_id", "category"]].drop_duplicates("order_id"), on="order_id", how="left"
    ).merge(orders[["order_id", "shipping_fee"]], on="order_id", how="left")
    order_features["shipping_fee"] = pd.to_numeric(order_features["shipping_fee"], errors="coerce").fillna(0)
    order_features["category"] = order_features["category"].fillna("未分類")
    if len(order_features) < 5:
        return None, None, "歷史訂單數不足，無法訓練訂單金額模型。"

    feature_cols = ["product_id", "category", "item_count", "avg_discount", "product_count", "shipping_fee"]
    x = order_features[feature_cols]
    y = order_features["actual_amount"]
    prep = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), ["category"]),
        ("numeric", SimpleImputer(strategy="median"), ["product_id", "item_count", "avg_discount", "product_count", "shipping_fee"]),
    ])
    model = Pipeline([("prep", prep), ("regressor", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2))])
    model.fit(x, y)
    return model, order_features, None


@st.cache_resource
def train_membership_model():
    orders, sales, customers = load_data()
    customer_orders = orders.merge(
        sales.groupby("order_id", as_index=False)["subtotal"].sum(), on="order_id", how="left"
    ).fillna({"subtotal": 0})
    customer_orders = customer_orders.sort_values("order_date")
    customer_orders["cumulative_spend"] = customer_orders.groupby("customer_id")["subtotal"].cumsum()
    item_quantities = sales.groupby("order_id", as_index=False)["quantity"].sum()
    customer_orders = customer_orders.merge(item_quantities, on="order_id", how="left")
    customer_orders["quantity"] = customer_orders["quantity"].fillna(0)
    customer_orders["cumulative_quantity"] = customer_orders.groupby("customer_id")["quantity"].cumsum()
    features = customer_orders.merge(customers, on="customer_id", how="left")
    features["age"] = pd.to_numeric(features["age"], errors="coerce")
    features["gender"] = features["gender"].fillna("未知")
    features["registration_date"] = pd.to_datetime(features["registration_date"], errors="coerce")
    features["registration_days"] = (features["order_date"].dt.tz_localize(None) - features["registration_date"]).dt.days.clip(lower=0)

    # 用每位客戶最終會員級別作標籤，交易發生時只使用當時可取得的交易累積量。
    features["is_silver"] = (features["membership_level"] == "銀卡會員").astype(int)
    x = features[["gender", "registration_days", "age", "cumulative_spend", "cumulative_quantity"]]
    y = features["is_silver"]
    if y.nunique() < 2 or y.value_counts().min() < 2:
        return None, None, "可用的銀卡與非銀卡樣本不足，無法訓練分類模型。"

    categorical = ["gender"]
    numeric = ["registration_days", "age", "cumulative_spend", "cumulative_quantity"]
    prep = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ("numeric", SimpleImputer(strategy="median"), numeric),
    ])
    model = Pipeline([("prep", prep), ("classifier", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42))])
    model.fit(x, y)
    return model, features, None


st.set_page_config(page_title="電商營運儀表板", page_icon="📊", layout="wide")
st.title("📊 電商營運儀表板")
page = st.sidebar.radio("頁面", ["1｜營收總覽", "2｜銀卡會員預測", "3｜訂單金額預測"])

try:
    orders, sales, customers = load_data()
except FileNotFoundError as exc:
    st.error(f"找不到資料檔：{exc.filename}。請確認 4 個 CSV 與 main.py 放在同一資料夾。")
    st.stop()

if page == "2｜銀卡會員預測":
    st.header("銀卡會員可能性預測")
    st.caption("輸入客戶資料與截至目前的購買累積狀況，估計該客戶最終成為銀卡會員的可能性。")
    model, training_data, error = train_membership_model()
    if error:
        st.warning(error)
        st.stop()

    c1, c2 = st.columns(2)
    with c1:
        gender_value = st.selectbox("性別", sorted(training_data["gender"].dropna().unique()))
        registration_value = st.date_input("註冊日期", value=pd.Timestamp.today().date())
        age_value = st.number_input("年齡", min_value=0, max_value=120, value=30, step=1)
    with c2:
        spend_value = st.number_input("曾購買的金額總數（NT$）", min_value=0.0, value=1000.0, step=500.0)
        quantity_value = st.number_input("曾購買的數量（件）", min_value=0, value=1, step=1)

    if st.button("預測是否可能成為銀卡會員", type="primary"):
        input_data = pd.DataFrame([{
            "gender": gender_value,
            "registration_days": max((pd.Timestamp.today().date() - registration_value).days, 0),
            "age": age_value,
            "cumulative_spend": spend_value,
            "cumulative_quantity": quantity_value,
        }])
        probability = model.predict_proba(input_data)[0][list(model.named_steps["classifier"].classes_).index(1)]
        if probability >= 0.5:
            st.success(f"模型預測：可能成為銀卡會員（估計機率 {probability:.1%}）")
        else:
            st.info(f"模型預測：目前較不可能成為銀卡會員（估計機率 {probability:.1%}）")
    st.caption("此結果是根據現有資料訓練的估計，僅供參考；資料中的會員級別代表最終狀態。")
    st.stop()

if page == "3｜訂單金額預測":
    st.header("訂單金額預測")
    st.caption("輸入訂單商品與數量等資訊，模型將依據歷史訂單估算商品金額。")
    amount_model, order_history, error = train_order_amount_model()
    if error:
        st.warning(error)
        st.stop()

    product_options = sales[["product_id", "product_name", "category"]].drop_duplicates("product_id").sort_values("product_id")
    product_label = dict(zip(product_options["product_id"], product_options["product_name"]))
    left, right = st.columns(2)
    with left:
        chosen_product = st.selectbox("商品", product_options["product_id"].tolist(), format_func=lambda value: product_label[value])
        chosen_quantity = st.number_input("購買數量", min_value=1, value=1, step=1)
        chosen_discount = st.slider("折扣比例", min_value=0.0, max_value=0.9, value=0.0, step=0.05)
    with right:
        chosen_shipping = st.number_input("運費（NT$）", min_value=0.0, value=120.0, step=10.0)
        st.write("預測內容：單一商品品項")

    if st.button("預測訂單金額", type="primary"):
        selected_product = product_options[product_options["product_id"] == chosen_product].iloc[0]
        sample = pd.DataFrame([{
            "product_id": chosen_product,
            "category": selected_product["category"],
            "item_count": chosen_quantity,
            "avg_discount": chosen_discount,
            "product_count": 1,
            "shipping_fee": chosen_shipping,
        }])
        estimated = max(float(amount_model.predict(sample)[0]), 0)
        st.success(f"預測商品金額：NT$ {estimated:,.0f}")
        st.caption("預測金額為商品明細金額估計，不含運費；結果根據歷史訂單推估，僅供參考。")
    st.stop()

st.caption("第 1 頁｜營收總覽")

years = sorted(sales["year"].dropna().unique().astype(int).tolist())
if not years:
    st.warning("目前沒有可用的訂單資料。")
    st.stop()

selected_year = st.selectbox("選擇年度", years, index=len(years) - 1)
year_sales = sales[sales["year"] == selected_year]
year_orders = orders[orders["order_date"].dt.year == selected_year]
annual_revenue = year_sales["subtotal"].sum()
order_count = year_orders["order_id"].nunique()
avg_order_revenue = annual_revenue / order_count if order_count else 0

metric_cols = st.columns(3)
metric_cols[0].metric("年度總營收", f"NT$ {annual_revenue:,.0f}")
metric_cols[1].metric("年度訂單數", f"{order_count:,}")
metric_cols[2].metric("平均訂單營收", f"NT$ {avg_order_revenue:,.0f}")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("每月營收趨勢")
    monthly = year_sales.groupby("month", as_index=False)["subtotal"].sum()
    month_range = pd.period_range(f"{selected_year}-01", f"{selected_year}-12", freq="M").astype(str)
    monthly = monthly.set_index("month").reindex(month_range, fill_value=0).rename_axis("month").reset_index()
    monthly["月份"] = pd.to_datetime(monthly["month"]).dt.strftime("%m月")
    fig_month = px.line(monthly, x="月份", y="subtotal", markers=True, labels={"subtotal": "營收 (NT$)"})
    fig_month.update_layout(xaxis_title=None, yaxis_title="營收 (NT$)", hovermode="x unified")
    st.plotly_chart(fig_month, use_container_width=True)

with right:
    st.subheader("以性別區分營收")
    gender = year_sales.copy()
    gender["gender"] = gender["gender"].fillna("未知")
    gender = gender.groupby("gender", as_index=False)["subtotal"].sum().sort_values("subtotal", ascending=False)
    fig_gender = px.bar(gender, x="gender", y="subtotal", color="gender", labels={"gender": "性別", "subtotal": "營收 (NT$)"})
    fig_gender.update_layout(xaxis_title=None, yaxis_title="營收 (NT$)", showlegend=False)
    st.plotly_chart(fig_gender, use_container_width=True)

st.subheader("以商品分類區分營收")
category = year_sales.copy()
category["category"] = category["category"].fillna("未分類")
category = category.groupby("category", as_index=False)["subtotal"].sum().sort_values("subtotal", ascending=False)
fig_category = px.bar(category, x="category", y="subtotal", color="category", labels={"category": "商品分類", "subtotal": "營收 (NT$)"})
fig_category.update_layout(xaxis_title=None, yaxis_title="營收 (NT$)", showlegend=False)
st.plotly_chart(fig_category, use_container_width=True)
