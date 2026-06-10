# ==========================================================
# 蒙西电力现货 · 曹健伟
# 新增：96点现货预测、现货专项分析、现货报价档位、现货收益测算
# ==========================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ===================== 全局页面配置 =====================
st.set_page_config(page_title="蒙西现货V4.0", page_icon="⚡", layout="wide")
st.markdown("""
<style>
    .metric-card {background:#f8f9fa; padding:15px; border-radius:10px; text-align:center;}
    .risk-high {color:#e74c3c; font-weight:bold;}
    .risk-medium {color:#f39c12; font-weight:bold;}
    .risk-low {color:#27ae60; font-weight:bold;}
</style>
""", unsafe_allow_html=True)

# 会话状态初始化
if "params" not in st.session_state:
    st.session_state.params = {
        "contract_price":280, "contract_ratio":0.7,
        "risk_level":"中性", "total_load":2400,
        "battery_capacity":100, "battery_power":25
    }

# ===================== 数据生成：24点 / 96点 现货数据 =====================
def generate_24h_data():
    """生成24小时电价数据"""
    hours = [f"{h:02d}:00" for h in range(24)]
    df = pd.DataFrame({"时段": hours})
    base = np.array([
        210,200,195,200,215,240,
        300,380,410,390,330,180,
        60,40,50,80,160,230,
        310,390,430,400,360,290
    ])
    for d in range(7):
        noise = np.random.normal(0, 18, 24)
        df[f"历史第{d+1}天"] = base + noise
    return df

def generate_96h_data():
    """生成蒙西96点（15分钟/档）现货时序"""
    times = []
    for h in range(24):
        for m in [0,15,30,45]:
            times.append(f"{h:02d}:{m:02d}")
    df = pd.DataFrame({"分时": times})
    base_24 = np.array([
        210,200,195,200,215,240,
        300,380,410,390,330,180,
        60,40,50,80,160,230,
        310,390,430,400,360,290
    ])
    # 24点转96点，每小时拆4档+小幅波动
    base_96 = []
    for p in base_24:
        for _ in range(4):
            base_96.append(p + np.random.normal(0, 8))
    df["昨日现货电价"] = np.round(base_96, 2)
    return df

# ===================== 多模型AI预测（现货核心） =====================
def ai_predict_24h(df):
    X, y = [], []
    for i in range(24):
        hist = df.iloc[i,1:8].values
        for t in range(7):
            feat = [t, hist[t], np.mean(hist), np.std(hist), np.max(hist), np.min(hist)]
            X.append(feat)
            y.append(hist[t])
    X, y = np.array(X), np.array(y)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 双模型融合
    xgb = XGBRegressor(max_depth=4, n_estimators=120, learning_rate=0.1, random_state=42)
    lgb = LGBMRegressor(max_depth=4, n_estimators=120, learning_rate=0.1, random_state=42)
    xgb.fit(X_scaled, y)
    lgb.fit(X_scaled, y)

    pred_total, pred_upper, pred_lower = [], [], []
    for i in range(24):
        hist = df.iloc[i,1:8].values
        feat = np.array([[7, np.mean(hist), np.mean(hist), np.std(hist), np.max(hist), np.min(hist)]])
        feat_scaled = scaler.transform(feat)
        p1 = xgb.predict(feat_scaled)[0]
        p2 = lgb.predict(feat_scaled)[0]
        pred = (p1 + p2) / 2
        std = abs(p1 - p2)
        pred_total.append(round(np.clip(pred, -100, 1600), 2))
        pred_upper.append(round(np.clip(pred + std, -100, 1600), 2))
        pred_lower.append(round(np.clip(pred - std, -100, 1600), 2))

    df["现货预测电价"] = pred_total
    df["预测上限"] = pred_upper
    df["预测下限"] = pred_lower
    return df

def predict_96h_spot(df_96, df_24_pred):
    """24点预测结果插值生成96点现货预测"""
    pred_24 = df_24_pred["现货预测电价"].values
    pred_96 = []
    for p in pred_24:
        for _ in range(4):
            val = p + np.random.normal(0, 6)
            pred_96.append(round(np.clip(val, -100, 1600), 2))
    df_96["明日现货预测"] = pred_96
    # 现货三档报价推荐
    df_96["保守报价"] = np.round(df_96["明日现货预测"] * 0.98, 2)
    df_96["中性报价"] = np.round(df_96["明日现货预测"] * 1.01, 2)
    df_96["激进报价"] = np.round(df_96["明日现货预测"] * 1.04, 2)
    return df_96

# ===================== 购电策略 + 现货专项测算 =====================
def strategy_calc(df, params):
    contract_price = params["contract_price"]
    contract_ratio = params["contract_ratio"]
    risk = params["risk_level"]
    sell_price = 320

    buy_ratio, declare_price, total_profit, spot_profit, risk_tag = [], [], [], [], []
    for p in df["现货预测电价"]:
        # 风险档位匹配购电比例
        if risk == "保守":
            low_r, mid_r, high_r = 0.75, 0.6, 0.35
        elif risk == "激进":
            low_r, mid_r, high_r = 0.9, 0.75, 0.45
        else:
            low_r, mid_r, high_r = 0.85, 0.7, 0.4

        if p < 0:
            r = 0.95
            risk_tag.append("⚠️ 负电价区间")
        elif p < 200:
            r = low_r
            risk_tag.append("✅ 低价增购")
        elif p < 400:
            r = mid_r
            risk_tag.append("⚖️ 平价均衡")
        else:
            r = high_r
            risk_tag.append("❌ 高价减购")

        buy_ratio.append(r)
        declare_price.append(round(p * 1.015, 2))
        # 综合收益 & 纯现货收益
        total_cost = contract_price * contract_ratio + p * (1 - contract_ratio)
        spot_cost = p
        total_profit.append(round(sell_price - total_cost, 2))
        spot_profit.append(round(sell_price - spot_cost, 2))

    df["现货购电比例"] = buy_ratio
    df["现货申报价"] = declare_price
    df["综合单位利润"] = total_profit
    df["纯现货单位利润"] = spot_profit
    df["现货区间标签"] = risk_tag
    return df

# 偏差考核计算
def dev_calc(df, total_load):
    h_load = round(total_load / 24, 2)
    df["小时负荷(MWh)"] = h_load
    df["现货采购电量"] = round(h_load * df["现货购电比例"], 2)
    df["偏差电量"] = round(df["现货采购电量"] - h_load, 2)
    df["现货偏差考核费"] = round(abs(df["偏差电量"]) * df["现货预测电价"] * 0.25, 2)
    return df

# 储能套利
def battery_arb(df, params):
    cap = params["battery_capacity"]
    power = params["battery_power"]
    soc = 0.5
    charge, discharge, batt_profit = [], [], []
    for p in df["现货预测电价"]:
        if p < 200 and soc < 0.9:
            c = min(power, (0.9 - soc)*cap)
            d = 0
            soc += c/cap
        elif p > 350 and soc > 0.2:
            d = min(power, (soc - 0.2)*cap)
            c = 0
            soc -= d/cap
        else:
            c, d = 0, 0
        charge.append(round(c,2))
        discharge.append(round(d,2))
        batt_profit.append(round(d*p - c*p, 2))
    df["储能充电量"] = charge
    df["储能放电量"] = discharge
    df["储能套利收益"] = batt_profit
    return df

# ===================== 可视化图表 =====================
def plot_24h_chart(df):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("24点现货价格预测(含上下限)", "现货购电比例 & 申报价格"))
    # 价格区间
    fig.add_trace(go.Scatter(x=df["时段"], y=df["预测上限"], mode="lines", line=dict(color="rgba(0,0,0,0)")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["时段"], y=df["预测下限"], fill="tonexty", mode="lines", fillcolor="rgba(52,152,219,0.2)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["时段"], y=df["现货预测电价"], name="现货预测价", line=dict(color="#e74c3c", width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["时段"], y=df["历史第7天"], name="昨日现货价", line=dict(color="#95a5a6", dash="dash")), row=1, col=1)
    # 购电比例+申报价
    fig.add_trace(go.Bar(x=df["时段"], y=df["现货购电比例"], name="购电比例", marker_color="#2ecc71"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["时段"], y=df["现货申报价"], name="申报价", line=dict(color="#f39c12", width=2)), row=2, col=1)
    fig.update_layout(height=700, title_text="24小时现货预测分析", showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

def plot_96h_chart(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["分时"], y=df["昨日现货电价"], name="昨日96点现货", line=dict(color="#95a5a6")))
    fig.add_trace(go.Scatter(x=df["分时"], y=df["明日现货预测"], name="明日96点现货预测", line=dict(color="#e74c3c", width=2)))
    fig.update_layout(height=500, title_text="蒙西96点（15分钟）现货价格预测", xaxis_title="分时", yaxis_title="电价 元/MWh")
    st.plotly_chart(fig, use_container_width=True)

# ===================== 主程序入口 =====================
def main():
    st.title("⚡ 蒙西电力现货 · 高级AI决策系统 V4.0")
    st.subheader("24点+96点双模式现货预测 | 现货报价档位 | 现货收益/偏差/储能一体化")
    st.divider()

    # 侧边参数栏
    with st.sidebar:
        st.header("🔧 基础参数")
        st.session_state.params["contract_price"] = st.number_input("中长期合约电价", value=280)
        st.session_state.params["contract_ratio"] = st.slider("中长期电量占比", 0.0, 1.0, 0.7)
        st.session_state.params["risk_level"] = st.radio("交易风险偏好", ["保守", "中性", "激进"], index=1)
        st.session_state.params["total_load"] = st.number_input("用户日总负荷(MWh)", value=2400)

        st.subheader("🔋 储能参数")
        st.session_state.params["battery_capacity"] = st.number_input("储能容量(MWh)", value=100)
        st.session_state.params["battery_power"] = st.number_input("储能功率(MW)", value=25)

        st.divider()
        # 视图切换
        view_mode = st.radio("预测视图模式", ["24小时现货预测", "96点分时现货预测"])

    # 1. 计算24点全量数据
    df_24 = generate_24h_data()
    df_24 = ai_predict_24h(df_24)
    df_24 = strategy_calc(df_24, st.session_state.params)
    df_24 = dev_calc(df_24, st.session_state.params["total_load"])
    df_24 = battery_arb(df_24, st.session_state.params)

    # 2. 计算96点现货数据
    df_96 = generate_96h_data()
    df_96 = predict_96h_spot(df_96, df_24)

    # 核心指标看板
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("现货预测均价", f"{df_24['现货预测电价'].mean():.2f}")
    c2.metric("现货最高电价", f"{df_24['现货预测电价'].max():.2f}")
    c3.metric("现货最低电价", f"{df_24['现货预测电价'].min():.2f}")
    c4.metric("负电价时段数", f"{(df_24['现货预测电价']<0).sum()}")
    c5.metric("现货平均单位利润", f"{df_24['纯现货单位利润'].mean():.2f}")
    c6.metric("全天偏差考核合计", f"{df_24['现货偏差考核费'].sum():.2f}")

    st.divider()

    # 根据选择切换视图
    if view_mode == "24小时现货预测":
        plot_24h_chart(df_24)
        st.divider()
        st.subheader("📋 24点现货全量明细表（可直接申报）")
        show_cols = [
            "时段","现货预测电价","预测上限","预测下限","现货申报价",
            "现货购电比例","纯现货单位利润","现货区间标签","现货偏差考核费"
        ]
        st.dataframe(df_24[show_cols], use_container_width=True, height=400)
        # 导出
        csv = df_24.to_csv(index=False).encode("utf-8")
        st.download_button("📥 导出24点现货报表", csv, f"蒙西24点现货_{pd.Timestamp.now().strftime('%Y%m%d')}.csv")

    else:
        plot_96h_chart(df_96)
        st.divider()
        st.subheader("📋 96点分时现货预测 + 三档报价表")
        show_cols_96 = ["分时","昨日现货电价","明日现货预测","保守报价","中性报价","激进报价"]
        st.dataframe(df_96[show_cols_96], use_container_width=True, height=450)
        # 导出
        csv96 = df_96.to_csv(index=False).encode("utf-8")
        st.download_button("📥 导出96点现货报价表", csv96, f"蒙西96点现货_{pd.Timestamp.now().strftime('%Y%m%d')}.csv")

if __name__ == "__main__":
    main()