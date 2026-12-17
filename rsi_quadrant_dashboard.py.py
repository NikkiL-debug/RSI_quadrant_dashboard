import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from yahooquery import Ticker

# =============================================================================
# 1. 页面配置与极简浅色风格（复刻原图视觉）
# =============================================================================
st.set_page_config(
    page_title="Nikki RSI 四象限动量与止损体检看板",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F6F5F0;
        color: #2B2B2B;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1480px;
    }
    .panel-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 12px 16px 6px 16px;
        background: #FFFFFF;
        border: 1px solid #E7E4DC;
        border-bottom: none;
        border-radius: 12px 12px 0 0;
    }
    .panel-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #1F2328;
        letter-spacing: 0.02em;
    }
    .panel-etf {
        font-family: 'SFMono-Regular', Consolas, monospace;
        font-size: 0.85rem;
        color: #6B7280;
    }
    .panel-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 16px 12px 16px;
        background: #FFFFFF;
        border: 1px solid #E7E4DC;
        border-top: none;
        border-radius: 0 0 12px 12px;
        margin-bottom: 18px;
        font-size: 0.82rem;
        color: #6B7280;
    }
    .checkup-card {
        background: #FFFFFF;
        border: 1px solid #E7E4DC;
        border-radius: 12px;
        padding: 18px 20px;
        margin-top: 8px;
    }
    .metric-box {
        background: #FAF9F5;
        border: 1px solid #ECE9E1;
        border-radius: 8px;
        padding: 10px 14px;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #6B7280;
        margin-bottom: 3px;
    }
    .metric-value {
        font-size: 1.18rem;
        font-weight: 700;
        color: #1F2328;
        font-family: 'SFMono-Regular', Consolas, monospace;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #6B7280;
        margin-top: 2px;
    }
    .verdict-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 2. 标的池定义（基于 nikki macro web_Gemini.py 的 HIERARCHY 重组）
# =============================================================================
PANELS = [
    {
        "id": "ai_hw",
        "title": "① AI 硬件与算力链",
        "benchmark": "SMH",
        "tickers": [
            "NVDA", "AVGO", "MU", "ARM", "TSM", "INTC",
            "WDC", "STX", "AMAT", "LRCX", "MRVL", "COHR",
            "LITE", "FN", "AAOI", "CRDO", "ALAB", "SMCI",
            "DELL", "HPE", "VRT", "ANET", "ETN", "HUBB",
        ],
    },
    {
        "id": "ai_sw",
        "title": "② 互联网与软件应用",
        "benchmark": "IGV",
        "tickers": [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA",
            "ORCL", "PLTR", "NOW", "CRM", "SNOW", "MDB",
            "DDOG", "CRWD", "NET", "VEEV", "PATH", "AI",
            "CRWV", "QCOM", "AKAM", "DBX",
        ],
    },
    {
        "id": "space",
        "title": "③ 商业航天与国防科技",
        "benchmark": "ITA",
        "tickers": [
            "RKLB", "LUNR", "PL", "VELO", "PLTR", "AVAV",
            "RCAT", "ASTS", "LHX", "IRDM", "ATI", "BWXT", "HWM",
        ],
    },
    {
        "id": "robotics",
        "title": "④ 机器人与具身智能",
        "benchmark": "BOTZ",
        "tickers": [
            "SYM", "SERV", "ISRG", "SYK", "MDT", "TER",
            "GXO", "AME", "PH", "ROK", "MOG-A", "ON",
            "ADI", "MBLY", "AMBA", "TEL", "APH", "KEYS",
        ],
    },
    {
        "id": "energy",
        "title": "⑤ 核电与能源基建",
        "benchmark": "XLU",
        "tickers": [
            "URA", "CCJ", "SMR", "OKLO", "BWXT", "VST",
            "CEG", "NEE", "DUK", "ETN", "BE", "GWW", "CAT",
        ],
    },
    {
        "id": "web3_macro",
        "title": "⑥ 加密 RWA、金属与 TechBio",
        "benchmark": "IBIT",
        "tickers": [
            "MSTR", "WGMI", "BMNR", "FIGR", "CRCL", "GLXY", "HOOD",
            "GLD", "NEM", "GOLD", "COPX", "FCX", "SCCO",
            "XBI", "TEM", "RXRX", "ABSI",
        ],
    },
]

CACHE_TTL = 1800
BATCH_SIZE = 25
BATCH_SLEEP = 0.25
STALE_MAX_DAYS = 5


def get_optional_proxy():
    """云端默认直连；本地如需代理可在环境变量或 secrets.toml 中设置 PROXY_URL。"""
    proxy = os.environ.get("PROXY_URL") or os.environ.get("HTTPS_PROXY") or ""
    if not proxy:
        try:
            proxy = st.secrets.get("PROXY_URL", "")
        except Exception:
            proxy = ""
    return {"http": proxy, "https": proxy} if proxy else None


# =============================================================================
# 3. 数据拉取与复权清洗（复用 normalize_bar_index 思路）
# =============================================================================
def normalize_bar_index(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    if getattr(idx, "nlevels", 1) != 2:
        return df
    stamp = pd.DatetimeIndex(pd.to_datetime(list(idx.get_level_values(1))))
    if stamp.tz is not None:
        stamp = stamp.tz_localize(None)
    df = df.copy()
    df.index = pd.MultiIndex.from_arrays(
        [idx.get_level_values(0), stamp.normalize()],
        names=["symbol", "date"],
    )
    return df


@st.cache_data(ttl=CACHE_TTL, show_spinner="📡 正在同步美股 OHLCV 数据并计算 Wilder RSI / ATR...")
def fetch_ohlcv_data(all_symbols: tuple) -> dict:
    proxies = get_optional_proxy()
    symbols = sorted(set(all_symbols))
    all_hist = []

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            kwargs = {"proxies": proxies} if proxies else {}
            t = Ticker(batch, **kwargs)
            hist = t.history(period="6mo", interval="1d")
            if isinstance(hist, pd.DataFrame) and not hist.empty:
                if getattr(hist.index, "nlevels", 1) == 2:
                    all_hist.append(normalize_bar_index(hist))
                    time.sleep(BATCH_SLEEP)
        except Exception as e:
            print(f"[fetch_ohlcv_data] 跳过批次 {batch[:3]}... 原因: {e}")

    if not all_hist:
        return {}

    hist_full = pd.concat(all_hist)
    hist_full = hist_full[~hist_full.index.duplicated(keep="last")].sort_index()

    # 最新交易日，用于剔除退市/长期停牌残影
    latest_date = hist_full.index.get_level_values(1).max()
    ohlcv_map = {}

    for sym, sub in hist_full.groupby(level=0):
        sub = sub.droplevel(0).sort_index()
        if "close" not in sub.columns or sub["close"].dropna().empty:
            continue
        last_valid = sub["close"].last_valid_index()
        if last_valid is None or (latest_date - last_valid).days > STALE_MAX_DAYS:
            continue

        # 使用 adjclose/close 比例对 OHLC 做前复权校正，防止拆股造成假跳空
        if "adjclose" in sub.columns and sub["adjclose"].notna().any():
            ratio = (sub["adjclose"] / sub["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        else:
            ratio = pd.Series(1.0, index=sub.index)

        clean = pd.DataFrame(index=sub.index)
        clean["open"] = sub["open"] * ratio
        clean["high"] = sub["high"] * ratio
        clean["low"] = sub["low"] * ratio
        clean["close"] = sub["close"] * ratio
        clean["volume"] = sub["volume"].fillna(0)
        clean = clean.dropna(subset=["open", "high", "low", "close"])

        if len(clean) >= 30:
            ohlcv_map[sym] = clean

    return ohlcv_map


# =============================================================================
# 4. Wilder RSI & Wilder ATR 精确计算引擎
# =============================================================================
def wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    s = close.dropna()
    if len(s) < period + 2:
        return pd.Series(dtype=float, index=close.index)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = pd.Series(np.nan, index=s.index)
    avg_loss = pd.Series(np.nan, index=s.index)
    avg_gain.iloc[period] = gain.iloc[1 : period + 1].mean()
    avg_loss.iloc[period] = loss.iloc[1 : period + 1].mean()

    for i in range(period + 1, len(s)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi[(avg_loss == 0) & (avg_gain > 0)] = 100.0
    rsi[(avg_loss == 0) & (avg_gain == 0)] = 50.0
    return rsi.reindex(close.index)


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1).dropna()

    if len(tr) < period + 1:
        return pd.Series(dtype=float, index=df.index)

    atr = pd.Series(np.nan, index=tr.index)
    atr.iloc[period - 1] = tr.iloc[:period].mean()
    for i in range(period, len(tr)):
        atr.iloc[i] = (atr.iloc[i - 1] * (period - 1) + tr.iloc[i]) / period
    return atr.reindex(df.index)


@st.cache_data(ttl=CACHE_TTL)
def compute_snapshot(ohlcv_map: dict) -> pd.DataFrame:
    rows = []
    for sym, df in ohlcv_map.items():
        rsi5 = wilder_rsi(df["close"], 5)
        rsi14 = wilder_rsi(df["close"], 14)
        atr14 = wilder_atr(df, 14)
        if rsi5.dropna().shape[0] < 6 or rsi14.dropna().empty or atr14.dropna().empty:
            continue

        r5_now = float(rsi5.iloc[-1])
        r5_5d = float(rsi5.iloc[-6])
        r14_now = float(rsi14.iloc[-1])
        delta_r5 = r5_now - r5_5d
        close_now = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2])
        chg_pct = (close_now / prev_close - 1.0) * 100.0

        rows.append(
            {
                "Ticker": sym,
                "Close": close_now,
                "Chg_Pct": chg_pct,
                "RSI5": r5_now,
                "RSI14": r14_now,
                "Delta_RSI5": delta_r5,
                "Abs_Delta_RSI5": abs(delta_r5),
                "ATR14": float(atr14.iloc[-1]),
            }
        )
    return pd.DataFrame(rows).set_index("Ticker") if rows else pd.DataFrame()


# =============================================================================
# 5. 标签防重叠算法 + 四象限气泡图绘制
# =============================================================================
def repel_labels(xs, ys, labels, x_bounds=(3, 97), y_bounds=(14, 86), iterations=45):
    """轻量级排斥力算法，减少密集区 Ticker 标签重叠。"""
    n = len(xs)
    lx = np.array(xs, dtype=float)
    ly = np.array(ys, dtype=float) + 3.2  # 初始放在气泡正上方
    ax = np.array(xs, dtype=float)
    ay = np.array(ys, dtype=float)
    widths = np.array([len(lbl) * 1.45 + 2.4 for lbl in labels], dtype=float)
    height = 3.6

    for _ in range(iterations):
        # 标签间互相排斥
        for i in range(n):
            for j in range(i + 1, n):
                dx = lx[i] - lx[j]
                dy = ly[i] - ly[j]
                min_dx = (widths[i] + widths[j]) * 0.55
                min_dy = height
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_x = (min_dx - abs(dx)) * 0.22 * (1 if dx >= 0 else -1)
                    push_y = (min_dy - abs(dy)) * 0.35 * (1 if dy >= 0 else -1)
                    if abs(dx) < 0.01:
                        push_x = 0.6 if i % 2 == 0 else -0.6
                    lx[i] += push_x
                    lx[j] -= push_x
                    ly[i] += push_y
                    ly[j] -= push_y

        # 轻微拉回锚点，避免标签飘太远
        lx += (ax - lx) * 0.06
        ly += ((ay + 2.8) - ly) * 0.06

        # 边界约束
        lx = np.clip(lx, x_bounds[0], x_bounds[1])
        ly = np.clip(ly, y_bounds[0], y_bounds[1])

    return lx, ly


def assign_color(rsi5: float, rsi14: float) -> str:
    if rsi14 >= 40 and rsi5 >= 50:
        return "#4E8B67"   # 右上：右侧主升绿
    if rsi14 >= 40 and rsi5 < 50:
        return "#4B749F"   # 左上：多头回踩蓝
    if rsi14 < 40 and rsi5 >= 50:
        return "#C28B4E"   # 右下：超跌反抽琥珀
    return "#B64D4D"       # 左下：空头钝化红


def build_quadrant_figure(panel: dict, snap: pd.DataFrame, selected_ticker: str):
    bench = panel["benchmark"]
    tickers = [t for t in panel["tickers"] if t in snap.index]
    has_bench = bench in snap.index

    df_sub = snap.loc[tickers].copy() if tickers else pd.DataFrame()
    fig = go.Figure()

    # 1. 背景色带与四象限分区
    # 左下+右下：跌破40空头钝化禁区（浅粉红）
    fig.add_shape(
        type="rect", x0=0, x1=100, y0=10, y1=40,
        fillcolor="rgba(217, 83, 79, 0.06)", line_width=0, layer="below",
    )
    # 30 以下极弱区加深一层
    fig.add_shape(
        type="rect", x0=0, x1=100, y0=10, y1=30,
        fillcolor="rgba(217, 83, 79, 0.05)", line_width=0, layer="below",
    )
    # 右上：右侧主升共振区（极浅绿）
    fig.add_shape(
        type="rect", x0=50, x1=100, y0=40, y1=90,
        fillcolor="rgba(78, 139, 103, 0.06)", line_width=0, layer="below",
    )
    # 布朗牛市 40-50 黄金回踩支撑带
    fig.add_shape(
        type="rect", x0=0, x1=100, y0=40, y1=50,
        fillcolor="rgba(78, 139, 103, 0.08)", line_width=0, layer="below",
    )

    # 十字虚线 X=50, Y=40
    fig.add_vline(x=50, line_dash="dash", line_color="#9CA3AF", line_width=1.2)
    fig.add_hline(y=40, line_dash="dash", line_color="#9CA3AF", line_width=1.2)

    # 象限角标与支撑带标注
    corner_texts = [
        dict(x=2, y=87, text="左上 · 多头回踩蓄势 (RSI14≥40)", color="#525866", xanchor="left"),
        dict(x=98, y=87, text="右上 · 右侧主升共振 (RSI14≥40, RSI5≥50)", color="#2F6F4E", xanchor="right"),
        dict(x=2, y=13, text="左下 · 跌破40空头钝化禁区 (严禁左侧接飞刀)", color="#B84A4A", xanchor="left"),
        dict(x=98, y=13, text="右下 · 弱势超跌反抽测试阻力", color="#7B808C", xanchor="right"),
        dict(x=98, y=42.2, text="▲ 布朗牛市 40–50 黄金回踩支撑带", color="#6F8C78", xanchor="right"),
    ]
    for c in corner_texts:
        fig.add_annotation(
            x=c["x"], y=c["y"], text=c["text"], showarrow=False,
            xanchor=c["xanchor"], yanchor="middle",
            font=dict(size=10.5, color=c["color"], family="sans-serif"),
        )

    # 2. 个股气泡散点
    all_xs, all_ys, all_labels, is_bench_flags = [], [], [], []

    if not df_sub.empty:
        sizes = np.clip(df_sub["Abs_Delta_RSI5"].values * 0.55 + 10, 10, 28)
        colors = [assign_color(r.RSI5, r.RSI14) for _, r in df_sub.iterrows()]
        line_widths = [2.4 if t == selected_ticker else 1.0 for t in df_sub.index]
        line_colors = ["#111827" if t == selected_ticker else "rgba(255,255,255,0.85)" for t in df_sub.index]

        hover_texts = [
            (
                f"<b>{t}</b> ({r.Close:.2f}, {r.Chg_Pct:+.2f}%)<br>"
                f"Wilder RSI(5): {r.RSI5:.1f} (5日Δ: {r.Delta_RSI5:+.1f})<br>"
                f"Wilder RSI(14): {r.RSI14:.1f}<br>"
                f"ATR(14): {r.ATR14:.2f}"
            )
            for t, r in df_sub.iterrows()
        ]

        fig.add_trace(
            go.Scatter(
                x=df_sub["RSI5"],
                y=df_sub["RSI14"],
                mode="markers",
                customdata=df_sub.index.values,
                hovertemplate="%{text}<extra></extra>",
                text=hover_texts,
                marker=dict(
                    size=sizes,
                    color=colors,
                    opacity=0.88,
                    line=dict(width=line_widths, color=line_colors),
                ),
                showlegend=False,
            )
        )
        all_xs.extend(df_sub["RSI5"].tolist())
        all_ys.extend(df_sub["RSI14"].tolist())
        all_labels.extend(df_sub.index.tolist())
        is_bench_flags.extend([False] * len(df_sub))

    # 3. 基准 ETF 锚点（黑色实心 + 外圈虚线环）
    if has_bench:
        br = snap.loc[bench]
        # 外圈虚线环效果
        fig.add_trace(
            go.Scatter(
                x=[br["RSI5"]], y=[br["RSI14"]],
                mode="markers", hoverinfo="skip",
                marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(width=1.6, color="#222222")),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[br["RSI5"]], y=[br["RSI14"]],
                mode="markers",
                customdata=[bench],
                hovertemplate=(
                    f"<b>基准 ETF: {bench}</b> ({br['Close']:.2f}, {br['Chg_Pct']:+.2f}%)<br>"
                    f"RSI(5): {br['RSI5']:.1f} (5日Δ: {br['Delta_RSI5']:+.1f})<br>"
                    f"RSI(14): {br['RSI14']:.1f}<extra></extra>"
                ),
                marker=dict(size=13, color="#222222", line=dict(width=1.5, color="#FFFFFF")),
                showlegend=False,
            )
        )
        all_xs.append(float(br["RSI5"]))
        all_ys.append(float(br["RSI14"]))
        all_labels.append(bench)
        is_bench_flags.append(True)

    # 4. 防重叠标签
    if all_xs:
        lx, ly = repel_labels(all_xs, all_ys, all_labels)
        for x0, y0, x1, y1, lbl, is_b in zip(all_xs, all_ys, lx, ly, all_labels, is_bench_flags):
            is_sel = lbl == selected_ticker
            if is_b:
                bg, fg, border = "#FFFFFF", "#B84A4A", "#B84A4A"
            elif is_sel:
                bg, fg, border = "#111827", "#FFFFFF", "#111827"
            else:
                bg, fg, border = "rgba(255,255,255,0.85)", "#374151", "rgba(209,213,219,0.7)"

            fig.add_annotation(
                x=x0, y=y0, ax=x1, ay=y1,
                xref="x", yref="y", axref="x", ayref="y",
                text=f"<b>{lbl}</b>" if (is_b or is_sel) else lbl,
                showarrow=True, arrowhead=0, arrowwidth=0.8,
                arrowcolor="rgba(156,163,175,0.5)",
                bgcolor=bg, bordercolor=border, borderwidth=1, borderpad=2,
                font=dict(size=9.5, color=fg, family="SFMono-Regular, Consolas, monospace"),
            )

    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=430,
        margin=dict(l=48, r=18, t=12, b=46),
        clickmode="event+select",
        dragmode=False,
        xaxis=dict(
            title="横轴: Wilder RSI(5) 短周期资金爆发力 (0–100，气泡面积 = |5日 ΔRSI5|)",
            title_font=dict(size=11, color="#6B7280"),
            range=[0, 100], dtick=20,
            gridcolor="#F1EFEA", zeroline=False,
            tickfont=dict(size=10, color="#9CA3AF"),
        ),
        yaxis=dict(
            title="纵轴: Wilder RSI(14) 布朗中期趋势区间",
            title_font=dict(size=11, color="#6B7280"),
            range=[10, 90], dtick=10,
            gridcolor="#F1EFEA", zeroline=False,
            tickfont=dict(size=10, color="#9CA3AF"),
        ),
    )

    right_side_cnt = int(((df_sub["RSI14"] >= 40) & (df_sub["RSI5"] >= 50)).sum()) if not df_sub.empty else 0
    total_cnt = len(df_sub)
    return fig, right_side_cnt, total_cnt


# =============================================================================
# 6. 下方 25 日 K 线与止损体检面板
# =============================================================================
def render_stop_loss_checkup(ticker: str, ohlcv_map: dict, snap: pd.DataFrame):
    if ticker not in ohlcv_map or ticker not in snap.index:
        st.info("暂无该标的的完整 K 线数据。")
        return

    df = ohlcv_map[ticker].copy()
    df["MA20"] = df["close"].rolling(20).mean()
    df["ATR14"] = wilder_atr(df, 14)
    df["RSI5"] = wilder_rsi(df["close"], 5)
    df["RSI14"] = wilder_rsi(df["close"], 14)
    # 吊灯追踪止损：近10日最高价 - 2 * ATR14
    df["Chandelier"] = df["high"].rolling(10).max() - 2.0 * df["ATR14"]
    df["SwingLow10"] = df["low"].rolling(10).min()

    df25 = df.tail(25).copy()
    last = df.iloc[-1]
    srow = snap.loc[ticker]

    close_now = float(last["close"])
    atr_now = float(last["ATR14"])
    atr_pct = (atr_now / close_now) * 100.0
    ma20_now = float(last["MA20"]) if pd.notna(last["MA20"]) else np.nan
    swing_low = float(last["SwingLow10"])
    chandelier = float(last["Chandelier"])

    # 实战硬止损位逻辑：
    # 1) 若吊灯止损已高于现价（说明刚跌破），退回现价 - 2*ATR 作为新防守参考
    effective_atr_stop = chandelier if chandelier < close_now else (close_now - 2.0 * atr_now)
    # 2) 在 ATR 追踪线与 10日结构低点 中取较紧防守位，但不超过 现价 - 1*ATR（防噪音扫损）
    raw_hard_stop = max(effective_atr_stop, swing_low)
    hard_stop = min(raw_hard_stop, close_now - 1.0 * atr_now)
    stop_dist_pct = (close_now - hard_stop) / close_now * 100.0
    # 1% 账户风险倒推单票仓位上限
    pos_cap_1pct = min(100.0, 1.0 / max(stop_dist_pct / 100.0, 0.005))

    # 体检状态诊断
    r5, r14 = float(srow["RSI5"]), float(srow["RSI14"])
    if r14 >= 40 and r5 >= 50:
        verdict = "🟢 右侧主升共振 · 顺势持有"
        v_bg, v_fg = "#E6F4EA", "#1E6B3A"
        advice = f"中期多头区间且短周期动能占优。建议以 ATR 追踪线 (${effective_atr_stop:.2f}) 随新高上移保护利润。"
    elif r14 >= 40 and r5 < 50:
        verdict = "🔵 多头回踩蓄势 · 关注黄金支撑"
        v_bg, v_fg = "#E8F0FE", "#1D4ED8"
        advice = f"处于 RSI(14)≥40 牛市结构内的短线回踩。重点观察 10日结构低点 (${swing_low:.2f}) 与 MA20 (${ma20_now:.2f}) 企稳。"
    elif r14 < 40 and r5 >= 50:
        verdict = "🟡 弱势超跌反抽 · 慎追高"
        v_bg, v_fg = "#FEF3C7", "#92400E"
        advice = "中期仍在 40 线下方的空头区间，短线反抽大概率测试阻力。若参与博弈，严守 10日低点止损。"
    else:
        verdict = "🔴 空头钝化禁区 · 严禁左侧接飞刀"
        v_bg, v_fg = "#FEE2E2", "#B91C1C"
        advice = "中期趋势已破 40 且短周期无承接动能，建议观望，等待重新站回 RSI(14)≥40 再考虑右侧介入。"

    st.markdown('<div class="checkup-card">', unsafe_allow_html=True)
    h1, h2 = st.columns([3, 2])
    with h1:
        st.markdown(
            f"### 🔍 {ticker} — 25 日 K 线与止损体检 &nbsp; "
            f"<span class='verdict-pill' style='background:{v_bg};color:{v_fg};'>{verdict}</span>",
            unsafe_allow_html=True,
        )
        st.caption(advice)
    with h2:
        # 快捷切换下拉框（配合点击气泡使用）
        all_avail = sorted(snap.index.tolist())
        picked = st.selectbox(
            "或直接检索切换标的",
            options=all_avail,
            index=all_avail.index(ticker),
            key="manual_ticker_select",
        )
        if picked != ticker:
            st.session_state["selected_ticker"] = picked
            st.rerun()

    # 指标卡片行
    m1, m2, m3, m4, m5 = st.columns(5)
    cards = [
        (m1, "最新价 / 日涨跌", f"${close_now:.2f}", f"{srow['Chg_Pct']:+.2f}% | MA20: ${ma20_now:.2f}"),
        (m2, "Wilder RSI(5) / RSI(14)", f"{r5:.1f} / {r14:.1f}", f"5日 ΔRSI(5): {srow['Delta_RSI5']:+.1f}"),
        (m3, "ATR(14) 波动幅度", f"${atr_now:.2f}", f"日均振幅约 {atr_pct:.2f}%"),
        (m4, "建议硬止损位", f"${hard_stop:.2f}", f"距现价 -{stop_dist_pct:.2f}% (10日低: ${swing_low:.2f})"),
        (m5, "1% 风险参考仓位上限", f"{pos_cap_1pct:.1f}%", "按总资金单笔最大回撤 1% 倒推"),
    ]
    for col, label, val, sub in cards:
        col.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 25 日 K 线 + 成交量 + 三道防线
    x_dates = df25.index.strftime("%m-%d")
    fig_k = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.04, row_heights=[0.74, 0.26],
    )

    fig_k.add_trace(
        go.Candlestick(
            x=x_dates,
            open=df25["open"], high=df25["high"],
            low=df25["low"], close=df25["close"],
            increasing_line_color="#2E8B57", decreasing_line_color="#C94A4A",
            increasing_fillcolor="#2E8B57", decreasing_fillcolor="#C94A4A",
            name="25日 K线",
        ),
        row=1, col=1,
    )

    fig_k.add_trace(
        go.Scatter(
            x=x_dates, y=df25["MA20"], mode="lines",
            line=dict(color="#D97706", width=1.6), name="MA20 生命线",
        ),
        row=1, col=1,
    )
    fig_k.add_trace(
        go.Scatter(
            x=x_dates, y=df25["Chandelier"], mode="lines",
            line=dict(color="#DC2626", width=1.4, dash="dot"), name="ATR 追踪止损 (2×ATR)",
        ),
        row=1, col=1,
    )
    fig_k.add_hline(
        y=hard_stop, row=1, col=1,
        line_dash="dash", line_color="#991B1B", line_width=1.2,
        annotation_text=f"建议硬止损 ${hard_stop:.2f} (-{stop_dist_pct:.1f}%)",
        annotation_position="bottom right",
        annotation_font=dict(size=10.5, color="#991B1B"),
    )

    vol_colors = [
        "rgba(46,139,87,0.45)" if c >= o else "rgba(201,74,74,0.45)"
        for o, c in zip(df25["open"], df25["close"])
    ]
    fig_k.add_trace(
        go.Bar(x=x_dates, y=df25["volume"], marker_color=vol_colors, name="成交量", showlegend=False),
        row=2, col=1,
    )

    fig_k.update_layout(
        height=400,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=20, b=30),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        hovermode="x unified",
    )
    fig_k.update_xaxes(type="category", gridcolor="#F1EFEA", tickfont=dict(size=10))
    fig_k.update_yaxes(gridcolor="#F1EFEA", tickfont=dict(size=10))

    st.plotly_chart(fig_k, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# 7. 主流程渲染
# =============================================================================
top_l, top_r = st.columns([4, 2])
with top_l:
    st.markdown("## 📊 Wilder RSI 趋势与动量四象限看板")
    st.caption("横轴 RSI(5) 看短周期资金爆发，纵轴 RSI(14) 看布朗中期趋势；点击任意气泡即可在底部查看 25 日 K 线与止损体检。")
with top_r:
    panel_titles = [p["title"] for p in PANELS]
    selected_titles = st.multiselect(
        "选择展示板块",
        options=panel_titles,
        default=panel_titles[:4],
    )
    if st.button("🔄 刷新实时行情", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

active_panels = [p for p in PANELS if p["title"] in selected_titles]
if not active_panels:
    st.warning("请至少选择一个板块。")
    st.stop()

# 汇总所需标的
all_needed = set()
for p in active_panels:
    all_needed.update(p["tickers"])
    all_needed.add(p["benchmark"])

ohlcv_map = fetch_ohlcv_data(tuple(sorted(all_needed)))
if not ohlcv_map:
    st.error("未能获取到行情数据，请稍后重试或检查网络配置。")
    st.stop()

snap = compute_snapshot(ohlcv_map)
if snap.empty:
    st.error("指标计算结果为空，请检查数据源。")
    st.stop()

# 初始化默认选中标的
if "selected_ticker" not in st.session_state or st.session_state["selected_ticker"] not in snap.index:
    st.session_state["selected_ticker"] = "NVDA" if "NVDA" in snap.index else snap.index[0]
if "last_chart_sel" not in st.session_state:
    st.session_state["last_chart_sel"] = {}

# 双列渲染四象限卡片
for row_idx in range(0, len(active_panels), 2):
    cols = st.columns(2, gap="medium")
    for col_idx in range(2):
        idx = row_idx + col_idx
        if idx >= len(active_panels):
            break
        panel = active_panels[idx]
        bench = panel["benchmark"]
        with cols[col_idx]:
            if bench in snap.index:
                br = snap.loc[bench]
                etf_text = f"{bench} RSI(5)={br['RSI5']:.1f} · RSI(14)={br['RSI14']:.1f}"
            else:
                etf_text = f"{bench} 暂无数据"

            st.markdown(
                f"""
                <div class="panel-header">
                    <span class="panel-title">{panel['title']}</span>
                    <span class="panel-etf">{etf_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig, right_cnt, total_cnt = build_quadrant_figure(
                panel, snap, st.session_state["selected_ticker"]
            )
            chart_key = f"quad_{panel['id']}"
            event = st.plotly_chart(
                fig,
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key=chart_key,
                config={"displayModeBar": False},
            )

            # 检测当前图表是否有新的气泡点击
            pts = event.selection.points if (event and hasattr(event, "selection")) else []
            clicked = None
            if pts and "customdata" in pts[0]:
                cd = pts[0]["customdata"]
                clicked = cd[0] if isinstance(cd, (list, tuple)) else cd

            prev_clicked = st.session_state["last_chart_sel"].get(chart_key)
            if clicked and clicked != prev_clicked and clicked in snap.index:
                st.session_state["last_chart_sel"][chart_key] = clicked
                st.session_state["selected_ticker"] = clicked
                st.rerun()

            st.markdown(
                f"""
                <div class="panel-footer">
                    <span>右侧多头/企稳: <b>{right_cnt}/{total_cnt} 只</b></span>
                    <span>点击任意气泡查看下方 25 日K线与止损体检</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

# 下方 25 日 K 线与止损体检
render_stop_loss_checkup(st.session_state["selected_ticker"], ohlcv_map, snap)

st.caption(f"数据来源: Yahoo Finance (Wilder 平滑法) | 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
