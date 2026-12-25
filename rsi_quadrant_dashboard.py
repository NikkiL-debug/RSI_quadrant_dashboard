import base64
import json
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

# =============================================================================
# 1. 页面配置与极简浅色风格（复刻原图视觉）
# =============================================================================
st.set_page_config(
    page_title="Nikki RSI 四象限动量与止损体检看板",
    layout="wide",
    initial_sidebar_state="expanded",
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
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        row-gap: 3px;
        padding: 6px 16px 12px 16px;
        background: #FFFFFF;
        border: 1px solid #E7E4DC;
        border-top: none;
        border-radius: 0 0 12px 12px;
        margin-bottom: 18px;
        font-size: 0.82rem;
        color: #6B7280;
    }
    .watch-zone {
        flex-basis: 100%;
        color: #B45309;
        font-size: 0.79rem;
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
# 2. 标的池定义（基于你的 HIERARCHY 重组）
# =============================================================================
# 内置默认清单（watchlist.json 缺失 / 解析失败时的兜底）
DEFAULT_PANELS = [
    {
        "id": "ai_hw",
        "title": "① AI 硬件与算力链",
        "benchmark": "SMH",
        "tickers": [
            "NVDA", "AVGO", "MU", "ARM", "TSM", "INTC",
            "WDC", "STX", "AMAT", "LRCX", "MRVL", "COHR",
            "LITE", "FN", "AAOI", "CRDO", "ALAB", "SMCI",
            "DELL", "HPE", "VRT", "ANET", "ETN", "HUBB",
            "ALGM", "EQIX", "DLR", "CRWV", "AAPL",
        ],
    },
    {
        "id": "digital_worker",
        "title": "② 数字员工（AI Agents）",
        "benchmark": "IGV",
        "tickers": [
            "CRM", "NOW", "MSFT", "PLTR", "PATH", "ADBE",
            "ZM", "NICE", "FIVN", "WDAY", "DUOL", "SNOW",
            "DDOG", "ORCL", "MDB", "VEEV", "AI",
        ],
    },
    {
        "id": "ai_security",
        "title": "③ AI 安全",
        "benchmark": "CIBR",
        "tickers": [
            "PANW", "CRWD", "FTNT", "ZS", "NET", "OKTA",
            "SAIL", "CHKP", "CSCO", "S", "RBRK", "TENB",
            "QLYS",
        ],
    },
    {
        "id": "rsi",
        "title": "④ RSI（递归自我改进）",
        "benchmark": "QQQ",
        "tickers": [
            "GOOGL", "MSFT", "AMZN", "META", "SNPS", "CDNS",
            "ANT",
        ],
    },
    {
        "id": "humanoid_auto",
        "title": "⑤ 人形机器人与自动驾驶",
        "benchmark": "ARKQ",
        "tickers": [
            "TSLA", "SERV", "SYM", "DE", "MBLY", "LAZR",
            "AMBA", "QCOM", "ON", "ADI", "TXN", "MOG-A",
            "BB", "AGLT",
        ],
    },
    {
        "id": "industrial_auto",
        "title": "⑥ 工业自动化与医疗机器人",
        "benchmark": "BOTZ",
        "tickers": [
            "ISRG", "SYK", "MDT", "TER", "GXO", "AME",
            "PH", "ROK", "HON", "CGNX", "KEYS", "APH",
            "TEL",
        ],
    },
    {
        "id": "ai4s",
        "title": "⑦ AI4S（AI for Science）",
        "benchmark": "XBI",
        "tickers": [
            "GOOGL", "SDGR", "RXRX", "ABSI", "TEM", "DHR",
            "CERT", "ILMN", "QGEN", "ARKG", "GNOM", "HEAL",
            "HTEC", "NTRA",
        ],
    },
    {
        "id": "space",
        "title": "⑧ 商业航天与国防科技",
        "benchmark": "ITA",
        "tickers": [
            "RKLB", "LUNR", "PL", "VELO", "PLTR", "AVAV",
            "RCAT", "ASTS", "LHX", "IRDM", "ATI", "BWXT",
            "HWM",
        ],
    },
    {
        "id": "energy",
        "title": "⑨ 核电与能源基建",
        "benchmark": "XLU",
        "tickers": [
            "URA", "CCJ", "SMR", "OKLO", "BWXT", "VST",
            "CEG", "NEE", "DUK", "ETN", "BE", "GWW",
            "CAT", "XE", "FLNC",
        ],
    },
    {
        "id": "crypto_rwa",
        "title": "⑩ 加密 RWA",
        "benchmark": "IBIT",
        "tickers": [
            "MSTR", "WGMI", "BMNR", "FIGR", "CRCL", "GLXY",
            "HOOD",
        ],
    },
]

# =============================================================================
# 2b. 标的清单：优先读同目录 watchlist.json；缺失或写坏了自动退回上面的内置默认
#     日常增删标的只改 watchlist.json，不用碰这份代码。
# =============================================================================
WATCHLIST_FILE = Path(__file__).with_name("watchlist.json")


def clean_tickers(value) -> list:
    """清洗 tickers：去空白、转大写、去重（保持原有顺序）。"""
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        sym = str(item).strip().upper()
        if sym and sym not in out:
            out.append(sym)
    return out


def load_watchlist(path=None):
    """读取 watchlist.json。返回 (panels, source, note)；任何异常都回退内置默认清单。"""
    path = Path(path) if path is not None else WATCHLIST_FILE
    if not path.exists():
        return DEFAULT_PANELS, "内置默认", "未找到 watchlist.json，已使用内置默认清单"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return DEFAULT_PANELS, "内置默认", f"watchlist.json 解析失败（{exc}），已回退内置默认清单"

    if isinstance(raw, dict):  # 兼容 {"panels": [...]} 的写法
        raw = raw.get("panels")
    panels, seen_titles = [], set()
    for idx, item in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        tickers = clean_tickers(item.get("tickers"))
        if not title or not tickers or title in seen_titles:
            continue
        seen_titles.add(title)
        panels.append(
            {
                "id": str(item.get("id") or f"panel_{idx + 1}").strip(),
                "title": title,
                "benchmark": str(item.get("benchmark", "")).strip().upper(),
                "tickers": tickers,
            }
        )
    if not panels:
        return DEFAULT_PANELS, "内置默认", "watchlist.json 里没有可用板块（每个板块需有 title 和非空 tickers），已回退内置默认清单"
    return panels, "watchlist.json", ""


def write_watchlist(panels, path=None):
    """把板块清单写回 watchlist.json。返回 (ok, err)。"""
    path = Path(path) if path is not None else WATCHLIST_FILE
    payload = [
        {
            "id": str(p.get("id", "")),
            "title": str(p.get("title", "")),
            "benchmark": str(p.get("benchmark", "")),
            "tickers": list(p.get("tickers", [])),
        }
        for p in panels
    ]
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        return False, f"写入 watchlist.json 失败：{exc}（云端容器若为只读，请直接改 GitHub 上的 watchlist.json）"
    return True, ""


# =============================================================================
# 2c. 「左上→右上」确认跟踪：观察池（存在链接 ?obs= 参数里，刷新/重新部署都保留）
# =============================================================================
OBS_QUERY_KEY = "obs"
OBS_MAX_ITEMS = 30
OBS_STATE_FILE = Path(__file__).with_name("obs_pool_state.json")


def _clean_obs_items(data) -> list:
    """清洗观察池条目列表（损坏/非法的内容一律忽略，不影响看板）。"""
    if not isinstance(data, list):
        return []
    out, seen = [], set()
    for item in data[:OBS_MAX_ITEMS]:
        if not isinstance(item, dict):
            continue
        ticker = str(item.get("t", "")).strip().upper()
        if not ticker or len(ticker) > 12 or ticker in seen:
            continue
        seen.add(ticker)
        try:
            base_r5 = round(float(item.get("base_r5", 0)), 1)
            base_r14 = round(float(item.get("base_r14", 0)), 1)
        except Exception:
            base_r5, base_r14 = 0.0, 0.0
        status = "confirmed" if item.get("status") == "confirmed" else "watching"
        entry = {
            "t": ticker,
            "ptitle": str(item.get("ptitle", ""))[:40],
            "added": str(item.get("added", ""))[:10],
            "base_r5": base_r5,
            "base_r14": base_r14,
            "status": status,
        }
        if status == "confirmed":
            try:
                entry["conf_r5"] = round(float(item.get("conf_r5", base_r5)), 1)
                entry["conf_r14"] = round(float(item.get("conf_r14", base_r14)), 1)
            except Exception:
                entry["conf_r5"], entry["conf_r14"] = base_r5, base_r14
            entry["conf_date"] = str(item.get("conf_date", ""))[:10]
        out.append(entry)
    return out


def encode_obs_pool(pool: list, ts: float = None) -> str:
    ts = round(time.time() if ts is None else float(ts), 3)
    raw = json.dumps({"ts": ts, "pool": pool}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode("ascii")


def decode_obs_state(token):
    """解码链接参数 → (保存时间戳, 观察池条目)。兼容旧的「纯数组」token（时间戳按 0 算）。"""
    if not token:
        return 0.0, []
    if isinstance(token, (list, tuple)):
        token = token[0] if token else ""
    try:
        blob = base64.urlsafe_b64decode(str(token).encode("ascii"))
        decomp = zlib.decompressobj()
        raw = decomp.decompress(blob, 65536)
        if decomp.unconsumed_tail:
            return 0.0, []
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return 0.0, []
    ts = 0.0
    if isinstance(data, dict):
        try:
            ts = round(float(data.get("ts", 0)), 3)
        except Exception:
            ts = 0.0
        pool = data.get("pool")
    else:
        pool = data
    return ts, _clean_obs_items(pool)


def decode_obs_pool(token) -> list:
    return decode_obs_state(token)[1]


def _read_obs_file():
    """读服务器上的观察池快照文件（obs_pool_state.json）→ (ts, pool)。"""
    try:
        raw = json.loads(OBS_STATE_FILE.read_text(encoding="utf-8-sig"))
    except Exception:
        return 0.0, []
    if isinstance(raw, dict):
        try:
            ts = round(float(raw.get("ts", 0)), 3)
        except Exception:
            ts = 0.0
        return ts, _clean_obs_items(raw.get("pool"))
    return 0.0, _clean_obs_items(raw)


def _write_obs_file(pool: list, ts: float) -> None:
    try:
        payload = json.dumps({"ts": round(float(ts), 3), "pool": pool}, ensure_ascii=False, indent=2)
        OBS_STATE_FILE.write_text(payload + "\n", encoding="utf-8")
    except Exception:
        pass


def load_obs_pool():
    """读取观察池：链接 ?obs= 与服务器快照文件取「较新的一份」，返回 (pool, mode)。
    mode = "file"（链接比服务器旧，已自动恢复最新记录）/ "legacy"（旧格式链接，需升级）/ ""（正常）。"""
    url_ts, url_pool = decode_obs_state(st.query_params.get(OBS_QUERY_KEY, ""))
    file_ts, file_pool = _read_obs_file()
    if file_ts > url_ts + 1e-6 and file_pool != url_pool:
        return file_pool, "file"
    if url_pool and url_ts == 0.0:
        return url_pool, "legacy"
    if url_ts > file_ts + 1e-6:
        _write_obs_file(url_pool, url_ts)
    return url_pool, ""


def save_obs_pool(pool: list) -> None:
    """同时写回服务器快照与链接参数（空池去掉 ?obs=，但记下清空时间，防止旧链接把旧状态复活）。"""
    ts = round(time.time(), 3)
    pool = list(pool or [])
    _write_obs_file(pool, ts)
    try:
        if pool:
            st.query_params[OBS_QUERY_KEY] = encode_obs_pool(pool, ts)
        elif OBS_QUERY_KEY in st.query_params:
            del st.query_params[OBS_QUERY_KEY]
    except Exception:
        pass


# 常见基准 / 大盘 ETF 的中文说明（用在基准下拉栏里，方便认代码）
BENCH_NOTES = {
    "SMH": "半导体",
    "IGV": "软件",
    "CIBR": "网络安全",
    "QQQ": "纳指100",
    "ARKQ": "自动驾驶&机器人",
    "ITA": "航空国防",
    "BOTZ": "机器人",
    "XLU": "公用事业",
    "IBIT": "比特币",
    "XBI": "生物科技",
    "SPY": "标普500",
    "XLK": "科技",
    "SOXX": "半导体",
}

# 板块短名（下拉栏宽度有限，用短名保证整行能看全）
PANEL_SHORT = {
    "ai_hw": "① AI 硬件",
    "digital_worker": "② 数字员工",
    "ai_security": "③ AI 安全",
    "rsi": "④ RSI",
    "humanoid_auto": "⑤ 人形机器人",
    "industrial_auto": "⑥ 工业自动化",
    "ai4s": "⑦ AI4S",
    "space": "⑧ 航天国防",
    "energy": "⑨ 核电能源",
    "crypto_rwa": "⑩ 加密 RWA",
}


def bench_label(code: str, panels: list) -> str:
    """基准下拉栏的显示文字：代码 · 中文名｜属于哪个板块（或大盘基准）。"""
    note = BENCH_NOTES.get(code, "")
    owners = [p for p in panels if p.get("benchmark") == code]
    if owners:
        short = "、".join(PANEL_SHORT.get(p.get("id"), str(p.get("title", ""))[:6]) for p in owners)
        tail = f"{short} 基准"
    else:
        tail = "大盘基准"
    head = f"{code} · {note}" if note else code
    return f"{head}｜{tail}"


PANELS, WATCHLIST_SOURCE, WATCHLIST_NOTE = load_watchlist()

CACHE_TTL = 1800
STALE_MAX_DAYS = 5


# =============================================================================
# 3. 数据拉取（yfinance 批量并发 + 15 秒超时保护）
# =============================================================================
@st.cache_data(ttl=CACHE_TTL, show_spinner="📡 正在同步美股 OHLCV 数据并计算 Wilder RSI / ATR...")
def fetch_ohlcv_data(all_symbols: tuple) -> dict:
    symbols = sorted(set(all_symbols))
    if not symbols:
        return {}

    try:
        raw = yf.download(
            tickers=symbols,
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            timeout=15,
            progress=False,
        )
    except Exception as e:
        print(f"[fetch_ohlcv_data] 下载失败: {e}")
        return {}

    if raw is None or raw.empty:
        return {}

    raw_idx = pd.to_datetime(raw.index)
    if raw_idx.tz is not None:
        raw_idx = raw_idx.tz_localize(None)
    latest_date = raw_idx.max()

    ohlcv_map = {}
    is_multi = isinstance(raw.columns, pd.MultiIndex)
    level0 = set(raw.columns.get_level_values(0)) if is_multi else set()

    for sym in symbols:
        if is_multi:
            if sym not in level0:
                continue
            sub = raw[sym].copy()
        else:
            sub = raw.copy()

        sub.columns = [str(c).lower() for c in sub.columns]
        if "close" not in sub.columns or sub["close"].dropna().empty:
            continue

        idx = pd.to_datetime(sub.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        sub.index = idx

        last_valid = sub["close"].last_valid_index()
        if last_valid is None or (latest_date - last_valid).days > STALE_MAX_DAYS:
            continue

        needed_cols = ["open", "high", "low", "close", "volume"]
        if not all(c in sub.columns for c in needed_cols):
            continue

        clean = sub[needed_cols].dropna(subset=["open", "high", "low", "close"])
        clean["volume"] = clean["volume"].fillna(0)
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
    ly = np.array(ys, dtype=float) + 3.2
    ax = np.array(xs, dtype=float)
    ay = np.array(ys, dtype=float)
    widths = np.array([len(lbl) * 1.45 + 2.4 for lbl in labels], dtype=float)
    height = 3.6

    for _ in range(iterations):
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

        lx += (ax - lx) * 0.06
        ly += ((ay + 2.8) - ly) * 0.06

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
    fig.add_shape(
        type="rect", x0=0, x1=100, y0=10, y1=40,
        fillcolor="rgba(217, 83, 79, 0.06)", line_width=0, layer="below",
    )
    fig.add_shape(
        type="rect", x0=0, x1=100, y0=10, y1=30,
        fillcolor="rgba(217, 83, 79, 0.05)", line_width=0, layer="below",
    )
    fig.add_shape(
        type="rect", x0=50, x1=100, y0=40, y1=90,
        fillcolor="rgba(78, 139, 103, 0.06)", line_width=0, layer="below",
    )
    fig.add_shape(
        type="rect", x0=0, x1=100, y0=40, y1=50,
        fillcolor="rgba(78, 139, 103, 0.08)", line_width=0, layer="below",
    )

    # 1b. 黄金回踩观察区：RSI5 40–50 × RSI14 40–60（每个板块图统一框出）
    fig.add_shape(
        type="rect", x0=40, x1=50, y0=40, y1=60,
        fillcolor="rgba(245, 158, 11, 0.10)",
        line=dict(color="#D97706", width=1.8, dash="dot"),
        layer="below",
    )
    fig.add_annotation(
        x=45, y=61.8, text="★ 回踩观察区：RSI5 40–50 / RSI14 40–60",
        showarrow=False, xanchor="center", yanchor="bottom",
        font=dict(size=9.5, color="#B45309", family="sans-serif"),
        bgcolor="rgba(255, 251, 235, 0.92)", bordercolor="#D97706", borderwidth=1, borderpad=2,
    )

    fig.add_vline(x=50, line_dash="dash", line_color="#9CA3AF", line_width=1.2)
    fig.add_hline(y=40, line_dash="dash", line_color="#9CA3AF", line_width=1.2)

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

    # 3. 基准 ETF 锚点（黑色实心 + 外圈环）
    if has_bench:
        br = snap.loc[bench]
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

    effective_atr_stop = chandelier if chandelier < close_now else (close_now - 2.0 * atr_now)
    raw_hard_stop = max(effective_atr_stop, swing_low)
    hard_stop = min(raw_hard_stop, close_now - 1.0 * atr_now)
    stop_dist_pct = (close_now - hard_stop) / close_now * 100.0
    pos_cap_1pct = min(100.0, 1.0 / max(stop_dist_pct / 100.0, 0.005))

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

# ---- 侧边栏：临时试算标的（本次会话有效；可一键加入/移出 watchlist.json） ----
with st.sidebar:
    st.markdown("### 🧪 临时试算标的")
    st.caption(
        "粘贴任意 Yahoo 代码（逗号 / 空格 / 换行分隔），回车即单独出图。"
        "只对本次会话有效；清空输入框即恢复默认板块。"
    )
    custom_raw = st.text_area(
        "自定义标的",
        value="",
        height=130,
        placeholder="例如：NVDA, AVGO, MU\n或每行一个",
        key="custom_tickers_input",
    )
    bench_choices = []
    for _b in [p["benchmark"] for p in PANELS] + ["SPY", "QQQ", "SMH"]:
        if _b and _b not in bench_choices:
            bench_choices.append(_b)
    custom_bench = st.selectbox(
        "基准标的（显示在板块标题上）",
        options=bench_choices,
        index=0,
        format_func=lambda code: bench_label(code, PANELS),
        help="「代码 · 中文名｜所属板块」：｜后面就是它对应的板块；大盘基准是不属于任何板块的通用参照。",
        key="custom_benchmark",
    )

custom_tickers = []
_sep_fixed = custom_raw
for _sep in ("，", ",", "、", ";", "；", "|", "\n", "\r", "\t"):
    _sep_fixed = _sep_fixed.replace(_sep, " ")
for _tok in _sep_fixed.split():
    _sym = _tok.strip().upper()
    if _sym and _sym not in custom_tickers:
        custom_tickers.append(_sym)
custom_mode = bool(custom_tickers)


def apply_watchlist_change(action: str, tickers: list, panel_idx: int):
    """把 tickers 加入/移出目标板块并写回 watchlist.json，返回 (ok, msg)。"""
    panels = [{**p, "tickers": list(p["tickers"])} for p in PANELS]
    target = panels[panel_idx]
    if action == "add":
        changed = [t for t in tickers if t not in target["tickers"]]
        if not changed:
            return True, f"这 {len(tickers)} 只都已在「{target['title']}」里，无需重复加入。"
        target["tickers"].extend(changed)
        msg = f"已加入「{target['title']}」：{', '.join(changed)}（该板块现有 {len(target['tickers'])} 只）"
    else:
        changed = [t for t in tickers if t in target["tickers"]]
        if not changed:
            return True, f"「{target['title']}」里没有 {', '.join(tickers)}，无需移除。"
        remaining = [t for t in target["tickers"] if t not in changed]
        if not remaining:
            return False, f"「{target['title']}」移除后就空了，至少保留 1 只标的。"
        target["tickers"] = remaining
        msg = f"已从「{target['title']}」移除：{', '.join(changed)}（该板块现有 {len(remaining)} 只）"
        still = [
            f"{', '.join(t for t in changed if t in p['tickers'])} 还在「{p['title']}」"
            for p in panels
            if p is not target and any(t in p["tickers"] for t in changed)
        ]
        if still:
            msg += "；" + "；".join(still)
    ok, err = write_watchlist(panels)
    if not ok:
        return False, err
    if WATCHLIST_SOURCE != "watchlist.json":
        msg += "（原 watchlist.json 缺失或有误，已按当前清单重写）"
    return True, msg


with st.sidebar:
    if custom_tickers:
        _default_idx = next(
            (i for i, p in enumerate(PANELS) if p["benchmark"] == custom_bench), 0
        )
        target_idx = st.selectbox(
            "目标板块（加入 / 移除下面这组标的）",
            options=list(range(len(PANELS))),
            index=_default_idx,
            format_func=lambda i: f"{PANELS[i]['title']}（{len(PANELS[i]['tickers'])} 只）",
            key=f"wl_target_panel_{PANELS[_default_idx]['id']}",
        )
        _add_clicked = st.button("➕ 加入所选板块", use_container_width=True, key="wl_add_btn")
        _rem_clicked = st.button("➖ 从所选板块移除", use_container_width=True, key="wl_remove_btn")
        if _add_clicked or _rem_clicked:
            _ok, _msg = apply_watchlist_change(
                "add" if _add_clicked else "remove", custom_tickers, target_idx
            )
            st.session_state["wl_flash"] = (_ok, _msg)
            st.rerun()
        st.caption("⚠️ 按钮改的是当前运行实例里的 watchlist.json，重启 / 重新部署后会回到 GitHub 版本；要永久生效请改 GitHub 上的 watchlist.json。")
    else:
        st.caption("在框里填好代码后，这里会出现「加入所选板块 / 从所选板块移除」按钮。")

    if st.session_state.get("wl_flash"):
        _ok, _msg = st.session_state.pop("wl_flash")
        (st.success if _ok else st.error)(_msg)

    _unique_cnt = len({t for p in PANELS for t in p["tickers"]})
    st.caption(f"当前清单：{WATCHLIST_SOURCE}（{len(PANELS)} 个板块 · {_unique_cnt} 只标的）")
    if WATCHLIST_NOTE:
        st.warning(WATCHLIST_NOTE)
    st.caption("长期增删标的：改仓库里的 watchlist.json 即可，不用动代码。")

obs_pool, _obs_mode = load_obs_pool()
if _obs_mode in ("file", "legacy"):
    # 把较新/旧格式的观察池写回链接：旧书签会被自动纠正为最新状态
    save_obs_pool(obs_pool)
    if _obs_mode == "file":
        st.session_state["obs_healed"] = True

if custom_mode:
    active_panels = [
        {
            "id": "custom",
            "title": "🧪 自定义标的",
            "benchmark": custom_bench,
            "tickers": custom_tickers,
        }
    ]
else:
    panel_titles = [p["title"] for p in PANELS]

with top_r:
    if custom_mode:
        st.caption(f"🧪 自定义模式 · {len(custom_tickers)} 只标的（清空左侧输入框恢复默认板块）")
    else:
        selected_titles = st.multiselect(
            "选择展示板块",
            options=panel_titles,
            default=panel_titles[:2],
        )
    if st.button("🔄 刷新实时行情", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if not custom_mode:
    active_panels = [p for p in PANELS if p["title"] in selected_titles]
if not active_panels:
    st.warning("请至少选择一个板块。")
    st.stop()

all_needed = set()
for p in active_panels:
    all_needed.update(p["tickers"])
    all_needed.add(p["benchmark"])
for _it in obs_pool:
    all_needed.add(_it["t"])

ohlcv_map = fetch_ohlcv_data(tuple(sorted(all_needed)))
if not ohlcv_map:
    st.error("未能获取到行情数据，请稍后点击右上角“刷新实时行情”重试。")
    st.stop()

snap = compute_snapshot(ohlcv_map)
if snap.empty:
    st.error("指标计算结果为空，请检查数据源。")
    st.stop()

if "selected_ticker" not in st.session_state or st.session_state["selected_ticker"] not in snap.index:
    st.session_state["selected_ticker"] = "NVDA" if "NVDA" in snap.index else snap.index[0]
if "last_chart_sel" not in st.session_state:
    st.session_state["last_chart_sel"] = {}

_obs_tickers = {it["t"] for it in obs_pool}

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

            _watch_df = snap.reindex([t for t in panel["tickers"] if t in snap.index])
            _watch_df = _watch_df[
                (_watch_df["RSI5"] >= 40) & (_watch_df["RSI5"] <= 50)
                & (_watch_df["RSI14"] >= 40) & (_watch_df["RSI14"] <= 60)
            ]
            _watch_names = "、".join(
                f"{t}★" if t in _obs_tickers else t for t in _watch_df.index.tolist()
            )
            _watch_text = (
                f"<b>{len(_watch_df)} 只</b>（{_watch_names}）" if len(_watch_df) else "<b>0 只</b>"
            )

            st.markdown(
                f"""
                <div class="panel-footer">
                    <span>右侧多头/企稳: <b>{right_cnt}/{total_cnt} 只</b></span>
                    <span>点击任意气泡查看下方 25 日K线与止损体检</span>
                    <span class="watch-zone">★ 回踩观察区（RSI5 40–50 · RSI14 40–60）: {_watch_text} —— 只是观察池，等 RSI5 重回 50 上方（进入右上）再确认（★=已在观察池）</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

render_stop_loss_checkup(st.session_state["selected_ticker"], ohlcv_map, snap)

# ---- 观察池：自动检测「左上→右上」确认 + 管理界面 ----
_today_str = datetime.now().strftime("%Y-%m-%d")
_obs_changed = False
for _it in obs_pool:
    _t = _it["t"]
    if _t in snap.index:
        _row = snap.loc[_t]
        _r5_now, _r14_now = float(_row["RSI5"]), float(_row["RSI14"])
        if _it["status"] != "confirmed" and _r5_now >= 50 and _r14_now >= 40:
            _it["status"] = "confirmed"
            _it["conf_date"] = _today_str
            _it["conf_r5"] = round(_r5_now, 1)
            _it["conf_r14"] = round(_r14_now, 1)
            _obs_changed = True
if _obs_changed:
    save_obs_pool(obs_pool)  # 确认状态写回链接参数，刷新后仍保留

_box_candidates = {}
for _p in active_panels:
    for _t in _p["tickers"]:
        if _t in snap.index and _t not in _box_candidates:
            _row = snap.loc[_t]
            _c_r5, _c_r14 = float(_row["RSI5"]), float(_row["RSI14"])
            if 40 <= _c_r5 <= 50 and 40 <= _c_r14 <= 60:
                _box_candidates[_t] = (_p["title"], round(_c_r5, 1), round(_c_r14, 1))

with st.container(border=True):
    st.markdown("#### 🎯 左上→右上 确认跟踪（观察池）")
    st.caption(
        "把当前回踩观察区（金框）里的候选加入观察池。每天点「🔄 刷新实时行情」后自动检查："
        "一旦 RSI5 重回 50 上方且 RSI14 仍 ≥ 40（由左上进入右上），这里亮出 ✅ 确认；"
        "同时它从板块页脚的金框名单里消失，对应板块「右侧多头/企稳」计数 +1。"
        "观察池同时记录在链接的 `?obs=` 参数和服务器快照里（以较新的一份为准），误开旧书签会自动恢复成最新状态；建议收藏带参数的最新链接。"
    )
    if st.session_state.pop("obs_healed", False):
        st.info("已自动恢复到你最新一次保存的观察池（刚才打开的是较旧的链接 / 书签，地址栏已同步为最新状态，重新收藏即可）。")
    if st.session_state.get("obs_flash"):
        _fkind, _fmsg = st.session_state.pop("obs_flash")
        (st.success if _fkind == "ok" else st.info)(_fmsg)

    _c1, _c2 = st.columns([5, 2])
    with _c1:
        _cand_opts = list(_box_candidates.keys())
        _pick_obs = st.multiselect(
            "从当前回踩观察区加入观察池",
            options=_cand_opts,
            format_func=lambda t: (
                f"{t} · {_box_candidates[t][0]}"
                f"（RSI5 {_box_candidates[t][1]} / RSI14 {_box_candidates[t][2]}）"
            ),
            key="obs_add_pick",
            placeholder=("当前显示板块的金框内暂无候选" if not _cand_opts else "选择候选（可多选）"),
            disabled=not _cand_opts,
        )
    with _c2:
        st.write("")
        _add_obs = st.button(
            "➕ 加入观察池", use_container_width=True, key="obs_add_btn", disabled=not _cand_opts
        )
    if _add_obs:
        _obs_map_now = {it["t"]: it for it in obs_pool}
        _added_now = []
        for _t in _pick_obs:
            if _t in _obs_map_now:
                continue
            _pt, _r5_b, _r14_b = _box_candidates[_t]
            obs_pool.append(
                {
                    "t": _t,
                    "ptitle": _pt,
                    "added": _today_str,
                    "base_r5": _r5_b,
                    "base_r14": _r14_b,
                    "status": "watching",
                }
            )
            _added_now.append(_t)
        if _added_now:
            save_obs_pool(obs_pool)
            st.session_state["obs_flash"] = (
                "ok",
                f"已加入观察池：{'、'.join(_added_now)}（等 RSI5 重回 50 上方且 RSI14≥40 自动确认）",
            )
        else:
            st.session_state["obs_flash"] = ("info", "所选标的已在观察池中，无需重复加入。")
        st.rerun()

    if not obs_pool:
        st.info("观察池为空：先从上面金框候选里选几只加入，之后每天刷新一次即可。")
    else:
        for _it in obs_pool:
            _t = _it["t"]
            _pt = _it.get("ptitle", "")
            _added = _it.get("added", "")
            _base_txt = f"加入于 {_added}：RSI5 {_it.get('base_r5', 0):.1f} / RSI14 {_it.get('base_r14', 0):.1f}"
            if _t in snap.index:
                _r = snap.loc[_t]
                _r5_cur, _r14_cur = float(_r["RSI5"]), float(_r["RSI14"])
            else:
                _r5_cur = _r14_cur = None

            if _it["status"] == "confirmed":
                _conf_date = _it.get("conf_date", "")
                _conf_txt = (
                    f"确认日 {_conf_date}：RSI5 {_it.get('conf_r5', 0):.1f} / RSI14 {_it.get('conf_r14', 0):.1f}"
                )
                if _r5_cur is None:
                    st.info(f"✅ **{_t}**（{_pt}）已确认左上→右上（{_conf_txt}）；当前暂未加载行情")
                elif _r5_cur >= 50 and _r14_cur >= 40:
                    st.success(
                        f"✅ **{_t}**（{_pt}）左上→右上确认：现 RSI5 {_r5_cur:.1f}≥50、RSI14 {_r14_cur:.1f}≥40；"
                        f"{_conf_txt}；{_base_txt}（已由金框进入右上，板块右侧多头/企稳 +1）"
                    )
                else:
                    _why = (
                        "RSI14 已跌破 40，确认失效，按止损纪律处理"
                        if _r14_cur < 40
                        else "RSI5 跌回 50 下方，回到回踩观察区，继续观察"
                    )
                    st.warning(
                        f"⚠️ **{_t}** 曾于 {_conf_date} 确认（RSI5 {_it.get('conf_r5', 0):.1f} / RSI14 {_it.get('conf_r14', 0):.1f}），"
                        f"但当前 RSI5 {_r5_cur:.1f} / RSI14 {_r14_cur:.1f}：{_why}"
                    )
            else:
                if _r5_cur is None:
                    st.info(f"⏳ **{_t}**（{_pt}）观察中：当前暂未加载行情；{_base_txt}")
                elif _r5_cur >= 50 and _r14_cur >= 40:
                    st.success(
                        f"✅ **{_t}**（{_pt}）刚好满足左上→右上：RSI5 {_r5_cur:.1f}、RSI14 {_r14_cur:.1f}；{_base_txt}"
                    )
                elif _r5_cur >= 50 and _r14_cur < 40:
                    st.warning(
                        f"⏳ **{_t}**（{_pt}）观察中：RSI5 {_r5_cur:.1f} 虽≥50，但 RSI14 {_r14_cur:.1f}<40"
                        f"（右下弱势反抽，不算确认）；{_base_txt}"
                    )
                elif _r14_cur < 40:
                    st.warning(
                        f"⏳ **{_t}**（{_pt}）观察中：当前 RSI5 {_r5_cur:.1f} / RSI14 {_r14_cur:.1f}，"
                        f"已落入左下空头区，暂不确认；{_base_txt}"
                    )
                else:
                    st.info(
                        f"⏳ **{_t}**（{_pt}）观察中：RSI5 {_r5_cur:.1f} / RSI14 {_r14_cur:.1f}"
                        f"（等 RSI5 重回 50 上方且 RSI14≥40 自动确认）；{_base_txt}"
                    )

        _rem_opts = [it["t"] for it in obs_pool]
        _rm1, _rm2, _rm3 = st.columns([5, 2, 2])
        with _rm1:
            _rem_pick = st.multiselect("移出观察池（可多选）", options=_rem_opts, key="obs_rem_pick")
        with _rm2:
            st.write("")
            _rem_clicked = st.button(
                "🗑 移出选中", use_container_width=True, key="obs_rem_btn", disabled=not _rem_pick
            )
        with _rm3:
            st.write("")
            _clear_clicked = st.button("清空观察池", use_container_width=True, key="obs_clear_btn")
        if _rem_clicked:
            _removed = set(_rem_pick)
            obs_pool[:] = [it for it in obs_pool if it["t"] not in _removed]
            save_obs_pool(obs_pool)
            st.session_state["obs_flash"] = ("info", f"已移出：{'、'.join(_rem_pick)}")
            st.rerun()
        if _clear_clicked:
            save_obs_pool([])
            st.session_state["obs_flash"] = ("info", "已清空观察池。")
            st.rerun()

st.caption(f"数据来源: Yahoo Finance (Wilder 平滑法) | 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
