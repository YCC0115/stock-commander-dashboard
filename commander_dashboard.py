#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股市司令「九步六法 × 大飆股 DNA」自動更新監控儀表板 & 每日強勢股掃描器
======================================================================
使用方式：
  1. 安裝套件：pip install pandas numpy（直接呼叫 Yahoo Finance API，免裝 yfinance）
  2. 單次執行（抓取最新台股資料並產生 HTML 與 CSV）：
       python commander_dashboard.py
  3. 每日盤後自動更新模式（預設每天 14:05 自動執行，並讓瀏覽器自動重新整理）：
       python commander_dashboard.py --watch
  4. 離線示意預覽模式（測試介面與公式）：
       python commander_dashboard.py --demo

可自訂追蹤股池：
  在同目錄放置 watchlist.csv（欄位：ticker,name,sector），例如：
    2330.TW,台積電,半導體
    2317.TW,鴻海,AI伺服器
  若未提供 watchlist.csv，將自動使用內建台股指標權值與熱門強勢股清單。
"""

import argparse
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ==============================================================================
# 可調參數設定區 (所有未公開確切天期的月線指標均集中於此，方便您日後回測微調)
# ==============================================================================
CONFIG = {
    "MARKET_TICKER": "^TWII",          # 台股加權指數
    "MACD_FAST": 201,                  # 司令超長週期 MACD (群益策略王參數)
    "MACD_SLOW": 202,
    "MACD_SIGNAL": 200,
    "MACD_TOP_PCT": 0.90,              # 頂天危機分位數門檻 (前 10%)
    "MACD_BOT_PCT": 0.10,              # 頂地轉機分位數門檻 (後 10%)
    "RSI_60M_PERIOD": 60,              # 60分K 破底翻 RSI 參數
    "RSI_60M_OVERSOLD": 34.0,          # 破底翻強制回補門檻 (< 34)
    "MONTH_WR_PERIOD": 3,              # 卦四：月線威廉參數 (含本月近3個月)
    "MONTH_RSI_PERIOD": 6,             # 卦三：月線 RSI 期數 (可自行改 6/12/14 回測)
    "MONTH_RSI_SUPER": 77.0,           # 卦三：飆股線門檻 (> 77)
    "MONTH_DMI_PERIOD": 14,            # 卦一：月線 DMI 期數
    "MONTH_MTM_PERIOD": 12,            # 卦二：月線 MTM 期數
    "MONTH_MTM_MA": 6,                 # 卦二均線期數
    "DAY_RSI_PERIOD": 6,               # 日線上下攻擊 RSI 期數
    "DAY_RSI_ATTACK": 57.0,            # 日線上下攻擊門檻 (> 57)
    "VR_PERIOD": 26,                   # 週/月線 VR 成交量比率期數
    "AUTO_REFRESH_SEC": 300,           # HTML 網頁自動重整秒數 (預設 5 分鐘)
    "DAILY_RUN_HHMM": "14:05",         # --watch 模式每日盤後自動執行時間
    "MIN_MCAP_YI": 50.0,               # 自動選股池最低市值門檻（億元台幣）
    "MAX_WORKERS": 16,                 # 並發抓取執行緒數
}

TWSE_INDUSTRY_MAP = {
    "01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織", "05": "電機機械",
    "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠",
    "12": "汽車", "14": "建材營造", "15": "航運", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他", "21": "化學", "22": "生技醫療", "23": "油電燃氣",
    "24": "半導體", "25": "電腦週邊", "26": "光電", "27": "通信網路", "28": "電子零組件",
    "29": "電子通路", "30": "資訊服務", "31": "其他電子", "32": "文化創意",
    "33": "農業科技", "34": "電子商務", "35": "綠能環保", "36": "數位雲端",
    "37": "運動休閒", "38": "居家生活",
}

# 內建台股代表股池 (若無 watchlist.csv 時使用)
DEFAULT_WATCHLIST = [
    ("2330.TW", "台積電", "半導體"),
    ("2317.TW", "鴻海", "AI伺服器"),
    ("2454.TW", "聯發科", "IC設計"),
    ("2308.TW", "台達電", "電源/AI"),
    ("2382.TW", "廣達", "AI伺服器"),
    ("3231.TW", "緯創", "AI伺服器"),
    ("6669.TW", "緯穎", "AI伺服器"),
    ("2345.TW", "智邦", "網通"),
    ("3017.TW", "奇鋐", "散熱"),
    ("3324.TWO", "雙鴻", "散熱"),
    ("2383.TW", "台光電", "CCL/PCB"),
    ("6278.TW", "台表科", "SMT/光電"),
    ("2327.TW", "國巨", "被動元件"),
    ("3711.TW", "日月光投控", "封測"),
    ("3034.TW", "聯詠", "IC設計"),
    ("2379.TW", "瑞昱", "IC設計"),
    ("1519.TW", "華城", "重電"),
    ("1513.TW", "中興電", "重電"),
    ("2603.TW", "長榮", "航運"),
    ("2609.TW", "陽明", "航運"),
    ("2881.TW", "富邦金", "金融"),
    ("2882.TW", "國泰金", "金融"),
    ("2891.TW", "中信金", "金融"),
    ("0050.TW", "元大台灣50", "市值ETF"),
]


# ==============================================================================
# 核心技術指標運算模組
# ==============================================================================
def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder 平滑法 RSI"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def calc_williams_r_tw(df: pd.DataFrame, period: int = 3) -> pd.Series:
    """
    台灣看盤軟體（三竹／富貴贏家）正向 0~100 威廉指標：
    0 = 極強（收在區間最高點），50 = 多空生命線中值，100 = 極弱（收在區間最低點）。
    """
    hh = df["High"].rolling(period, min_periods=period).max()
    ll = df["Low"].rolling(period, min_periods=period).min()
    denom = (hh - ll).replace(0, np.nan)
    wr = (hh - df["Close"]) / denom * 100.0
    return wr


def calc_macd(close: pd.Series, fast: int, slow: int, signal: int) -> Tuple[pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    sig = dif.ewm(span=signal, adjust=False).mean()
    return dif, sig


def calc_dmi(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    p_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
    m_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return p_di, m_di, adx


def calc_mtm(close: pd.Series, period: int = 12, ma_period: int = 6) -> Tuple[pd.Series, pd.Series]:
    mtm = close - close.shift(period)
    mtm_ma = mtm.rolling(ma_period, min_periods=1).mean()
    return mtm, mtm_ma


def calc_vr(df: pd.DataFrame, period: int = 26) -> pd.Series:
    """VR 成交量比率 (Volume Ratio)"""
    diff = df["Close"].diff()
    vol = df["Volume"].fillna(0.0)
    av = vol.where(diff > 0, 0.0).rolling(period, min_periods=1).sum()
    bv = vol.where(diff < 0, 0.0).rolling(period, min_periods=1).sum()
    cv = vol.where(diff == 0, 0.0).rolling(period, min_periods=1).sum()
    denom = (bv + 0.5 * cv).replace(0, np.nan)
    return ((av + 0.5 * cv) / denom) * 100.0


def resample_ohlcv(daily_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return daily_df.resample(rule).agg(agg).dropna(subset=["Close"])


def calc_trend_pivot_series(monthly_ms_df: pd.DataFrame) -> pd.Series:
    """
    股市司令趨勢轉折線：前兩個月加上本月（共 3 個月）內 (最高價 + 最低價) / 2。
    注意：monthly_ms_df 以月初 (rule='MS') 為索引（如 2026-12-01），
    以 rolling(3) 直接取 [M-2, M-1, M]（含本月至今）的高低中值；
    後續以 method='ffill' 對齊至週線或日線時，整個本月都會準確對應最新的 3 個月轉折線。
    """
    hh3 = monthly_ms_df["High"].rolling(3, min_periods=3).max()
    ll3 = monthly_ms_df["Low"].rolling(3, min_periods=3).min()
    return (hh3 + ll3) / 2.0


def calc_k_streak(weekly_df: pd.DataFrame) -> Dict:
    """
    計算週線「黑 6K／9K（轉機）」與「紅 6K／9K（危機）」及「破關」狀態：
    - 黑K計數：第1根破前低且收在線下，之後每根不可突破前K高點。
    - 紅K計數：第1根過前高且收在線上，之後每根不可跌破前K低點。
    """
    if len(weekly_df) < 3:
        return {"black_streak": 0, "red_streak": 0, "breakout_end": False, "status": "資料不足"}

    highs = weekly_df["High"].values
    lows = weekly_df["Low"].values
    closes = weekly_df["Close"].values

    black_streak = 0
    red_streak = 0
    prev_black_streak = 0

    for i in range(1, len(weekly_df)):
        prev_black_streak = black_streak
        if black_streak == 0:
            if lows[i] < lows[i - 1] and closes[i] < lows[i - 1]:
                black_streak = 1
        else:
            if highs[i] <= highs[i - 1]:
                black_streak += 1
            else:
                black_streak = 0

        if red_streak == 0:
            if highs[i] > highs[i - 1] and closes[i] > highs[i - 1]:
                red_streak = 1
        else:
            if lows[i] >= lows[i - 1]:
                red_streak += 1
            else:
                red_streak = 0

    breakout_end = (prev_black_streak >= 6) and (highs[-1] > highs[-2])
    if breakout_end:
        status = "破關！黑6K反彈轉機結束，回歸轉折"
    elif black_streak >= 6:
        status = f"★ 觸發黑 {black_streak}K 轉機（空頭加碼點）"
    elif red_streak >= 6:
        status = f"⚠ 觸發紅 {red_streak}K 危機（高檔警戒）"
    elif black_streak > 0:
        status = f"黑 {black_streak}K 累積中（距黑6K差 {6 - black_streak} 週）"
    elif red_streak > 0:
        status = f"紅 {red_streak}K 累積中（距紅6K差 {6 - red_streak} 週）"
    else:
        status = "無連續 6K 結構"

    return {
        "black_streak": int(black_streak),
        "red_streak": int(red_streak),
        "breakout_end": bool(breakout_end),
        "status": status,
    }


# ==============================================================================
# 資料取得（即時 yfinance / 離線 Demo 模擬）
# ==============================================================================
def fetch_twse_mcap_universe(min_mcap_yi: float = 50.0) -> List[Tuple[str, str, str, float]]:
    """從證交所 OpenAPI 自動篩選市值 >= min_mcap_yi（億元台幣）之所有上市普通股"""
    import urllib.request

    ua = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
    def _get(url: str, timeout: int = 20):
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    info = _get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", timeout=25)
    day = _get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=25)
    price_map = {}
    for row in day:
        c = str(row.get("Code", "")).strip()
        p = str(row.get("ClosingPrice", "")).replace(",", "").strip()
        try:
            price_map[c] = float(p)
        except Exception:
            pass

    items = []
    for row in info:
        code = str(row.get("公司代號", "")).strip()
        name = str(row.get("公司簡稱", "")).strip()
        if len(code) != 4 or not code.isdigit() or code not in price_map:
            continue
        shares_str = str(row.get("已發行普通股數或TDR原股發行股數", "")).replace(",", "").strip()
        cap_str = str(row.get("實收資本額", "")).replace(",", "").strip()
        shares = float(shares_str) if shares_str.isdigit() else (float(cap_str) / 10.0 if cap_str.isdigit() else 0.0)
        mcap_yi = (shares * price_map[code]) / 1e8
        if mcap_yi >= min_mcap_yi:
            ind_code = str(row.get("產業別", "")).strip().zfill(2)
            sector = TWSE_INDUSTRY_MAP.get(ind_code, "其他")
            items.append((f"{code}.TW", name, sector, round(mcap_yi, 1)))

    # 嘗試補上櫃市值 >= min_mcap_yi（若櫃買中心 API 回應逾時則自動略過）
    try:
        tpex_info = _get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", timeout=8)
        tpex_day = _get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", timeout=8)
        tp_price = {}
        for row in tpex_day:
            c = str(row.get("SecuritiesCompanyCode", "")).strip()
            p = str(row.get("Close", "")).replace(",", "").strip()
            try:
                tp_price[c] = float(p)
            except Exception:
                pass
        for row in tpex_info:
            code = str(row.get("公司代號", "")).strip()
            name = str(row.get("公司簡稱", "")).strip()
            if len(code) != 4 or not code.isdigit() or code not in tp_price:
                continue
            shares_str = str(row.get("已發行普通股數或TDR原股發行股數", "")).replace(",", "").strip()
            cap_str = str(row.get("實收資本額", "")).replace(",", "").strip()
            shares = float(shares_str) if shares_str.isdigit() else (float(cap_str) / 10.0 if cap_str.isdigit() else 0.0)
            mcap_yi = (shares * tp_price[code]) / 1e8
            if mcap_yi >= min_mcap_yi:
                ind_code = str(row.get("產業別", "")).strip().zfill(2)
                sector = TWSE_INDUSTRY_MAP.get(ind_code, "上櫃")
                items.append((f"{code}.TWO", name, sector, round(mcap_yi, 1)))
    except Exception:
        pass

    items.sort(key=lambda x: x[3], reverse=True)
    return items


def load_watchlist(csv_path: str = "watchlist.csv", demo: bool = False) -> List[Tuple[str, str, str, float]]:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        items = []
        for _, row in df.iterrows():
            items.append((str(row["ticker"]).strip(), str(row["name"]).strip(), str(row.get("sector", "自訂")).strip(), float(row.get("mcap_yi", 0.0))))
        if items:
            return items
    if not demo:
        try:
            min_mcap = CONFIG.get("MIN_MCAP_YI", 50.0)
            print(f"[{dt.datetime.now():%H:%M:%S}] 正在從證交所 OpenAPI 篩選市值 >= {min_mcap:.0f} 億台幣標的...")
            univ = fetch_twse_mcap_universe(min_mcap)
            if univ:
                print(f"[{dt.datetime.now():%H:%M:%S}] 取得 {len(univ)} 檔市值 >= {min_mcap:.0f} 億標的。")
                return univ
        except Exception as e:
            print(f"[警告] 自動取得全市場市值清單失敗，改用預設股池：{e}")
    return [(t, n, s, 0.0) for (t, n, s) in DEFAULT_WATCHLIST]


def generate_demo_series(seed: int, start_price: float, drift: float, vol: float, n_days: int = 750) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=dt.date.today(), periods=n_days)
    returns = rng.normal(drift, vol, size=n_days)
    wave = np.sin(np.linspace(0, 3.2 * np.pi, n_days)) * (vol * 0.35)
    close = start_price * np.exp(np.cumsum(returns + wave))
    open_p = np.roll(close, 1) * (1 + rng.normal(0, vol * 0.25, size=n_days))
    open_p[0] = start_price
    high = np.maximum(open_p, close) * (1 + np.abs(rng.normal(0, vol * 0.5, size=n_days)))
    low = np.minimum(open_p, close) * (1 - np.abs(rng.normal(0, vol * 0.5, size=n_days)))
    volume = rng.integers(5_000_000, 65_000_000, size=n_days).astype(float)
    return pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)


def generate_demo_60m(seed: int, base_price: float, n_bars: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=dt.datetime.now().replace(minute=0, second=0, microsecond=0), periods=n_bars, freq="1h")
    returns = rng.normal(0.0001, 0.0045, size=n_bars)
    close = base_price * np.exp(np.cumsum(returns))
    return pd.DataFrame({"Close": close}, index=dates)


def fetch_yahoo_chart(symbol: str, range_str: str = "4y", interval: str = "1d") -> pd.DataFrame:
    """直接透過 Yahoo Finance Chart API 抓取真實歷史與盤中行情（免安裝 yfinance）"""
    import urllib.parse
    import urllib.request

    encoded = urllib.parse.quote(symbol, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range={range_str}&interval={interval}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
        },
    )
    data = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=18) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception:
            if attempt == 1:
                raise
            time.sleep(0.4)
    res = data["chart"]["result"][0]
    ts = res.get("timestamp", [])
    q = res["indicators"]["quote"][0]
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Taipei").tz_localize(None)
    df = pd.DataFrame(
        {
            "Open": q.get("open", []),
            "High": q.get("high", []),
            "Low": q.get("low", []),
            "Close": q.get("close", []),
            "Volume": q.get("volume", [0] * len(ts)),
        },
        index=idx,
    )
    df = df.dropna(subset=["Close"])
    df = df[~df.index.duplicated(keep="last")]
    # 修補 Yahoo Finance 台股開盤前後偶發日線回傳 None（導致退回前兩天收盤）的問題：用 meta 最新報價補齊
    if interval == "1d":
        meta = res.get("meta", {})
        rm_price = meta.get("regularMarketPrice")
        rm_time = meta.get("regularMarketTime")
        if rm_price is not None and rm_time:
            rm_ts = pd.to_datetime(rm_time, unit="s", utc=True).tz_convert("Asia/Taipei").tz_localize(None)
            rm_day = rm_ts.normalize()
            last_day = df.index[-1].normalize() if not df.empty else pd.Timestamp("1970-01-01")
            if rm_day > last_day:
                rm_high = meta.get("regularMarketDayHigh") or rm_price
                rm_low = meta.get("regularMarketDayLow") or rm_price
                rm_vol = meta.get("regularMarketVolume") or 0
                patch_row = pd.DataFrame(
                    {"Open": [float(rm_price)], "High": [float(rm_high)], "Low": [float(rm_low)], "Close": [float(rm_price)], "Volume": [float(rm_vol)]},
                    index=[rm_day + pd.Timedelta(hours=9)],
                )
                df = pd.concat([df, patch_row])
                df = df[~df.index.duplicated(keep="last")].sort_index()
    return df



def fetch_twse_mis_quotes(codes: List[str]) -> Dict[str, Dict]:
    """透過證交所 MIS 免費即時 API 批次取得台股盤中真即時報價（延遲約 5 秒），失敗自動退回 Yahoo Finance"""
    import http.cookiejar
    import urllib.request

    if not codes:
        return {}
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [
        ("User-Agent", "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"),
        ("Referer", "https://mis.twse.com.tw/stock/index.jsp"),
    ]

    def _f(v):
        try:
            x = float(v)
            return x if x > 0 else None
        except Exception:
            return None

    def _to_ex_ch(c: str) -> str:
        if c.endswith(".TWO"):
            return f"otc_{c[:-4]}.tw"
        if c.endswith(".TW"):
            return f"tse_{c[:-3]}.tw"
        return f"tse_{c}.tw"

    # 僅查詢 1 次輕量核心清單（大盤 + 00981A + 00631L + 前 25 檔權值股），避免觸發證交所限流並將耗時控制在 5 秒內
    priority = [c for c in ["t00", "00981A", "00631L"] if c in codes]
    others = [c for c in codes if c not in priority][:25]
    batch = priority + others
    if not batch:
        return {}

    quotes: Dict[str, Dict] = {}
    ex_ch = "|".join(_to_ex_ch(c) for c in batch)
    url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch={ex_ch}&json=1&delay=0"
    try:
        with opener.open(url, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for row in data.get("msgArray", []):
            code = str(row.get("c", "")).strip()
            if not code:
                continue
            z = _f(row.get("z"))
            if z is None:
                b0 = _f(str(row.get("b", "")).split("_")[0])
                a0 = _f(str(row.get("a", "")).split("_")[0])
                z = (b0 + a0) / 2.0 if (b0 and a0) else (b0 or a0 or _f(row.get("o")) or _f(row.get("y")))
            if z is None:
                continue
            d_raw = str(row.get("d", "")).strip()
            t_raw = str(row.get("t", "")).strip()
            if len(d_raw) == 8:
                d_fmt = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
            else:
                continue
            o = _f(row.get("o")) or z
            h = _f(row.get("h")) or z
            l = _f(row.get("l")) or z
            v = (_f(row.get("v")) or 0.0) * 1000.0
            quotes[code] = {
                "price": float(z), "open": float(o), "high": float(h), "low": float(l),
                "vol": float(v), "date": d_fmt, "time": t_raw
            }
    except Exception:
        pass
    return quotes


def overlay_mis_on_daily(df: pd.DataFrame, mis_q: Optional[Dict]) -> pd.DataFrame:
    """將證交所 MIS 即時報價疊加到日線最後一根"""
    if df is None or df.empty or not mis_q or not mis_q.get("date"):
        return df
    df = df.copy()
    q_day = pd.Timestamp(mis_q["date"])
    last_day = df.index[-1].normalize()
    p, o, h, l, v = mis_q["price"], mis_q["open"], mis_q["high"], mis_q["low"], mis_q["vol"]
    if q_day == last_day:
        idx = df.index[-1]
        df.loc[idx, "Close"] = p
        df.loc[idx, "High"] = max(float(df.loc[idx, "High"]), h, p)
        df.loc[idx, "Low"] = min(float(df.loc[idx, "Low"]), l, p)
        if v > 0:
            df.loc[idx, "Volume"] = max(float(df.loc[idx, "Volume"]), v)
    elif q_day > last_day:
        row = pd.DataFrame(
            {"Open": [o], "High": [max(h, p)], "Low": [min(l, p)], "Close": [p], "Volume": [v]},
            index=[q_day + pd.Timedelta(hours=9)],
        )
        df = pd.concat([df, row])
    return df


def overlay_mis_on_60m(df: pd.DataFrame, mis_q: Optional[Dict]) -> pd.DataFrame:
    """將證交所 MIS 即時報價疊加到 60 分 K 最後一根"""
    if df is None or df.empty or not mis_q or not mis_q.get("date"):
        return df
    df = df.copy()
    t_str = mis_q.get("time", "09:00:00")
    try:
        hh = int(t_str.split(":")[0])
    except Exception:
        hh = 9
    bar_ts = pd.Timestamp(f"{mis_q['date']} {hh:02d}:00:00")
    p = mis_q["price"]
    last_ts = df.index[-1]
    if bar_ts <= last_ts:
        df.loc[last_ts, "Close"] = p
        df.loc[last_ts, "High"] = max(float(df.loc[last_ts, "High"]), p)
        df.loc[last_ts, "Low"] = min(float(df.loc[last_ts, "Low"]), p)
    else:
        row = pd.DataFrame(
            {"Open": [p], "High": [p], "Low": [p], "Close": [p], "Volume": [0.0]},
            index=[bar_ts],
        )
        df = pd.concat([df, row])
    return df

def fetch_market_and_stocks(watchlist: List[Tuple[str, str, str, float]], demo: bool = False):
    if demo:
        mkt_daily = generate_demo_series(seed=42, start_price=19500.0, drift=0.00045, vol=0.011, n_days=800)
        mkt_60m = generate_demo_60m(seed=99, base_price=float(mkt_daily["Close"].iloc[-1]) * 0.98, n_bars=240)
        stock_data = {}
        for idx, item in enumerate(watchlist):
            ticker = item[0]
            drift = [0.0014, 0.0011, 0.0008, 0.0004, -0.0004, -0.0008][idx % 6]
            vol = 0.018 + (idx % 4) * 0.004
            start_p = 40.0 + (idx * 37) % 600
            df_sim = generate_demo_series(seed=100 + idx, start_price=start_p, drift=drift, vol=vol, n_days=1300)
            df_sim60 = generate_demo_60m(seed=200 + idx, base_price=float(df_sim["Close"].iloc[-1]) * 0.99, n_bars=200)
            stock_data[ticker] = {"daily": df_sim, "m60": df_sim60}
        return mkt_daily, mkt_60m, stock_data

    print(f"[{dt.datetime.now():%H:%M:%S}] 正在抓取真實大盤 {CONFIG['MARKET_TICKER']} 日線與 60 分 K 資料...")
    mkt_daily = fetch_yahoo_chart(CONFIG["MARKET_TICKER"], range_str="4y", interval="1d")
    mkt_60m = fetch_yahoo_chart(CONFIG["MARKET_TICKER"], range_str="60d", interval="60m")

    tickers = [t[0] for t in watchlist]
    workers = CONFIG.get("MAX_WORKERS", 16)
    print(f"[{dt.datetime.now():%H:%M:%S}] 正在並發抓取 {len(tickers)} 檔台股日線資料（{workers} 執行緒）...")
    stock_data = {}

    def _fetch_daily(tk: str):
        df_t = fetch_yahoo_chart(tk, range_str="6y", interval="1d")
        return tk, df_t

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_daily, tk) for tk in tickers]
        for fut in as_completed(futs):
            try:
                tk, df_t = fut.result()
                if len(df_t) >= 120:
                    stock_data[tk] = {"daily": df_t, "m60": pd.DataFrame()}
            except Exception:
                continue

    # 第二階段：僅針對月線「卦1=陽 (+DI > -DI)」的候選股補抓 60 分 K，大幅加速掃描
    g1_candidates = []
    for tk, pack in stock_data.items():
        try:
            df_m = resample_ohlcv(pack["daily"], "MS")
            if len(df_m) >= 16:
                pdi, mdi, _ = calc_dmi(df_m, CONFIG["MONTH_DMI_PERIOD"])
                if not pd.isna(pdi.iloc[-1]) and not pd.isna(mdi.iloc[-1]) and pdi.iloc[-1] > mdi.iloc[-1]:
                    g1_candidates.append(tk)
        except Exception:
            continue

    print(f"[{dt.datetime.now():%H:%M:%S}] 已取得 {len(stock_data)} 檔日線；為 {len(g1_candidates)} 檔卦1為陽標的補抓 60 分 K...")

    def _fetch_60m(tk: str):
        return tk, fetch_yahoo_chart(tk, range_str="60d", interval="60m")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_60m, tk) for tk in g1_candidates]
        for fut in as_completed(futs):
            try:
                tk, df_60 = fut.result()
                stock_data[tk]["m60"] = df_60
            except Exception:
                continue

    return mkt_daily, mkt_60m, stock_data


# ==============================================================================
# 大盤儀表板與強勢股掃描核心分析
# ==============================================================================
def analyze_00981a(demo: bool = False, mkt_above_pivot: bool = True, mis_quotes: Optional[Dict] = None) -> Dict:
    """專為 00981A (主動統一台股增長) ＋ 00631L (元大台灣50正2) 計算 60 分 K RSI(60) 寬緩衝雙軌與正二動態配置"""
    try:
        if demo:
            df60 = generate_demo_60m(seed=981, base_price=20.0, n_bars=220)
        else:
            df60 = fetch_yahoo_chart("00981A.TW", range_str="60d", interval="60m")
            if mis_quotes and "00981A" in mis_quotes:
                df60 = overlay_mis_on_60m(df60, mis_quotes["00981A"])
        price = float(df60["Close"].iloc[-1])
        rsi60 = float(calc_rsi(df60["Close"], 60).iloc[-1])
    except Exception:
        return {
            "available": False, "price": 0.0, "rsi60": 50.0, "pct_pos": 50.0,
            "l_price": 0.0, "l_rsi60": 50.0, "l_available": False,
            "status_label": "資料暫缺", "status_color": "#94a3b8",
            "alloc_text": "建議配置：暫無資料",
            "action_hint": "無法取得 00981A 60分K資料"
        }

    # 同步抓取 00631L (正二) 60 分 K 作為對照
    l_available, l_price, l_rsi60 = False, 0.0, 50.0
    try:
        if demo:
            df60_l = generate_demo_60m(seed=631, base_price=22.0, n_bars=220)
        else:
            df60_l = fetch_yahoo_chart("00631L.TW", range_str="60d", interval="60m")
            if mis_quotes and "00631L" in mis_quotes:
                df60_l = overlay_mis_on_60m(df60_l, mis_quotes["00631L"])
        l_price = float(df60_l["Close"].iloc[-1])
        l_rsi60 = float(calc_rsi(df60_l["Close"], 60).iloc[-1])
        l_available = True
    except Exception:
        pass

    if rsi60 > 53.0:
        if mkt_above_pivot:
            status_label, status_color = "🔥 多頭順勢＋正二加速 (>53)", "#ef4444"
            alloc_text = "建議配置：00981A 70% ＋ 正二 30%（積極 50% / 50%）"
            action_hint = "大盤站上轉折線＋60K站上53，順勢持有至RSI<45；若大盤先跌破轉折線，先把正二換回00981A"
        else:
            status_label, status_color = "🔥 空頭反彈順勢 (>53｜不開槓桿)", "#f97316"
            alloc_text = "建議配置：00981A 100% ＋ 正二 0%（破轉折禁開槓桿）"
            action_hint = "60K站上53但大盤仍在轉折線下，先只做00981A、正二保持0%，跌破45全數清倉"
    elif rsi60 < 36.0:
        status_label, status_color = "⚡ 破底翻搶短區 (<36)", "#fbbf24"
        alloc_text = "建議配置：00981A 0% ＋ 正二 35% ＋ 現金 65%"
        action_hint = "觸發極端超賣！改用30%~35%正二搶短，反彈至RSI≥45或滿5交易日即全數出場"
    elif rsi60 < 45.0:
        status_label, status_color = "🛡️ 空手觀望區 (<45)", "#22c55e"
        alloc_text = "建議配置：00981A 0% ＋ 正二 0% ＋ 現金 100%"
        action_hint = f"低於45退場線全現金避險（距買點53差 {53.0 - rsi60:.1f} ｜ 距正二搶短36差 {rsi60 - 36.0:.1f}）"
    else:
        status_label, status_color = "⏸️ 緩衝觀察區 (45~53)", "#94a3b8"
        if mkt_above_pivot:
            alloc_text = "建議配置：維持原部位（空手不進場；多頭續抱 70/30 或 50/50）"
        else:
            alloc_text = "建議配置：維持原部位（大盤破轉折，若原本有正二先換回 00981A）"
        action_hint = "突破53進場順勢／跌破45全數清倉"

    pct_pos = max(0.0, min(100.0, (rsi60 - 25.0) / 50.0 * 100.0))
    return {
        "available": True,
        "price": round(price, 2),
        "rsi60": round(rsi60, 2),
        "pct_pos": round(pct_pos, 1),
        "l_available": l_available,
        "l_price": round(l_price, 2),
        "l_rsi60": round(l_rsi60, 2),
        "status_label": status_label,
        "status_color": status_color,
        "alloc_text": alloc_text,
        "action_hint": action_hint,
    }


def analyze_market(mkt_daily: pd.DataFrame, mkt_60m: pd.DataFrame) -> Dict:
    mkt_weekly = resample_ohlcv(mkt_daily, "W-FRI")
    # 使用月初索引 'MS'，確保當月所有週線透過 ffill 精準對齊「本月轉折（前兩月＋本月高低中值）」
    mkt_monthly = resample_ohlcv(mkt_daily, "MS")

    pivot_m = calc_trend_pivot_series(mkt_monthly)
    pivot_w = pivot_m.reindex(mkt_weekly.index, method="ffill")

    last_close = float(mkt_daily["Close"].iloc[-1])
    curr_pivot = float(pivot_m.dropna().iloc[-1])
    prev_pivot = float(pivot_m.dropna().iloc[-2]) if len(pivot_m.dropna()) >= 2 else curr_pivot

    # 預估下月轉折基準（以「上月 + 本月至今」試算；若下月未破此區間高低點即為下月轉折）
    next_hh = float(mkt_monthly["High"].tail(2).max())
    next_ll = float(mkt_monthly["Low"].tail(2).min())
    est_next_pivot = (next_hh + next_ll) / 2.0

    slope_score = 1 if curr_pivot >= prev_pivot else -1
    pos_score = 2 if last_close >= curr_pivot else -2
    iron_score = slope_score + pos_score

    score_map = {
        3: ("明確多頭", "80% ~ 100%（可滿倉）", "#dc2626"),
        1: ("多空變盤", "30% ~ 50%（小心試單）", "#d97706"),
        -1: ("殺低轉機", "0% ~ 20%（僅低接轉機）", "#2563eb"),
        -3: ("明確空頭", "0% ~ 20%（空頭六法）", "#16a34a"),
    }
    regime_label, alloc_guide, regime_color = score_map[iron_score]

    k_streak = calc_k_streak(mkt_weekly)

    peak_52w = float(mkt_daily["High"].tail(252).max())
    drawdown_pct = (last_close / peak_52w - 1.0) * 100.0

    dif, macd_sig = calc_macd(mkt_daily["Close"], CONFIG["MACD_FAST"], CONFIG["MACD_SLOW"], CONFIG["MACD_SIGNAL"])
    valid_dif = dif.dropna()
    curr_dif = float(valid_dif.iloc[-1])
    prev_dif_5d = float(valid_dif.iloc[-6]) if len(valid_dif) >= 6 else curr_dif
    dif_rising = curr_dif >= prev_dif_5d
    dif_dir_label = "DIF 往上推 ↗（回檔找買點）" if dif_rising else "DIF 往下彎 ↘（高檔退潮防守）"
    dif_pct = float((valid_dif <= curr_dif).mean())
    if dif_pct >= CONFIG["MACD_TOP_PCT"]:
        macd_zone = f"⚠ 頂天警戒區（歷史前 {(1 - dif_pct) * 100:.0f}%）"
    elif dif_pct <= CONFIG["MACD_BOT_PCT"]:
        macd_zone = f"★ 頂地轉機區（歷史後 {dif_pct * 100:.0f}%）"
    else:
        macd_zone = f"中性安全區（分位數 {dif_pct * 100:.0f}%）"

    rsi60_series = calc_rsi(mkt_60m["Close"], CONFIG["RSI_60M_PERIOD"])
    curr_rsi60 = float(rsi60_series.iloc[-1])
    podifan_triggered = curr_rsi60 < CONFIG["RSI_60M_OVERSOLD"]
    podifan_label = "★ 觸發破底翻！空單強制回補" if podifan_triggered else f"未觸發（門檻 < {CONFIG['RSI_60M_OVERSOLD']:.0f}）"

    return {
        "last_date": mkt_daily.index[-1].strftime("%Y-%m-%d"),
        "last_close": round(last_close, 2),
        "curr_pivot": round(curr_pivot, 2),
        "prev_pivot": round(prev_pivot, 2),
        "est_next_pivot": round(est_next_pivot, 2),
        "slope_dir": "向上 (+1)" if slope_score > 0 else "向下 (-1)",
        "pos_dir": "轉折之上 (+2)" if pos_score > 0 else "轉折之下 (-2)",
        "iron_score": iron_score,
        "regime_label": regime_label,
        "alloc_guide": alloc_guide,
        "regime_color": regime_color,
        "k_streak": k_streak,
        "drawdown_pct": round(drawdown_pct, 2),
        "curr_dif": round(curr_dif, 2),
        "dif_rising": dif_rising,
        "dif_dir_label": dif_dir_label,
        "dif_pct": round(dif_pct * 100, 1),
        "macd_zone": macd_zone,
        "curr_rsi60": round(curr_rsi60, 2),
        "podifan_triggered": podifan_triggered,
        "podifan_label": podifan_label,
        "weekly_chart": {
            "dates": [d.strftime("%Y-%m-%d") for d in mkt_weekly.tail(78).index],
            "open": [round(float(x), 2) for x in mkt_weekly["Open"].tail(78)],
            "high": [round(float(x), 2) for x in mkt_weekly["High"].tail(78)],
            "low": [round(float(x), 2) for x in mkt_weekly["Low"].tail(78)],
            "close": [round(float(x), 2) for x in mkt_weekly["Close"].tail(78)],
            "pivot": [None if pd.isna(x) else round(float(x), 2) for x in pivot_w.tail(78)],
        },
        "macd_chart": {
            "dates": [d.strftime("%Y-%m-%d") for d in mkt_daily.tail(360).index],
            "dif": [round(float(x), 2) for x in dif.tail(360)],
            "sig": [round(float(x), 2) for x in macd_sig.tail(360)],
        },
        "rsi60_chart": {
            "dates": [d.strftime("%m-%d %H:%M") for d in mkt_60m.tail(120).index],
            "rsi60": [round(float(x), 2) for x in rsi60_series.tail(120)],
        },
    }


def screen_stocks(watchlist: List[Tuple[str, str, str, float]], stock_data: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for item in watchlist:
        ticker, name, sector = item[0], item[1], item[2]
        mcap_yi = item[3] if len(item) > 3 else 0.0
        pack = stock_data.get(ticker)
        if pack is None:
            continue
        df_d = pack["daily"] if isinstance(pack, dict) else pack
        df_60 = pack.get("m60", pd.DataFrame()) if isinstance(pack, dict) else pd.DataFrame()
        if df_d is None or len(df_d) < 90:
            continue

        df_w = resample_ohlcv(df_d, "W-FRI")
        df_m = resample_ohlcv(df_d, "MS")
        if len(df_m) < 6:
            continue

        close = float(df_d["Close"].iloc[-1])
        chg_pct = (close / float(df_d["Close"].iloc[-2]) - 1.0) * 100.0

        # 原版指標
        m_wr = calc_williams_r_tw(df_m, CONFIG["MONTH_WR_PERIOD"])
        m_rsi = calc_rsi(df_m["Close"], CONFIG["MONTH_RSI_PERIOD"])
        m_pdi, m_mdi, _ = calc_dmi(df_m, CONFIG["MONTH_DMI_PERIOD"])
        m_mtm, m_mtm_ma = calc_mtm(df_m["Close"], CONFIG["MONTH_MTM_PERIOD"], CONFIG["MONTH_MTM_MA"])
        w_vr = calc_vr(df_w, CONFIG["VR_PERIOD"])

        d_rsi = calc_rsi(df_d["Close"], CONFIG["DAY_RSI_PERIOD"])
        d_wr = calc_williams_r_tw(df_d, 14)
        d_pdi, d_mdi, _ = calc_dmi(df_d, 14)

        # 網友改版指標：卦4階梯防守價(近3月高低中值)、月RSI(4)、週/月RSI(60)、日/60分RSI(60)
        g4_step_series = calc_trend_pivot_series(df_m)
        g4_step_price = float(g4_step_series.dropna().iloc[-1]) if not g4_step_series.dropna().empty else close
        g4_dist_pct = (close / g4_step_price - 1.0) * 100.0 if g4_step_price > 0 else 0.0

        m_rsi4 = calc_rsi(df_m["Close"], 4)
        w_rsi60 = calc_rsi(df_w["Close"], 60)
        d_rsi60 = calc_rsi(df_d["Close"], 60)
        curr_m_rsi4 = float(m_rsi4.iloc[-1])
        curr_w_rsi60 = float(w_rsi60.iloc[-1])
        curr_d_rsi60 = float(d_rsi60.iloc[-1])
        if df_60 is not None and len(df_60) >= 65:
            curr_60m_rsi60 = float(calc_rsi(df_60["Close"], 60).iloc[-1])
        else:
            curr_60m_rsi60 = np.nan

        curr_m_wr = float(m_wr.iloc[-1])
        prev_m_wr = float(m_wr.iloc[-2])
        curr_m_rsi = float(m_rsi.iloc[-1])
        prev_m_rsi = float(m_rsi.iloc[-2])
        curr_pdi = float(m_pdi.iloc[-1]) if not pd.isna(m_pdi.iloc[-1]) else 0.0
        curr_mdi = float(m_mdi.iloc[-1]) if not pd.isna(m_mdi.iloc[-1]) else 0.0
        curr_mtm = float(m_mtm.iloc[-1]) if not pd.isna(m_mtm.iloc[-1]) else 0.0
        curr_mtm_ma = float(m_mtm_ma.iloc[-1]) if not pd.isna(m_mtm_ma.iloc[-1]) else 0.0
        curr_w_vr = float(w_vr.iloc[-1]) if not pd.isna(w_vr.iloc[-1]) else 100.0
        curr_d_rsi = float(d_rsi.iloc[-1])

        # 原版條件
        g1_bull = curr_pdi > curr_mdi
        g2_bull = (curr_mtm > 0) and (curr_mtm >= curr_mtm_ma)
        g3_super = curr_m_rsi > CONFIG["MONTH_RSI_SUPER"]
        g4_bull = curr_m_wr < 50.0
        d_attack = curr_d_rsi > CONFIG["DAY_RSI_ATTACK"]
        vr_strong = curr_w_vr >= 120.0

        three_holes = (
            (d_rsi.iloc[-1] > d_rsi.iloc[-2] and d_rsi.iloc[-2] < 40)
            and (d_wr.iloc[-1] < d_wr.iloc[-2] and d_wr.iloc[-2] > 70)
            and (d_pdi.iloc[-1] > d_pdi.iloc[-2])
        )

        dna_score = int(g4_bull) + int(g3_super) + int(g1_bull) + int(g2_bull) + int(d_attack) + int(vr_strong)

        if g4_bull and g3_super:
            signal = "飆股加速 (月RSI>77)"
            sig_code = "SUPER"
        elif g4_bull and prev_m_wr >= 50.0 and df_m["Close"].iloc[-1] >= df_m["Open"].iloc[-1]:
            signal = "第一買點候選 (剛站上卦四)"
            sig_code = "BUY1"
        elif g4_bull and prev_m_rsi > CONFIG["MONTH_RSI_SUPER"] and not g3_super:
            signal = "跌破卦三警訊 (減碼50%)"
            sig_code = "TRIM"
        elif g4_bull and d_attack:
            signal = "多頭攻擊 (日RSI>57)"
            sig_code = "ATTACK"
        elif g4_bull and three_holes:
            signal = "三洞回檔切入"
            sig_code = "HOLE"
        elif g4_bull:
            signal = "多頭續抱 (守卦四)"
            sig_code = "HOLD"
        else:
            signal = "空頭下威廉 (觀望/出清)"
            sig_code = "BEAR"

        # 網友改版條件與選股池判定
        mod_g2_bull = curr_mtm > 0.0
        mod_g3_bull = (curr_w_rsi60 > 50.0) and (curr_m_rsi4 > 50.0)
        d_in_sweet = 53.0 <= curr_d_rsi60 <= 57.0
        m60_in_sweet = (not pd.isna(curr_60m_rsi60)) and (53.0 <= curr_60m_rsi60 <= 57.0)
        mod_sweet = g1_bull and (d_in_sweet or m60_in_sweet)
        mod_defend = g1_bull and g4_bull and (-2.0 <= g4_dist_pct <= 4.0)
        mod_score = int(g1_bull) + int(mod_g2_bull) + int(mod_g3_bull) + int(g4_bull) + int(d_in_sweet or m60_in_sweet)
        in_mod_pool = bool(mod_sweet or (g1_bull and g4_bull) or (g1_bull and mod_g2_bull and curr_w_rsi60 > 50.0))

        if mod_sweet:
            mod_label = "★ 改版甜蜜買點 (53~57)"
            mod_code = "MOD_SWEET"
        elif mod_defend:
            mod_label = "改版回測卦4階梯"
            mod_code = "MOD_DEFEND"
        elif in_mod_pool:
            mod_label = "改版多頭池 (卦1陽)"
            mod_code = "MOD_BULL"
        else:
            mod_label = "未達改版條件"
            mod_code = "MOD_WAIT"

        rows.append({
            "代號": ticker.replace(".TW", "").replace(".TWO", ""),
            "名稱": name,
            "族群": sector,
            "市值(億)": round(mcap_yi, 1),
            "收盤價": round(close, 2),
            "日漲跌%": round(chg_pct, 2),
            "DNA分數": dna_score,
            "訊號分類": signal,
            "sig_code": sig_code,
            "卦四_月W%R": round(curr_m_wr, 1),
            "卦四_階梯防守價": round(g4_step_price, 2),
            "距防守價%": round(g4_dist_pct, 1),
            "卦三_月RSI": round(curr_m_rsi, 1),
            "月RSI4": round(curr_m_rsi4, 1),
            "週RSI60": round(curr_w_rsi60, 1),
            "日RSI60": round(curr_d_rsi60, 1),
            "分60_RSI60": None if pd.isna(curr_60m_rsi60) else round(curr_60m_rsi60, 1),
            "卦一_+DI": round(curr_pdi, 1),
            "卦一_陽": bool(g1_bull),
            "卦二_月MTM": round(curr_mtm, 1),
            "日RSI(攻擊)": round(curr_d_rsi, 1),
            "週VR(量能)": round(curr_w_vr, 0),
            "改版分數": mod_score,
            "改版訊號": mod_label,
            "mod_code": mod_code,
            "in_mod_pool": in_mod_pool,
        })

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df = res_df.sort_values(by=["in_mod_pool", "改版分數", "DNA分數", "卦三_月RSI"], ascending=[False, False, False, False]).reset_index(drop=True)
    return res_df


# ==============================================================================
# 產出單檔互動式自動更新 HTML 儀表板
# ==============================================================================
def build_html_dashboard(market: Dict, stocks_df: pd.DataFrame, out_html: str, demo: bool = False):
    now_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    stocks_records = stocks_df.to_dict(orient="records") if not stocks_df.empty else []
    strong_cnt = int((stocks_df["DNA分數"] >= 4).sum()) if not stocks_df.empty else 0
    mod_pool_cnt = int(stocks_df["in_mod_pool"].sum()) if not stocks_df.empty else 0
    mod_sweet_cnt = int((stocks_df["mod_code"] == "MOD_SWEET").sum()) if not stocks_df.empty else 0
    total_cnt = len(stocks_records)
    pivot_diff = market["last_close"] - market["curr_pivot"]
    pivot_diff_pct = (pivot_diff / market["curr_pivot"] * 100.0) if market["curr_pivot"] else 0.0
    diff_cls = "up" if pivot_diff >= 0 else "down"
    diff_sign = "+" if pivot_diff >= 0 else ""
    etf = market.get("etf_00981a", {"available": False, "price": 0.0, "rsi60": 50.0, "pct_pos": 50.0, "l_available": False, "l_price": 0.0, "l_rsi60": 50.0, "status_label": "未啟用", "status_color": "#94a3b8", "alloc_text": "", "action_hint": ""})
    etf_l_str = f" ｜ 正二(00631L)：NT$ {etf['l_price']:.2f} (RSI {etf['l_rsi60']})" if etf.get("l_available") else ""

    demo_banner = (
        '<div class="demo-banner">DEMO 模擬資料預覽 — 請執行 <code>python commander_dashboard.py</code> 抓取真實台股</div>'
        if demo else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta http-equiv="refresh" content="{CONFIG['AUTO_REFRESH_SEC']}" />
  <title>股市司令・台股即時儀表板</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #0b1120;
      --surface: #131c31;
      --card: #1b263b;
      --card-border: #2c3b55;
      --text: #f8fafc;
      --muted: #94a3b8;
      --up: #f87171;
      --up-strong: #ef4444;
      --down: #4ade80;
      --down-strong: #22c55e;
      --gold: #fbbf24;
      --purple: #c084fc;
      --blue: #60a5fa;
      --safe-bottom: env(safe-area-inset-bottom, 0px);
    }}
    * {{ box-sizing: border-box; -webkit-tap-highlight-color: transparent; }}
    html {{ scroll-behavior: smooth; -webkit-text-size-adjust: 100%; }}
    html, body {{
      max-width: 100%;
      overflow-x: hidden;
    }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang TC", "Noto Sans TC", "Microsoft JhengHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      padding-bottom: calc(74px + var(--safe-bottom));
    }}
    .demo-banner {{
      background: linear-gradient(90deg, #b45309, #d97706);
      color: #fff;
      text-align: center;
      padding: 8px 12px;
      font-size: 12px;
      font-weight: 600;
    }}
    .demo-banner code {{
      background: rgba(0,0,0,0.28);
      padding: 1px 5px;
      border-radius: 4px;
    }}

    /* Top Sticky Bar */
    .top-bar {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(11, 17, 32, 0.88);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border-bottom: 1px solid rgba(51, 65, 85, 0.7);
      padding: 10px 16px;
    }}
    .top-bar-inner {{
      max-width: 1380px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }}
    .brand-title {{
      font-size: 17px;
      font-weight: 700;
      letter-spacing: 0.3px;
      margin: 0;
    }}
    .brand-sub {{
      font-size: 11px;
      color: var(--muted);
      margin-top: 1px;
    }}
    .regime-pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 700;
      background: rgba(255,255,255,0.06);
      border: 1.5px solid {market['regime_color']};
      color: {market['regime_color']};
      white-space: nowrap;
    }}

    .container {{
      max-width: 1380px;
      margin: 0 auto;
      padding: 14px 16px 24px;
    }}

    /* Hero Market Summary Card */
    .hero-card {{
      background: linear-gradient(145deg, #1b263b 0%, #111a2e 100%);
      border: 1px solid var(--card-border);
      border-left: 4px solid {market['regime_color']};
      border-radius: 16px;
      padding: 16px 18px;
      margin-bottom: 12px;
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 14px;
      align-items: center;
    }}
    .hero-price-label {{
      font-size: 12px;
      color: var(--muted);
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .hero-price {{
      font-size: 34px;
      font-weight: 800;
      letter-spacing: -0.5px;
      line-height: 1.15;
      margin: 4px 0;
      font-variant-numeric: tabular-nums;
    }}
    .hero-diff {{
      font-size: 13px;
      font-weight: 600;
    }}
    .hero-pivots {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }}
    .pivot-box {{
      background: rgba(11, 17, 32, 0.55);
      border: 1px solid rgba(51, 65, 85, 0.7);
      border-radius: 12px;
      padding: 10px 11px;
    }}
    .pivot-box .lbl {{
      font-size: 11px;
      color: var(--muted);
      margin-bottom: 3px;
    }}
    .pivot-box .val {{
      font-size: 16px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }}

    /* 2x2 / 4-col Bento KPI Grid */
    .bento-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 16px;
    }}
    .bento-card {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 14px;
      padding: 12px 14px;
    }}
    .bento-lbl {{
      font-size: 11.5px;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .bento-val {{
      font-size: 17px;
      font-weight: 700;
      line-height: 1.3;
      margin-bottom: 3px;
    }}
    .bento-sub {{
      font-size: 11.5px;
      color: #cbd5e1;
    }}

    /* 00981A Dedicated Strategy Card */
    .etf-card {{
      background: linear-gradient(135deg, #172338 0%, #111a2e 100%);
      border: 1px solid var(--card-border);
      border-left: 4px solid {etf['status_color']};
      border-radius: 14px;
      padding: 13px 16px;
      margin-bottom: 16px;
      display: grid;
      grid-template-columns: 1.15fr 1.25fr 1.2fr;
      gap: 14px;
      align-items: center;
    }}
    .etf-head {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .etf-title {{ font-size: 14.5px; font-weight: 800; }}
    .etf-price {{ font-size: 18px; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 4px; }}
    .etf-quotes {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 8px; }}
    .etf-qbox {{ background: rgba(11, 17, 32, 0.58); border: 1px solid rgba(51, 65, 85, 0.7); border-radius: 10px; padding: 8px 10px; min-width: 0; }}
    .etf-qlbl {{ font-size: 11px; color: var(--muted); }}
    .etf-qval {{ font-size: 16px; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 2px; }}
    .etf-qrsi {{ font-size: 11.5px; color: #cbd5e1; margin-top: 1px; }}
    .etf-alloc {{ display: block; width: 100%; margin-top: 8px; padding: 7px 10px; border-radius: 9px; background: rgba(56,189,248,0.13); border: 1px solid rgba(56,189,248,0.38); color: #e0f2fe; font-size: 12.5px; font-weight: 700; line-height: 1.45; }}
    .etf-badge {{
      display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
      border: 1px solid {etf['status_color']}; color: {etf['status_color']}; background: rgba(255,255,255,0.05);
    }}
    .etf-gauge-wrap {{ width: 100%; }}
    .etf-gauge-top {{ display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }}
    .etf-gauge-track {{
      position: relative; height: 10px; border-radius: 999px;
      background: linear-gradient(90deg, #fbbf24 0%, #fbbf24 22%, #22c55e 22%, #22c55e 40%, #64748b 40%, #64748b 56%, #ef4444 56%, #ef4444 100%);
    }}
    .etf-gauge-dot {{
      position: absolute; top: 50%; transform: translate(-50%, -50%);
      width: 14px; height: 14px; border-radius: 50%; background: #fff;
      border: 2.5px solid #0f172a; box-shadow: 0 0 8px rgba(255,255,255,0.8);
    }}
    .etf-gauge-ticks {{ display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-top: 4px; }}
    .etf-hint {{ font-size: 12.5px; color: #e2e8f0; line-height: 1.45; }}

    /* Charts Section */
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin: 18px 0 10px;
      gap: 8px;
    }}
    .section-title {{
      font-size: 16px;
      font-weight: 700;
      margin: 0;
    }}
    .section-hint {{
      font-size: 11.5px;
      color: var(--muted);
    }}
    .seg-control {{
      display: none;
      background: var(--surface);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 4px;
      gap: 4px;
      margin-bottom: 10px;
    }}
    .seg-btn {{
      flex: 1;
      border: none;
      background: transparent;
      color: var(--muted);
      padding: 8px 6px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }}
    .seg-btn.active {{
      background: #2563eb;
      color: #fff;
    }}
    .charts-grid {{
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 14px;
      margin-bottom: 18px;
    }}
    .charts-side {{
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 14px;
    }}
    .panel-title {{
      font-size: 14px;
      font-weight: 700;
      margin: 0 0 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .panel-title .hint {{
      font-size: 11.5px;
      font-weight: 400;
      color: var(--muted);
    }}

    /* Screener Controls */
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
    }}
    .filter-scroll {{
      display: flex;
      gap: 6px;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: none;
      padding-bottom: 2px;
      max-width: 100%;
    }}
    .filter-scroll::-webkit-scrollbar {{ display: none; }}
    button.filter-btn {{
      background: var(--surface);
      color: #cbd5e1;
      border: 1px solid var(--card-border);
      padding: 7px 12px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      flex-shrink: 0;
    }}
    button.filter-btn.active {{
      background: #2563eb;
      color: #fff;
      border-color: #3b82f6;
    }}
    .search-row {{
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }}
    input.search-box, select.sort-select {{
      background: var(--surface);
      border: 1px solid var(--card-border);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 10px;
      font-size: 13.5px;
    }}
    input.search-box {{ width: 190px; }}
    select.sort-select {{ display: none; }}

    /* Desktop Table */
    .table-wrap {{ overflow-x: auto; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 10px 9px;
      border-bottom: 1px solid #2c3b55;
      text-align: right;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    th {{
      background: var(--surface);
      color: var(--muted);
      font-weight: 600;
      cursor: pointer;
      user-select: none;
    }}
    th:nth-child(1), th:nth-child(2), th:nth-child(3), th:nth-child(7),
    td:nth-child(1), td:nth-child(2), td:nth-child(3), td:nth-child(7) {{
      text-align: left;
    }}
    tbody tr:hover {{ background: rgba(59, 130, 246, 0.10); }}

    /* Mobile Stock Cards */
    .stock-cards {{
      display: none;
      flex-direction: column;
      gap: 10px;
    }}
    .s-card {{
      background: var(--surface);
      border: 1px solid var(--card-border);
      border-radius: 14px;
      padding: 12px 14px;
    }}
    .s-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .s-name-line {{
      display: flex;
      align-items: baseline;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .s-code {{ font-size: 15px; font-weight: 800; }}
    .s-name {{ font-size: 15px; font-weight: 700; }}
    .s-sector {{
      font-size: 11px;
      color: var(--muted);
      background: rgba(148,163,184,0.14);
      padding: 1px 6px;
      border-radius: 6px;
    }}
    .s-price-box {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .s-price {{ font-size: 16px; font-weight: 800; }}
    .s-chg {{ font-size: 12.5px; font-weight: 700; }}
    .s-mid {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .s-metrics {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
      background: rgba(11, 17, 32, 0.55);
      border-radius: 10px;
      padding: 8px 6px;
      text-align: center;
    }}
    .s-m-lbl {{ font-size: 10.5px; color: var(--muted); }}
    .s-m-val {{ font-size: 13px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }}

    .badge {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
    }}
    .badge-SUPER  {{ background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid #ef4444; }}
    .badge-BUY1   {{ background: rgba(245,158,11,0.2); color: #fcd34d; border: 1px solid #f59e0b; }}
    .badge-ATTACK {{ background: rgba(168,85,247,0.2); color: #d8b4fe; border: 1px solid #a855f7; }}
    .badge-HOLE   {{ background: rgba(59,130,246,0.2); color: #93c5fd; border: 1px solid #3b82f6; }}
    .badge-HOLD   {{ background: rgba(148,163,184,0.18); color: #e2e8f0; border: 1px solid #64748b; }}
    .badge-TRIM   {{ background: rgba(249,115,22,0.2); color: #fdba74; border: 1px solid #f97316; }}
    .badge-BEAR   {{ background: rgba(34,197,94,0.15); color: #86efac; border: 1px solid #22c55e; }}
    .badge-MOD_SWEET  {{ background: rgba(236,72,153,0.22); color: #f9a8d4; border: 1px solid #ec4899; }}
    .badge-MOD_DEFEND {{ background: rgba(245,158,11,0.22); color: #fde68a; border: 1px solid #f59e0b; }}
    .badge-MOD_BULL   {{ background: rgba(14,165,233,0.22); color: #7dd3fc; border: 1px solid #0ea5e9; }}
    .badge-MOD_WAIT   {{ background: rgba(100,116,139,0.15); color: #94a3b8; border: 1px solid #475569; }}
    .up {{ color: var(--up); font-weight: 700; }}
    .down {{ color: var(--down); font-weight: 700; }}
    .score-pill {{
      display: inline-block;
      min-width: 34px;
      text-align: center;
      padding: 2px 7px;
      border-radius: 7px;
      font-size: 12px;
      font-weight: 700;
      background: #0f172a;
      border: 1px solid #475569;
    }}

    /* Bottom iPhone Tab Bar */
    .bottom-nav {{
      display: none;
      position: fixed;
      left: 0; right: 0; bottom: 0;
      z-index: 50;
      background: rgba(15, 23, 42, 0.94);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border-top: 1px solid rgba(51, 65, 85, 0.8);
      padding: 8px 12px calc(8px + var(--safe-bottom));
      justify-content: space-around;
    }}
    .bottom-nav a {{
      color: var(--muted);
      text-decoration: none;
      font-size: 11.5px;
      font-weight: 600;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 2px;
      padding: 2px 14px;
    }}
    .bottom-nav a.active {{ color: var(--blue); }}
    .bottom-nav .ico {{ font-size: 17px; line-height: 1; }}

    /* One-Click Live Refresh Button & Token Modal */
    .top-actions {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }}
    .refresh-btn {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 6px 11px;
      border-radius: 999px;
      border: 1px solid #3b82f6;
      background: rgba(37, 99, 235, 0.22);
      color: #dbeafe;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s;
    }}
    .refresh-btn:hover {{ background: #2563eb; color: #fff; }}
    .refresh-btn:disabled {{ opacity: 0.72; cursor: wait; }}
    .token-cfg-btn {{
      border: 1px solid var(--card-border);
      background: rgba(255,255,255,0.05);
      color: var(--muted);
      border-radius: 999px;
      padding: 5px 8px;
      font-size: 12px;
      cursor: pointer;
    }}
    .modal-backdrop {{
      display: none;
      position: fixed;
      inset: 0;
      z-index: 100;
      background: rgba(2, 6, 23, 0.78);
      backdrop-filter: blur(6px);
      align-items: center;
      justify-content: center;
      padding: 16px;
    }}
    .modal-backdrop.open {{ display: flex; }}
    .modal-box {{
      width: 100%;
      max-width: 420px;
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 18px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.5);
    }}
    .modal-title {{ font-size: 16px; font-weight: 700; margin: 0 0 8px; }}
    .modal-desc {{ font-size: 12.5px; color: #cbd5e1; margin: 0 0 12px; line-height: 1.55; }}
    .modal-input {{
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--card-border);
      color: var(--text);
      padding: 10px 12px;
      border-radius: 10px;
      font-size: 13px;
      margin-bottom: 12px;
    }}
    .modal-actions {{
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .toast-bar {{
      display: none;
      position: fixed;
      left: 50%;
      bottom: calc(82px + var(--safe-bottom));
      transform: translateX(-50%);
      z-index: 90;
      background: rgba(15, 23, 42, 0.96);
      border: 1px solid #3b82f6;
      color: #f8fafc;
      padding: 9px 16px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 600;
      box-shadow: 0 8px 24px rgba(0,0,0,0.45);
      max-width: 92vw;
      text-align: center;
    }}

    /* Responsive Breakpoints (iPhone & Mobile) */
    .hero-card > *, .bento-card, .etf-card > *, .panel, .charts-grid > * {{ min-width: 0; }}
    .hero-price-label {{ flex-wrap: wrap; row-gap: 2px; }}
    @media (max-width: 1024px) {{
      .hero-card {{ grid-template-columns: 1fr; }}
      .etf-card {{ grid-template-columns: 1fr; gap: 10px; }}
      .bento-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .charts-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 768px) {{
      body {{ padding-bottom: calc(76px + var(--safe-bottom)); }}
      .top-bar {{ padding: 8px 12px; }}
      .top-bar-inner {{ flex-direction: column; align-items: stretch; gap: 8px; }}
      .top-actions {{ width: 100%; justify-content: space-between; gap: 6px; }}
      .top-actions .regime-pill {{ margin-left: auto; font-size: 11.5px; padding: 4px 9px; }}
      .refresh-btn {{ padding: 5px 10px; font-size: 12px; }}
      .container {{ padding: 10px 12px 18px; }}
      .brand-title {{ font-size: 15.5px; }}
      .brand-sub {{ font-size: 11px; }}
      .hero-card {{ padding: 14px; gap: 10px; }}
      .hero-price {{ font-size: 28px; }}
      .hero-pivots {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }}
      .pivot-box {{ padding: 7px 6px; }}
      .pivot-box .lbl {{ font-size: 10px; }}
      .pivot-box .val {{ font-size: 13.5px; }}
      .bento-grid {{ gap: 8px; }}
      .bento-card {{ padding: 10px 11px; }}
      .bento-lbl {{ font-size: 11px; }}
      .bento-val {{ font-size: 14px; line-height: 1.3; }}
      .bento-sub {{ font-size: 11px; line-height: 1.35; }}
      .etf-card {{ padding: 12px 13px; gap: 10px; }}
      .etf-title {{ font-size: 14px; }}
      .etf-qval {{ font-size: 15px; }}
      .etf-alloc {{ font-size: 12px; }}
      .seg-control {{ display: flex; }}
      .chart-slot {{ display: none; }}
      .chart-slot.active {{ display: block; }}
      #chart-market {{ height: 300px !important; }}
      #chart-macd, #chart-rsi60 {{ height: 220px !important; }}
      .panel {{ padding: 12px; border-radius: 14px; }}
      .table-wrap {{ display: none; }}
      .stock-cards {{ display: flex; }}
      .search-row {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; width: 100%; }}
      input.search-box {{ grid-column: 1 / -1; width: 100%; }}
      select.sort-select {{ display: block; width: 100%; min-width: 0; font-size: 12.5px; padding: 8px 8px; }}
      #export-csv-btn {{ white-space: nowrap; padding: 8px 12px; }}
      .s-metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }}
      .bottom-nav {{ display: flex; }}
    }}
  </style>
</head>
<body>
  {demo_banner}
  <header class="top-bar">
    <div class="top-bar-inner">
      <div>
        <h1 class="brand-title">股市司令・台股儀表板</h1>
        <div class="brand-sub">資料 {market['last_date']} ｜ 更新 {now_str}</div>
      </div>
      <div class="top-actions">
        <button id="refresh-now-btn" class="refresh-btn" title="立即觸發 GitHub Actions 抓取最新即時數據">🔄 更新</button>
        <button id="token-cfg-btn" class="token-cfg-btn" title="設定或清除本機 GitHub Token">⚙</button>
        <div class="regime-pill">{market['iron_score']:+d} 分・{market['regime_label']}</div>
      </div>
    </div>
  </header>

  <main class="container">
    <section id="sec-market" class="hero-card">
      <div>
        <div class="hero-price-label">
          <span>加權指數 ^TWII</span>
          <span>｜ 建議持股 {market['alloc_guide']}</span>
        </div>
        <div class="hero-price">{market['last_close']:,.2f}</div>
        <div class="hero-diff">
          距本月轉折：<span class="{diff_cls}">{diff_sign}{pivot_diff:,.2f} 點 ({diff_sign}{pivot_diff_pct:.1f}%)</span>
        </div>
      </div>
      <div class="hero-pivots">
        <div class="pivot-box">
          <div class="lbl">本月轉折(近3月)</div>
          <div class="val" style="color: var(--purple);">{market['curr_pivot']:,.0f}</div>
        </div>
        <div class="pivot-box">
          <div class="lbl">下月基準</div>
          <div class="val" style="color: var(--gold);">{market['est_next_pivot']:,.0f}</div>
        </div>
        <div class="pivot-box">
          <div class="lbl">近一年回檔</div>
          <div class="val down">{market['drawdown_pct']}%</div>
        </div>
      </div>
    </section>

    <section class="bento-grid">
      <div class="bento-card">
        <div class="bento-lbl">週線 6K（轉機／危機）</div>
        <div class="bento-val">{market['k_streak']['status']}</div>
        <div class="bento-sub">腰斬崩盤線 -50%</div>
      </div>
      <div class="bento-card">
        <div class="bento-lbl">60分K 破底翻 RSI(60)</div>
        <div class="bento-val" style="color: {'#fbbf24' if market['podifan_triggered'] else '#f8fafc'};">{market['curr_rsi60']}</div>
        <div class="bento-sub">{market['podifan_label']}</div>
      </div>
      <div class="bento-card">
        <div class="bento-lbl">長週期 MACD (201/202/200)</div>
        <div class="bento-val">{market['macd_zone']}</div>
        <div class="bento-sub">{market.get('dif_dir_label', '')} ｜ DIF {market['curr_dif']}</div>
      </div>
      <div class="bento-card">
        <div class="bento-lbl">強勢股 ／ 網友改版池</div>
        <div class="bento-val" style="color: {'var(--up)' if (strong_cnt + mod_pool_cnt) > 0 else 'var(--muted)'};">原版 {strong_cnt} ｜ 改版 {mod_pool_cnt} 檔</div>
        <div class="bento-sub">甜蜜買點(53~57)：{mod_sweet_cnt} 檔</div>
      </div>
    </section>

    <section class="etf-card" id="sec-00981a">
      <div>
        <div class="etf-head">
          <span class="etf-title">🎯 00981A ＋ 正二(00631L) 策略監控</span>
          <span class="etf-badge">{etf['status_label']}</span>
        </div>
        <div class="etf-quotes">
          <div class="etf-qbox">
            <div class="etf-qlbl">00981A 主動台股增長</div>
            <div class="etf-qval">NT$ {etf['price']:.2f}</div>
            <div class="etf-qrsi">60K RSI(60)：<strong style="color:#f8fafc;">{etf['rsi60']}</strong></div>
          </div>
          <div class="etf-qbox">
            <div class="etf-qlbl">00631L 元大台灣50正2</div>
            <div class="etf-qval">NT$ {etf.get('l_price', 0.0):.2f}</div>
            <div class="etf-qrsi">60K RSI(60)：<strong style="color:#f8fafc;">{etf.get('l_rsi60', 50.0)}</strong></div>
          </div>
        </div>
        <div class="etf-alloc">{etf.get('alloc_text', '')}</div>
      </div>
      <div class="etf-gauge-wrap">
        <div class="etf-gauge-top">
          <span>正二搶短 &lt;36</span>
          <span>空手 &lt;45</span>
          <span>順勢 &gt;53</span>
        </div>
        <div class="etf-gauge-track">
          <div class="etf-gauge-dot" style="left: {etf['pct_pos']}%;"></div>
        </div>
        <div class="etf-gauge-ticks"><span>25</span><span>36</span><span>45</span><span>53</span><span>75</span></div>
      </div>
      <div class="etf-hint">{etf['action_hint']}</div>
    </section>

    <section id="sec-charts">
      <div class="seg-control" id="chart-tabs">
        <button class="seg-btn active" data-target="slot-market">週K＋轉折</button>
        <button class="seg-btn" data-target="slot-macd">長週期MACD</button>
        <button class="seg-btn" data-target="slot-rsi60">60分破底翻</button>
      </div>

      <div class="charts-grid">
        <div class="panel chart-slot active" id="slot-market">
          <div class="panel-title">
            <span>大盤週 K ＋ 轉折線 N</span>
            <span class="hint">紫線：前兩月＋本月 (高+低)÷2</span>
          </div>
          <div id="chart-market" style="height: 360px;"></div>
        </div>
        <div class="charts-side">
          <div class="panel chart-slot" id="slot-macd">
            <div class="panel-title">
              <span>超長週期 MACD（頂天／頂地）</span>
              <span class="hint">201 / 202 / 200</span>
            </div>
            <div id="chart-macd" style="height: 195px;"></div>
          </div>
          <div class="panel chart-slot" id="slot-rsi60">
            <div class="panel-title">
              <span>60 分 K 破底翻 RSI(60)</span>
              <span class="hint">破紅虛線 34 ＝ 空單回補</span>
            </div>
            <div id="chart-rsi60" style="height: 195px;"></div>
          </div>
        </div>
      </div>
    </section>

    <section id="sec-stocks" class="panel">
      <div class="panel-title">
        <span>全市場強勢股清單（市值 ≧ 50 億）</span>
        <span class="hint">月 W%R &lt; 50 ＝ 多頭卦四</span>
      </div>
      <div class="toolbar">
        <div class="filter-scroll" id="filter-buttons">
          <button class="filter-btn active" data-filter="MOD_POOL">🔥 網友改版池 ({mod_pool_cnt})</button>
          <button class="filter-btn" data-filter="ALL">全部 ({total_cnt})</button>
          <button class="filter-btn" data-filter="MOD_SWEET">🎯 甜蜜買點53~57 ({mod_sweet_cnt})</button>
          <button class="filter-btn" data-filter="STRONG">原版強勢 DNA≧4</button>
          <button class="filter-btn" data-filter="SUPER">飆股 月RSI&gt;77</button>
          <button class="filter-btn" data-filter="BUY1">第一買點</button>
          <button class="filter-btn" data-filter="ATTACK">日線攻擊</button>
          <button class="filter-btn" data-filter="BEAR">空頭下威廉</button>
        </div>
        <div class="search-row">
          <input type="text" id="search-input" class="search-box" placeholder="搜尋代號、名稱或族群..." />
          <select id="mobile-sort" class="sort-select" aria-label="排序方式">
            <option value="改版分數">排序：改版評分</option>
            <option value="距防守價%">排序：貼近防守價(乖離%)</option>
            <option value="DNA分數">排序：原版DNA</option>
            <option value="日漲跌%">排序：日漲跌%</option>
            <option value="卦三_月RSI">排序：卦三 月RSI</option>
            <option value="卦四_月W%R">排序：卦四 月W%R</option>
          </select>
          <button class="filter-btn" id="export-csv-btn">匯出 CSV</button>
        </div>
      </div>

      <!-- Desktop Table -->
      <div class="table-wrap">
        <table id="screener-table">
          <thead>
            <tr>
              <th data-key="代號">代號</th>
              <th data-key="名稱">名稱</th>
              <th data-key="族群">族群</th>
              <th data-key="收盤價">收盤價</th>
              <th data-key="日漲跌%">日漲跌%</th>
              <th data-key="DNA分數">DNA分數</th>
              <th data-key="訊號分類">原版訊號</th>
              <th data-key="改版分數">改版訊號</th>
              <th data-key="距防守價%">卦4防守價(乖離)</th>
              <th data-key="日RSI60">日/60分 RSI60</th>
              <th data-key="卦四_月W%R">月W%R</th>
              <th data-key="卦三_月RSI">月RSI(4/6)</th>
              <th data-key="週VR(量能)">週VR</th>
            </tr>
          </thead>
          <tbody id="table-body"></tbody>
        </table>
      </div>

      <!-- iPhone Card List -->
      <div class="stock-cards" id="stock-cards"></div>
      <div id="load-more-wrap" style="text-align:center; margin-top:12px; display:none;">
        <button class="filter-btn" id="load-more-btn">載入更多標的</button>
      </div>
    </section>
  </main>

  <nav class="bottom-nav" aria-label="快速切換">
    <a href="#sec-market" class="active"><span class="ico">📊</span><span>大盤總覽</span></a>
    <a href="#sec-charts"><span class="ico">📈</span><span>技術圖表</span></a>
    <a href="#sec-stocks"><span class="ico">🔥</span><span>強勢股</span></a>
  </nav>

  <div class="modal-backdrop" id="token-modal">
    <div class="modal-box">
      <h3 class="modal-title">設定本機 GitHub 更新金鑰</h3>
      <p class="modal-desc">
        為了防止訪客亂按消耗額度，一鍵更新金鑰只會儲存在<strong>你目前這台手機／電腦的瀏覽器本機</strong>，不會寫入公開網頁。<br>
        請到 GitHub 建立 Fine-grained Token，只勾選 <code>stock-commander-dashboard</code> 的 <strong>Actions: Read and write</strong> 權限後貼上：
      </p>
      <input type="password" id="gh-token-input" class="modal-input" placeholder="貼上 github_pat_... 或 ghp_..." autocomplete="off" />
      <div class="modal-actions">
        <button class="filter-btn" id="token-clear-btn">清除金鑰</button>
        <button class="filter-btn" id="token-cancel-btn">取消</button>
        <button class="filter-btn active" id="token-save-btn">儲存並立即更新</button>
      </div>
    </div>
  </div>
  <div class="toast-bar" id="toast-bar"></div>

  <script>
    const MARKET = {json.dumps(market, ensure_ascii=False)};
    const STOCKS = {json.dumps(stocks_records, ensure_ascii=False)};
    const IS_MOBILE = window.innerWidth <= 768;
    const PLOT_CFG = {{ responsive: true, displayModeBar: !IS_MOBILE, scrollZoom: false }};

    const wk = MARKET.weekly_chart;
    Plotly.newPlot("chart-market", [
      {{
        type: "candlestick",
        x: wk.dates, open: wk.open, high: wk.high, low: wk.low, close: wk.close,
        name: "大盤週K",
        increasing: {{ line: {{ color: "#ef4444" }}, fillcolor: "#ef4444" }},
        decreasing: {{ line: {{ color: "#22c55e" }}, fillcolor: "#22c55e" }}
      }},
      {{
        type: "scatter", mode: "lines", x: wk.dates, y: wk.pivot,
        name: "轉折線 N",
        line: {{ color: "#c084fc", width: 2.5, shape: "hv" }}
      }}
    ], {{
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(11,17,32,0.55)",
      font: {{ color: "#cbd5e1", size: IS_MOBILE ? 10.5 : 11.5 }},
      margin: IS_MOBILE ? {{ l: 44, r: 8, t: 8, b: 28 }} : {{ l: 55, r: 16, t: 10, b: 34 }},
      hovermode: "x unified",
      dragmode: IS_MOBILE ? false : "zoom",
      xaxis: {{ rangeslider: {{ visible: false }}, gridcolor: "#2c3b55", nticks: IS_MOBILE ? 5 : 8 }},
      yaxis: {{ gridcolor: "#2c3b55", tickformat: ",.0f" }},
      legend: {{ orientation: "h", y: 1.09, x: 0 }},
      annotations: [{{
        xref: "paper", x: 1, y: MARKET.curr_pivot,
        xanchor: "right", yanchor: "bottom",
        text: `轉折 ${{MARKET.curr_pivot.toLocaleString()}}`,
        showarrow: false,
        font: {{ color: "#f3e8ff", size: 11 }},
        bgcolor: "rgba(147,51,234,0.88)",
        borderpad: 4
      }}]
    }}, PLOT_CFG);

    const mc = MARKET.macd_chart;
    Plotly.newPlot("chart-macd", [
      {{ type: "scatter", mode: "lines", x: mc.dates, y: mc.dif, name: "DIF (201/202)", line: {{ color: "#fbbf24", width: 2.2 }} }},
      {{ type: "scatter", mode: "lines", x: mc.dates, y: mc.sig, name: "平滑線 (200)", line: {{ color: "#94a3b8", width: 1.4, dash: "dot" }} }}
    ], {{
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(11,17,32,0.55)",
      font: {{ color: "#cbd5e1", size: 10.5 }},
      margin: {{ l: 42, r: 10, t: 8, b: 26 }},
      hovermode: "x unified",
      dragmode: IS_MOBILE ? false : "zoom",
      xaxis: {{ gridcolor: "#2c3b55", nticks: IS_MOBILE ? 5 : 7 }},
      yaxis: {{ gridcolor: "#2c3b55", zerolinecolor: "#64748b" }},
      legend: {{ orientation: "h", y: 1.15, x: 0 }}
    }}, PLOT_CFG);

    const r60 = MARKET.rsi60_chart;
    Plotly.newPlot("chart-rsi60", [
      {{ type: "scatter", mode: "lines", x: r60.dates, y: r60.rsi60, name: "60分K RSI(60)", line: {{ color: "#38bdf8", width: 2.2 }} }},
      {{
        type: "scatter", mode: "lines",
        x: [r60.dates[0], r60.dates[r60.dates.length - 1]],
        y: [{CONFIG['RSI_60M_OVERSOLD']}, {CONFIG['RSI_60M_OVERSOLD']}],
        name: "破底翻 34",
        line: {{ color: "#ef4444", width: 1.8, dash: "dash" }}
      }}
    ], {{
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(11,17,32,0.55)",
      font: {{ color: "#cbd5e1", size: 10.5 }},
      margin: {{ l: 38, r: 10, t: 8, b: 26 }},
      hovermode: "x unified",
      dragmode: IS_MOBILE ? false : "zoom",
      xaxis: {{ gridcolor: "#2c3b55", nticks: 5 }},
      yaxis: {{ gridcolor: "#2c3b55", range: [15, 80] }},
      legend: {{ orientation: "h", y: 1.15, x: 0 }}
    }}, PLOT_CFG);

    // Mobile chart tab switcher
    document.querySelectorAll("#chart-tabs .seg-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll("#chart-tabs .seg-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        const target = btn.dataset.target;
        document.querySelectorAll(".chart-slot").forEach(el => {{
          el.classList.toggle("active", el.id === target);
        }});
        const chartId = target.replace("slot-", "chart-");
        setTimeout(() => Plotly.Plots.resize(document.getElementById(chartId)), 30);
      }});
    }});

    // Bottom nav active highlight
    document.querySelectorAll(".bottom-nav a").forEach(a => {{
      a.addEventListener("click", () => {{
        document.querySelectorAll(".bottom-nav a").forEach(x => x.classList.remove("active"));
        a.classList.add("active");
      }});
    }});

    let currentFilter = "MOD_POOL";
    let currentSortKey = "改版分數";
    let sortAsc = false;
    let searchQuery = "";
    let renderLimit = 60;

    function getFilteredData() {{
      return STOCKS.filter(row => {{
        if (currentFilter === "MOD_POOL" && !row.in_mod_pool) return false;
        if (currentFilter === "MOD_SWEET" && row.mod_code !== "MOD_SWEET") return false;
        if (currentFilter === "STRONG" && row["DNA分數"] < 4) return false;
        if (["SUPER", "BUY1", "ATTACK", "BEAR"].includes(currentFilter) && row.sig_code !== currentFilter) return false;
        if (searchQuery) {{
          const hay = (row["代號"] + row["名稱"] + row["族群"] + row["訊號分類"]).toLowerCase();
          if (!hay.includes(searchQuery.toLowerCase())) return false;
        }}
        return true;
      }}).sort((a, b) => {{
        const va = a[currentSortKey], vb = b[currentSortKey];
        if (typeof va === "number" && typeof vb === "number") return sortAsc ? va - vb : vb - va;
        return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
      }});
    }}

    function renderStocks() {{
      const fullData = getFilteredData();
      const data = fullData.slice(0, renderLimit);
      const tbody = document.getElementById("table-body");
      const cards = document.getElementById("stock-cards");
      const lmWrap = document.getElementById("load-more-wrap");
      const lmBtn = document.getElementById("load-more-btn");
      if (fullData.length > renderLimit) {{
        lmWrap.style.display = "block";
        lmBtn.textContent = `載入更多（已顯示 ${{data.length}} / ${{fullData.length}} 檔）`;
      }} else {{
        lmWrap.style.display = "none";
      }}

      if (!data.length) {{
        tbody.innerHTML = '<tr><td colspan="13" style="text-align:center;color:#94a3b8;padding:24px;">目前條件無符合標的</td></tr>';
        cards.innerHTML = '<div style="text-align:center;color:#94a3b8;padding:24px;">目前條件無符合標的</div>';
        return;
      }}

      tbody.innerHTML = data.map(r => {{
        const chgCls = r["日漲跌%"] >= 0 ? "up" : "down";
        const chgTxt = (r["日漲跌%"] >= 0 ? "+" : "") + r["日漲跌%"].toFixed(2) + "%";
        const wrCls = r["卦四_月W%R"] < 50 ? "up" : "down";
        const distSign = r["距防守價%"] >= 0 ? "+" : "";
        const distCls = r["距防守價%"] >= 0 ? "up" : "down";
        const m60Txt = r["分60_RSI60"] === null ? "--" : r["分60_RSI60"].toFixed(1);
        const sweetCls = r.mod_code === "MOD_SWEET" ? "up" : "";
        return `<tr>
          <td><strong>${{r["代號"]}}</strong></td>
          <td>${{r["名稱"]}}</td>
          <td style="color:#94a3b8;">${{r["族群"]}}</td>
          <td>${{r["收盤價"].toFixed(2)}}</td>
          <td class="${{chgCls}}">${{chgTxt}}</td>
          <td><span class="score-pill">${{r["DNA分數"]}}/6</span></td>
          <td><span class="badge badge-${{r.sig_code}}">${{r["訊號分類"]}}</span></td>
          <td><span class="badge badge-${{r.mod_code}}">${{r["改版訊號"]}}</span></td>
          <td>${{r["卦四_階梯防守價"].toFixed(1)}} <span class="${{distCls}}">(${{distSign}}${{r["距防守價%"].toFixed(1)}}%)</span></td>
          <td class="${{sweetCls}}">${{r["日RSI60"].toFixed(1)}} / ${{m60Txt}}</td>
          <td class="${{wrCls}}">${{r["卦四_月W%R"].toFixed(1)}}</td>
          <td>${{r["月RSI4"].toFixed(0)}} / ${{r["卦三_月RSI"].toFixed(0)}}</td>
          <td>${{Math.round(r["週VR(量能)"])}}</td>
        </tr>`;
      }}).join("");

      cards.innerHTML = data.map(r => {{
        const chgCls = r["日漲跌%"] >= 0 ? "up" : "down";
        const chgTxt = (r["日漲跌%"] >= 0 ? "+" : "") + r["日漲跌%"].toFixed(2) + "%";
        const wrCls = r["卦四_月W%R"] < 50 ? "up" : "down";
        const distSign = r["距防守價%"] >= 0 ? "+" : "";
        const distCls = r["距防守價%"] >= 0 ? "up" : "down";
        const m60Txt = r["分60_RSI60"] === null ? "--" : r["分60_RSI60"].toFixed(1);
        const sweetCls = r.mod_code === "MOD_SWEET" ? "up" : "";
        const g1Txt = r["卦一_陽"] ? "陽" : "陰";
        const g1Cls = r["卦一_陽"] ? "up" : "down";
        return `<div class="s-card">
          <div class="s-top">
            <div>
              <div class="s-name-line">
                <span class="s-code">${{r["代號"]}}</span>
                <span class="s-name">${{r["名稱"]}}</span>
                <span class="s-sector">${{r["族群"]}} · ${{r["市值(億)"] ? Math.round(r["市值(億)"]) + "億" : ""}}</span>
              </div>
            </div>
            <div class="s-price-box">
              <div class="s-price">${{r["收盤價"].toFixed(2)}}</div>
              <div class="s-chg ${{chgCls}}">${{chgTxt}}</div>
            </div>
          </div>
          <div class="s-mid" style="flex-wrap:wrap;gap:6px;">
            <span class="badge badge-${{r.mod_code}}">${{r["改版訊號"]}}</span>
            <span class="badge badge-${{r.sig_code}}">${{r["訊號分類"]}}</span>
          </div>
          <div class="s-metrics">
            <div><div class="s-m-lbl">卦4防守價</div><div class="s-m-val ${{distCls}}">${{r["卦四_階梯防守價"].toFixed(1)}}<br><span style="font-size:10px;">(${{distSign}}${{r["距防守價%"].toFixed(1)}}%)</span></div></div>
            <div><div class="s-m-lbl">日/60分RSI60</div><div class="s-m-val ${{sweetCls}}">${{r["日RSI60"].toFixed(1)}}<br><span style="font-size:10px;">60分 ${{m60Txt}}</span></div></div>
            <div><div class="s-m-lbl">卦1 / W%R</div><div class="s-m-val"><span class="${{g1Cls}}">${{g1Txt}}</span> / <span class="${{wrCls}}">${{r["卦四_月W%R"].toFixed(0)}}</span></div></div>
            <div><div class="s-m-lbl">改版/DNA</div><div class="s-m-val">${{r["改版分數"]}}/5<br><span style="font-size:10px;color:#94a3b8;">DNA ${{r["DNA分數"]}}/6</span></div></div>
          </div>
        </div>`;
      }}).join("");
    }}

    document.querySelectorAll(".filter-btn[data-filter]").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".filter-btn[data-filter]").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        currentFilter = btn.dataset.filter;
        renderLimit = 60;
        renderStocks();
      }});
    }});

    document.getElementById("search-input").addEventListener("input", e => {{
      searchQuery = e.target.value.trim();
      renderStocks();
    }});

    document.getElementById("mobile-sort").addEventListener("change", e => {{
      currentSortKey = e.target.value;
      sortAsc = (currentSortKey === "卦四_月W%R" || currentSortKey === "距防守價%");
      renderStocks();
    }});

    document.querySelectorAll("#screener-table th").forEach(th => {{
      th.addEventListener("click", () => {{
        const key = th.dataset.key;
        if (currentSortKey === key) sortAsc = !sortAsc;
        else {{ currentSortKey = key; sortAsc = false; }}
        renderStocks();
      }});
    }});

    document.getElementById("export-csv-btn").addEventListener("click", () => {{
      const data = getFilteredData();
      const cols = ["代號","名稱","族群","收盤價","日漲跌%","DNA分數","訊號分類","改版分數","改版訊號","卦四_階梯防守價","距防守價%","日RSI60","分60_RSI60","卦四_月W%R","月RSI4","卦三_月RSI","週VR(量能)"];
      const csv = String.fromCharCode(0xFEFF) + [cols.join(",")].concat(data.map(r => cols.map(c => `"${{r[c]}}"`).join(","))).join(String.fromCharCode(10));
      const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `股市司令強勢股_${{MARKET.last_date}}.csv`;
      a.click();
    }});

    document.getElementById("load-more-btn").addEventListener("click", () => {{
      renderLimit += 80;
      renderStocks();
    }});

    // =========================================================================
    // 網頁一鍵觸發 GitHub Actions 抓取最新台股數據並自動重整
    // =========================================================================
    const GH_OWNER = "YCC0115";
    const GH_REPO = "stock-commander-dashboard";
    const GH_WORKFLOW = "update_dashboard.yml";
    const GH_BRANCH = "main";
    const TOKEN_KEY = "commander_gh_token";

    const refreshBtn = document.getElementById("refresh-now-btn");
    const tokenCfgBtn = document.getElementById("token-cfg-btn");
    const tokenModal = document.getElementById("token-modal");
    const tokenInput = document.getElementById("gh-token-input");
    const toastBar = document.getElementById("toast-bar");

    function showToast(msg, autoHideMs = 4500) {{
      toastBar.textContent = msg;
      toastBar.style.display = "block";
      if (autoHideMs > 0) {{
        clearTimeout(window.__toastTimer);
        window.__toastTimer = setTimeout(() => {{ toastBar.style.display = "none"; }}, autoHideMs);
      }}
    }}

    function openTokenModal() {{
      tokenInput.value = localStorage.getItem(TOKEN_KEY) || "";
      tokenModal.classList.add("open");
      setTimeout(() => tokenInput.focus(), 50);
    }}

    function closeTokenModal() {{
      tokenModal.classList.remove("open");
    }}

    async function triggerLiveUpdate(token) {{
      const startTs = Date.now();
      refreshBtn.disabled = true;
      refreshBtn.textContent = "⏳ 觸發中...";
      showToast("正在送出更新指令至 GitHub Actions...", 0);

      try {{
        const dispatchUrl = `https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/actions/workflows/${{GH_WORKFLOW}}/dispatches`;
        const resp = await fetch(dispatchUrl, {{
          method: "POST",
          headers: {{
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + token,
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json"
          }},
          body: JSON.stringify({{ ref: GH_BRANCH }})
        }});

        if (resp.status === 401 || resp.status === 403) {{
          refreshBtn.disabled = false;
          refreshBtn.textContent = "🔄 更新";
          showToast("金鑰無效或缺少 Actions: Read and write 權限，請重新設定", 5000);
          openTokenModal();
          return;
        }}
        if (!resp.ok) {{
          throw new Error("HTTP " + resp.status);
        }}

        showToast("已開始抓取全市場 650+ 檔最新行情，約需 1 分鐘...", 0);
        const runsUrl = `https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/actions/workflows/${{GH_WORKFLOW}}/runs?per_page=3`;
        let timerId = setInterval(() => {{
          const sec = Math.floor((Date.now() - startTs) / 1000);
          const mm = String(Math.floor(sec / 60)).padStart(2, "0");
          const ss = String(sec % 60).padStart(2, "0");
          refreshBtn.textContent = `⏳ ${{mm}}:${{ss}}`;
        }}, 1000);

        let completed = false;
        for (let i = 0; i < 42; i++) {{
          await new Promise(r => setTimeout(r, 5000));
          const r2 = await fetch(runsUrl + "&_=" + Date.now(), {{
            headers: {{ "Accept": "application/vnd.github+json", "Authorization": "Bearer " + token }}
          }});
          if (!r2.ok) continue;
          const j = await r2.json();
          const runs = j.workflow_runs || [];
          const hit = runs.find(x => new Date(x.created_at).getTime() >= startTs - 15000);
          if (hit) {{
            if (hit.status === "completed") {{
              clearInterval(timerId);
              if (hit.conclusion === "success") {{
                refreshBtn.textContent = "🚀 部署中...";
                showToast("資料抓取完成！等待 GitHub Pages 發布（約 20 秒後自動重整）...", 0);
                await new Promise(r => setTimeout(r, 20000));
                window.location.href = window.location.pathname + "?t=" + Date.now();
                return;
              }} else {{
                throw new Error("執行結果：" + hit.conclusion);
              }}
            }} else {{
              showToast(`GitHub 正在抓取最新行情（狀態：${{hit.status}}）...`, 0);
            }}
          }}
        }}
        clearInterval(timerId);
        if (!completed) {{
          refreshBtn.disabled = false;
          refreshBtn.textContent = "🔄 更新";
          showToast("背景仍在執行中，請稍候 30 秒後手動重新整理頁面", 6000);
        }}
      }} catch (err) {{
        refreshBtn.disabled = false;
        refreshBtn.textContent = "🔄 更新";
        showToast("觸發失敗：" + err.message, 6000);
      }}
    }}

    refreshBtn.addEventListener("click", () => {{
      const token = (localStorage.getItem(TOKEN_KEY) || "").trim();
      if (!token) {{
        openTokenModal();
      }} else {{
        triggerLiveUpdate(token);
      }}
    }});

    tokenCfgBtn.addEventListener("click", openTokenModal);
    document.getElementById("token-cancel-btn").addEventListener("click", closeTokenModal);
    document.getElementById("token-clear-btn").addEventListener("click", () => {{
      localStorage.removeItem(TOKEN_KEY);
      tokenInput.value = "";
      closeTokenModal();
      showToast("已清除本機金鑰");
    }});
    document.getElementById("token-save-btn").addEventListener("click", () => {{
      const val = tokenInput.value.trim();
      if (!val) {{
        showToast("請先貼上 GitHub Token");
        return;
      }}
      localStorage.setItem(TOKEN_KEY, val);
      closeTokenModal();
      triggerLiveUpdate(val);
    }});

    renderStocks();
  </script>
</body>
</html>
"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[{dt.datetime.now():%H:%M:%S}] 已產出 iPhone 響應式儀表板：{os.path.abspath(out_html)}")


def run_once(out_html: str, out_csv_dir: str, watchlist_path: str, demo: bool = False):
    watchlist = load_watchlist(watchlist_path, demo=demo)
    mkt_daily, mkt_60m, stock_data = fetch_market_and_stocks(watchlist, demo=demo)
    mis_quotes = {}
    if not demo:
        print(f"[{dt.datetime.now():%H:%M:%S}] 正在疊加證交所 MIS 真即時報價（大盤＋00981A＋正二＋全市場個股）...")
        mis_targets = ["t00", "00981A", "00631L"] + list(stock_data.keys())
        mis_quotes = fetch_twse_mis_quotes(mis_targets)
        if "t00" in mis_quotes:
            mkt_daily = overlay_mis_on_daily(mkt_daily, mis_quotes["t00"])
            mkt_60m = overlay_mis_on_60m(mkt_60m, mis_quotes["t00"])
        for tkr, ddict in stock_data.items():
            code = tkr.split(".")[0]
            if code in mis_quotes:
                ddict["daily"] = overlay_mis_on_daily(ddict["daily"], mis_quotes[code])
                if ddict.get("m60") is not None and not ddict["m60"].empty:
                    ddict["m60"] = overlay_mis_on_60m(ddict["m60"], mis_quotes[code])
        print(f"[{dt.datetime.now():%H:%M:%S}] 已完成證交所 MIS 真即時覆蓋：{len(mis_quotes)} 檔。")
    market_info = analyze_market(mkt_daily, mkt_60m)
    market_info['etf_00981a'] = analyze_00981a(demo=demo, mkt_above_pivot=(market_info['last_close'] >= market_info['curr_pivot']), mis_quotes=mis_quotes)
    stocks_df = screen_stocks(watchlist, stock_data)

    build_html_dashboard(market_info, stocks_df, out_html=out_html, demo=demo)

    if out_csv_dir and not stocks_df.empty:
        os.makedirs(out_csv_dir, exist_ok=True)
        csv_file = os.path.join(out_csv_dir, f"daily_strong_stocks_{market_info['last_date']}.csv")
        stocks_df.drop(columns=["sig_code", "mod_code", "in_mod_pool"], errors="ignore").to_csv(csv_file, index=False, encoding="utf-8-sig")
        print(f"[{dt.datetime.now():%H:%M:%S}] 已產出強勢股清單：{os.path.abspath(csv_file)}")

    strong_cnt = int((stocks_df["DNA分數"] >= 4).sum()) if not stocks_df.empty else 0
    mod_pool_cnt = int(stocks_df["in_mod_pool"].sum()) if not stocks_df.empty else 0
    mod_sweet_cnt = int((stocks_df["mod_code"] == "MOD_SWEET").sum()) if not stocks_df.empty else 0
    print(f"--- 摘要：大盤 {market_info['last_close']} ｜ 本月轉折(近3月) {market_info['curr_pivot']} ｜ 下月基準 {market_info['est_next_pivot']} ｜ 鐵的分數 {market_info['iron_score']:+d} ｜ 強勢股(DNA≧4)：{strong_cnt} 檔 ---")


def main():
    parser = argparse.ArgumentParser(description="股市司令自動更新儀表板 & 每日強勢股掃描器")
    parser.add_argument("--out", default="commander_dashboard.html", help="輸出 HTML 路徑")
    parser.add_argument("--csv-dir", default=".", help="每日強勢股 CSV 輸出目錄")
    parser.add_argument("--watchlist", default="watchlist.csv", help="自訂股池 CSV 路徑")
    parser.add_argument("--watch", action="store_true", help="常駐自動更新模式（每日盤後 14:05 自動執行）")
    parser.add_argument("--interval", type=int, default=0, help="若 >0，每 N 分鐘自動更新一次（適合盤中監控 60分K 破底翻）")
    parser.add_argument("--demo", action="store_true", help="離線模擬預覽模式（不連網）")
    args = parser.parse_args()

    run_once(args.out, args.csv_dir, args.watchlist, demo=args.demo)

    if args.interval > 0:
        print(f"啟動定時更新模式：每 {args.interval} 分鐘更新一次（Ctrl+C 停止）...")
        while True:
            time.sleep(args.interval * 60)
            try:
                run_once(args.out, args.csv_dir, args.watchlist, demo=args.demo)
            except Exception as e:
                print(f"[警告] 更新失敗：{e}")
    elif args.watch:
        target = CONFIG["DAILY_RUN_HHMM"]
        print(f"啟動每日盤後自動更新模式：每天 {target} 自動抓取（Ctrl+C 停止）...")
        last_run_day = dt.date.today()
        while True:
            now = dt.datetime.now()
            if now.strftime("%H:%M") >= target and now.date() > last_run_day and now.weekday() < 5:
                try:
                    run_once(args.out, args.csv_dir, args.watchlist, demo=args.demo)
                    last_run_day = now.date()
                except Exception as e:
                    print(f"[警告] 更新失敗：{e}")
            time.sleep(30)


if __name__ == "__main__":
    main()
