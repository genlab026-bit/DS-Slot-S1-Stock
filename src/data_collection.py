"""Download and validate daily Yahoo Finance data (manuscript Section 3.1).

* auto_adjust=False is passed explicitly and the 'Adj Close' column is used.
* yfinance's `end` is exclusive, so END_DATE_EXCLUSIVE = 2026-01-01 includes
  the trading day 2025-12-31.
* Raw downloads are saved untouched (data/raw); cleaned series are saved
  separately (data/processed). No price is interpolated or invented.
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd

from . import config as C


def _flatten(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        lv = [i for i in range(df.columns.nlevels) if ticker in df.columns.get_level_values(i)]
        df = df.xs(ticker, axis=1, level=lv[0]) if lv else df.droplevel(-1, axis=1)
    return df


def download_one(ticker: str, retries: int = 4) -> pd.DataFrame:
    import yfinance as yf
    err = None
    for a in range(retries):
        try:
            df = yf.download(ticker, start=C.START_DATE, end=C.END_DATE_EXCLUSIVE,
                             interval="1d", auto_adjust=False, actions=False,
                             progress=False, threads=False)
            if df is not None and len(df):
                df = _flatten(df, ticker)
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df.index.name = "Date"
                return df
        except Exception as e:  # network hiccups
            err = e
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"download failed for {ticker}: {err}")


def clean(df: pd.DataFrame, price_col: str = "Adj Close") -> tuple[pd.DataFrame, dict]:
    info = {"rows_raw": int(len(df)), "was_sorted": bool(df.index.is_monotonic_increasing)}
    out = df.sort_index()
    dup = out.index.duplicated(keep="last")
    info["duplicates_removed"] = int(dup.sum())
    out = out[~dup]
    px = pd.to_numeric(out[price_col], errors="coerce")
    bad = px.isna() | ~np.isfinite(px) | (px <= 0)
    info["invalid_prices_removed"] = int(bad.sum())
    keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in out.columns]
    out = out.loc[~bad, keep].copy()
    out.columns = [c.lower().replace(" ", "_") for c in out.columns]
    gaps = out.index.to_series().diff().dt.days
    info["max_calendar_gap_days"] = int(gaps.max()) if len(out) > 1 else 0
    info["rows_clean"] = int(len(out))
    if "volume" in out:
        info["zero_volume_days"] = int((out["volume"] <= 0).sum())
    return out, info


def validate(df: pd.DataFrame) -> tuple[bool, str, dict]:
    if df.empty:
        return False, "no data", {}
    span = (df.index[-1] - df.index[0]).days / 365.25
    gap = int(df.index.to_series().diff().dt.days.max())
    chk = {"span_years": round(span, 3), "n_obs": int(len(df)), "max_gap_days": gap,
           "pass_span": span >= C.MIN_YEARS, "pass_obs": len(df) >= C.MIN_OBS,
           "pass_gap": gap <= C.MAX_GAP_CALENDAR_DAYS}
    reasons = []
    if not chk["pass_span"]:
        reasons.append(f"span {span:.2f}y < {C.MIN_YEARS}y")
    if not chk["pass_obs"]:
        reasons.append(f"{len(df)} obs < {C.MIN_OBS}")
    if not chk["pass_gap"]:
        reasons.append(f"calendar gap {gap}d > {C.MAX_GAP_CALENDAR_DAYS}d")
    return not reasons, "ok" if not reasons else "; ".join(reasons), chk


def collect(P, tickers=None, force=False) -> pd.DataFrame:
    import yfinance as yf
    tickers = tickers or C.TICKERS
    meta = {"retrieved_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
            "yfinance_version": getattr(yf, "__version__", "unknown"),
            "request": {"start": C.START_DATE, "end_exclusive": C.END_DATE_EXCLUSIVE,
                        "interval": "1d", "auto_adjust": False, "actions": False,
                        "price_column": "Adj Close"},
            "tickers": {}}
    metaf = P["metadata"] / "data_collection_meta.json"
    downloaded = False
    for t in tickers + [C.VIX]:
        name = t.replace("^", "")
        rawf = P["raw"] / f"{name}.csv"
        if rawf.exists() and not force:
            raw = pd.read_csv(rawf, index_col=0, parse_dates=True)
        else:
            raw = download_one(t)
            raw.to_csv(rawf)
            downloaded = True
        cl, info = clean(raw)
        ok, why, chk = validate(cl)
        cl.to_csv(P["processed"] / f"{name}.csv")
        meta["tickers"][t] = {**info, **chk, "eligible": ok, "reason": why,
                              "first_date": str(cl.index[0].date()),
                              "last_date": str(cl.index[-1].date())}
        print(f"[data] {t:6s} {'ELIGIBLE' if ok else 'EXCLUDED'} ({why}) "
              f"{len(cl)} rows {cl.index[0].date()}..{cl.index[-1].date()}", flush=True)
    if not downloaded and metaf.exists():
        # raw files were reused: keep the original retrieval time and yfinance version
        old = json.loads(metaf.read_text())
        meta["retrieved_utc"] = old.get("retrieved_utc", meta["retrieved_utc"])
        meta["yfinance_version"] = old.get("yfinance_version", meta["yfinance_version"])
    metaf.write_text(json.dumps(meta, indent=2, default=str))
    return meta


def load(ticker: str, P) -> pd.DataFrame:
    name = ticker.replace("^", "")
    return pd.read_csv(P["processed"] / f"{name}.csv", index_col=0, parse_dates=True)


def eligible_tickers(P) -> list:
    m = json.loads((P["metadata"] / "data_collection_meta.json").read_text())
    return [t for t in C.TICKERS if m["tickers"].get(t, {}).get("eligible")]
