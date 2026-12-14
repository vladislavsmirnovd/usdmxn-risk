"""Download raw data: Banxico SIE (FIX, TIIE), FRED CSVs (VIX, DFF, WTI), yfinance OHLC.

Usage:  python data/download.py [--force]

Raw files are cached in data/raw/ (git-ignored). Each Banxico series id is
checked against the SIE catalogue title before use; the script stops if a
title does not match the expected description.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RAW, load_config, load_env  # noqa: E402

BANXICO_URL = "https://www.banxico.org.mx/SieAPIRest/service/v1/series"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# Words that must appear in the SIE catalogue title of each series.
BANXICO_EXPECTED = {
    "fix": ["pesos por d", "fix"],
    "tiie": ["tiie", "28"],
}


def _get(url: str, headers: dict | None = None, tries: int = 4) -> requests.Response:
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException as e:  # pragma: no cover - network
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} after error: {e}")
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def check_banxico_catalogue(token: str, ids: dict[str, str]) -> None:
    r = _get(f"{BANXICO_URL}/{','.join(ids.values())}", headers={"Bmx-Token": token})
    meta = {s["idSerie"]: s for s in r.json()["bmx"]["series"]}
    for key, sid in ids.items():
        if sid not in meta:
            sys.exit(f"STOP: Banxico series {sid} not found in the SIE catalogue")
        title = " ".join(meta[sid]["titulo"].lower().split())
        missing = [w for w in BANXICO_EXPECTED[key] if w not in title]
        if missing:
            sys.exit(f"STOP: Banxico series {sid} title '{title}' does not match {key} ({missing})")
        print(f"  catalogue OK  {sid}: {title[:90]}  [{meta[sid]['periodicidad']}, "
              f"{meta[sid]['fechaInicio']} - {meta[sid]['fechaFin']}]")


def download_banxico(token: str, sid: str, start: str, end: str) -> pd.DataFrame:
    r = _get(f"{BANXICO_URL}/{sid}/datos/{start}/{end}", headers={"Bmx-Token": token})
    rows = r.json()["bmx"]["series"][0].get("datos", [])
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["fecha"], format="%d/%m/%Y")
    df["value"] = pd.to_numeric(df["dato"].str.replace(",", ""), errors="coerce")  # 'N/E' -> NaN
    return df[["date", "value"]].dropna()


def download_fred(sid: str) -> pd.DataFrame:
    r = _get(FRED_URL.format(sid))
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def download_yf(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    d = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)[["open", "high", "low", "close"]]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d.index.name = "date"
    return d.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()

    cfg = load_config()["data"]
    load_env()
    start, end = cfg["download_start"], date.today().isoformat()

    def cached(name: str) -> bool:
        return (RAW / f"{name}.csv").exists() and not args.force

    token = os.environ.get("BANXICO_TOKEN", "")
    banx = {"fix": cfg["banxico_fix"], "tiie": cfg["banxico_tiie"]}
    if not (cached("banxico_fix") and cached("banxico_tiie")):
        if not token:
            sys.exit("STOP: BANXICO_TOKEN missing. Copy .env.example to .env and add a free SIE token.")
        print("Banxico SIE catalogue check")
        check_banxico_catalogue(token, banx)
        for key, sid in banx.items():
            df = download_banxico(token, sid, start, end)
            df.to_csv(RAW / f"banxico_{key}.csv", index=False)
            print(f"  {sid:<10} {len(df):>5} rows  {df.date.min().date()} -> {df.date.max().date()}")

    for key, sid in cfg["fred"].items():
        if cached(f"fred_{key}"):
            continue
        df = download_fred(sid)
        df = df[df.date >= start]
        df.to_csv(RAW / f"fred_{key}.csv", index=False)
        print(f"  FRED {sid:<11} {len(df):>5} rows  {df.date.min().date()} -> {df.date.max().date()}")

    if not cached("yf_ohlc"):
        df = download_yf(cfg["yf_ticker"], start)
        df.to_csv(RAW / "yf_ohlc.csv", index=False)
        print(f"  yfinance {cfg['yf_ticker']} {len(df):>5} rows  {df.date.min().date()} -> {df.date.max().date()}")
    print("raw data in", RAW)


if __name__ == "__main__":
    main()
