import logging
import datetime

import pandas as pd
import yfinance as yf
from dateutil.relativedelta import relativedelta

from data_pipeline.config import RETENTION_YEARS
from data_pipeline.indicators import add_indicators
from data_pipeline.supabase_client import get_client, get_company_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Trading days of stored history pulled from Supabase (not yfinance) to warm up
# rolling indicators (ema_200 needs ~200) before computing indicators for new rows.
INDICATOR_LOOKBACK_ROWS = 250

_SUPABASE_TO_YF_COLUMNS = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "adj_close": "Adj Close",
    "volume": "Volume",
}

def to_yfinance_symbol(raw_ticker: str) -> str:
    """Converts a raw B3 code (e.g. 'ITSA4') into the yfinance symbol ('ITSA4.SA')."""
    raw_ticker = raw_ticker.strip().upper()
    if raw_ticker.endswith(".SA"):
        return raw_ticker
    return f"{raw_ticker}.SA"

def get_latest_market_date(ticker: str) -> datetime.date | None:
    """Fetch the most recent stock_prices row for a given ticker."""
    client = get_client()

    company = client.table("companies").select("id").eq("ticker", ticker).execute().data
    if not company:
        logging.warning(f"No company found for ticker {ticker}.")
        return None

    result = (
        client.table("stock_prices")
        .select("date")
        .eq("company_id", company[0]["id"])
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    return datetime.date.fromisoformat(result.data[0]["date"]) if result.data else None


def _load_history_from_supabase(client, company_id: int) -> pd.DataFrame:
    """Pull recent stored OHLCV rows to warm up rolling indicators for the new rows."""
    rows = (
        client.table("stock_prices")
        .select("date, open, high, low, close, adj_close, volume")
        .eq("company_id", company_id)
        .order("date", desc=True)
        .limit(INDICATOR_LOOKBACK_ROWS)
        .execute()
    ).data
    df = pd.DataFrame(rows).rename(columns=_SUPABASE_TO_YF_COLUMNS)
    df["Date"] = pd.to_datetime(df.pop("date"))
    return df.sort_values("Date")


def load_ticker_data(ticker: str) -> None:
    """Fetch new stock_prices for a ticker from yfinance and upsert them into Supabase.

    If we already have data for the ticker, only the delta since the latest stored
    date is pulled from yfinance; rolling indicator windows are warmed up using
    history already stored in Supabase instead of re-fetching it from yfinance.
    If we have none, backfills RETENTION_YEARS from yfinance.
    """
    today = datetime.date.today()
    symbol = to_yfinance_symbol(ticker)

    client = get_client()
    company_id = get_company_id(client, symbol)
    if company_id is None:
        logging.warning(f"{symbol} is not a tracked company; run sync_companies first. Skipping.")
        return

    since = get_latest_market_date(symbol)

    if since is not None and since >= today:
        logging.info(f"{symbol} is already up to date (latest: {since}).")
        return

    if since is not None:
        fetch_start = since + datetime.timedelta(days=1)
    else:
        fetch_start = today - relativedelta(years=RETENTION_YEARS)
        logging.info(f"No existing data for {symbol}; backfilling {RETENTION_YEARS} years.")

    new_df = yf.download(symbol, start=fetch_start, end=today + datetime.timedelta(days=1), auto_adjust=False, progress=False)
    if new_df.empty:
        logging.info(f"No new data for {symbol} from {fetch_start} to {today}.")
        return

    new_df.columns = new_df.columns.droplevel(1)  # yf.download returns MultiIndex columns even for a single ticker
    new_df = new_df.reset_index()

    if since is not None:
        history_df = _load_history_from_supabase(client, company_id)
        combined = pd.concat([history_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = add_indicators(combined.set_index("Date")).reset_index()

    if since is not None:
        combined = combined[combined["Date"].dt.date > since]
    if combined.empty:
        logging.info(f"No new rows for {symbol} since {since}.")
        return

    rows = [
        {
            "company_id": company_id,
            "date": row["Date"].strftime("%Y-%m-%d"),
            "open": row["Open"],
            "high": row["High"],
            "low": row["Low"],
            "close": row["Close"],
            "adj_close": row["Adj Close"],
            "volume": int(row["Volume"]),
            "rsi_14": row["rsi_14"],
            "mfi_14": row["mfi_14"],
            "ema_9": row["ema_9"],
            "ema_21": row["ema_21"],
            "ema_200": row["ema_200"],
            "macd_line": row["macd"],
            "macd_signal": row["macd_signal"],
            "macd_hist": row["macd_hist"],
            "bb_upper": row["bb_upper"],
            "bb_middle": row["bb_middle"],
            "bb_lower": row["bb_lower"],
            "atr_14": row["atr_14"],
            "obv": row["obv"],
        }
        for _, row in combined.iterrows()
    ]
    # NaN (e.g. ema_200 before 200 rows of history exist) isn't valid JSON; use None instead.
    rows = [{k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in r.items()} for r in rows]

    client.table("stock_prices").upsert(rows, on_conflict="company_id,date").execute()
    logging.info(f"Upserted {len(rows)} rows for {symbol}.")

    cutoff = today - relativedelta(years=RETENTION_YEARS)
    client.table("stock_prices").delete().eq("company_id", company_id).lt("date", cutoff.strftime("%Y-%m-%d")).execute()
    logging.info(f"Pruned rows older than {cutoff} for {symbol}.")


if __name__ == "__main__":
    load_ticker_data("ITSA4")
