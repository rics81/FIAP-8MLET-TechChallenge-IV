import logging
from scrap_tickers import scrape_all_pages
from data_pipeline.supabase_client import get_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

INVESTIDOR10_URL = "https://investidor10.com.br/acoes/"


def sync_companies(base_url: str = INVESTIDOR10_URL):
    client = get_client()

    scraped = scrape_all_pages(base_url)
    if not scraped:
        logging.error("No tickers scraped. Aborting sync to avoid deactivating everything.")
        return

    # keep raw B3 tickers as-is — no .SA suffix stored
    scraped_by_ticker = {
        item["ticker"].strip().upper(): item["name"]
        for item in scraped
    }
    scraped_tickers = set(scraped_by_ticker.keys())
    logging.info(f"Scraped {len(scraped_tickers)} unique tickers from investidor10.")

    existing = client.table("companies").select("id, ticker, name, active").execute().data
    existing_by_ticker = {row["ticker"]: row for row in existing}
    existing_tickers = set(existing_by_ticker.keys())

    to_insert = scraped_tickers - existing_tickers
    if to_insert:
        new_rows = [
            {"ticker": t, "name": scraped_by_ticker[t], "active": True}
            for t in to_insert
        ]
        client.table("companies").insert(new_rows).execute()
        logging.info(f"Inserted {len(to_insert)} new companies.")

    for t in scraped_tickers & existing_tickers:
        row = existing_by_ticker[t]
        updates = {}
        if not row["active"]:
            updates["active"] = True
        if row.get("name") != scraped_by_ticker[t]:
            updates["name"] = scraped_by_ticker[t]
        if updates:
            client.table("companies").update(updates).eq("id", row["id"]).execute()

    to_deactivate = [
        existing_by_ticker[t]["id"]
        for t in existing_tickers - scraped_tickers
        if existing_by_ticker[t]["active"]
    ]
    for company_id in to_deactivate:
        client.table("companies").update({"active": False}).eq("id", company_id).execute()
    if to_deactivate:
        logging.info(f"Deactivated {len(to_deactivate)} companies.")

    logging.info("Company sync complete.")


if __name__ == "__main__":
    sync_companies()