import requests
from bs4 import BeautifulSoup

def scrape_page(url):
    """Scrape tickers and company names from a single page."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    response = requests.get(url, headers=headers)
    if response.status_code != 200:
        print(f"Failed to retrieve {url}: {response.status_code}")
        return []

    soup = BeautifulSoup(response.text, 'html.parser')
    table = soup.find('table', id='rankigns')
    if not table:
        print("Table not found.")
        return []

    companies = []
    rows = table.tbody.find_all('tr') if table.tbody else []
    for row in rows:
        ticker_span = row.find('span', class_='font-semibold')
        if not ticker_span:
            continue
        ticker = ticker_span.get_text(strip=True)

        link = ticker_span.find_parent('a')
        name = link.get('title', '').strip() if link else None

        companies.append({"ticker": ticker, "name": name})
    return companies


def scrape_all_pages(base_url):
    """Iterate through all pages and collect ticker/name pairs."""
    all_companies = []
    page = 1
    while True:
        url = f"{base_url}?page={page}"
        print(f"Scraping page {page}...")
        page_companies = scrape_page(url)
        if not page_companies:
            break
        all_companies.extend(page_companies)
        page += 1
    return all_companies

if __name__ == "__main__":
    base_url = "https://investidor10.com.br/acoes/"
    tickers = scrape_all_pages(base_url)
    print(f"Total tickers found: {len(tickers)}")
    # For testing, print first 10
    for t in tickers[:10]:
        print(t)