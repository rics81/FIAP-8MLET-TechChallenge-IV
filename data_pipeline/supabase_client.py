from supabase import create_client, Client
from data_pipeline.config import SUPABASE_URL, SUPABASE_KEY

def get_client() -> Client:
    """
    Create and return a Supabase client instance.

    Returns:
        Client: A Supabase client instance.
    """
    return create_client(SUPABASE_URL, SUPABASE_KEY)

def get_company_id(client: Client, ticker: str) -> int | None:
    """
    Look up a company's id by ticker.

    Args:
        client (Client): The Supabase client instance.
        ticker (str): The ticker symbol of the company.

    Returns:
        int | None: The company's id, or None if the ticker isn't tracked yet.
    """
    result = client.table("companies").select("id").eq("ticker", ticker).execute()
    return result.data[0]["id"] if result.data else None