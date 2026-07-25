import os
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]

DEFAULT_TICKER = "ITSA4"
RETENTION_YEARS = 4

INVESTIDOR10_URL = "https://investidor10.com.br/acoes/"