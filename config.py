import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

# read config from the project env file
load_dotenv(ROOT / '.env')
MODEL = "gpt-4.1-mini"
MAX_REVISIONS = 2

WEBSITE = {
  "Name": os.getenv("COMPANY_NAME", "").strip(),
  "URL": os.getenv("COMPANY_URL", "").strip(),
}

def get_website() -> dict[str, str]:
  name = WEBSITE["Name"]
  url = WEBSITE["URL"]
  
  if not name:
    raise RuntimeError("COMPANY_NAME is missing in .env")
  
  parsed = urlparse(url)
  
  if parsed.scheme not in ("http", "https") or not parsed.hostname:
    raise RuntimeError("COMPANY_URL must be a valid HTTP(S) URL")
  
  return {"Name": name, "URL": url}

def get_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing")

    if api_key != api_key.strip():
        raise RuntimeError("OPENAI_API_KEY contains extra whitespace")

    return api_key