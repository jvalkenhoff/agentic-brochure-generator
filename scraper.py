from urllib.parse import urlparse
from playwright.sync_api import (
  sync_playwright,
  Page,
  Error as PlaywrightError,
)

from schemas import Link

def is_same_site(url: str, base_hostname: str) -> bool:
  parsed = urlparse(url)
  return parsed.hostname == base_hostname and parsed.scheme in ("http", "https")

def load_page(page: Page, url: str) -> bool:
  """Loads the page"""
  try:
    response = page.goto(url, wait_until='domcontentloaded', timeout=15000)
  except PlaywrightError as e:
    print(f"Failed to load {url}: {e}")
    return False
  
  if response is None or not response.ok:
    status = response.status if response else "No response"
    print(f"Skipping {url}: {status}")
    return False
  
  content_type = response.headers.get("content-type", "")
  
  if "text/html" not in content_type.lower():
    print(f"Skipping page: {url}")
    return False
  
  return True

def crawl_homepage(start_url: str) -> list[str]:
  hostname = urlparse(start_url).hostname
  
  if not hostname:
    raise ValueError(f"Invalid website URL: {start_url}")

  with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)

    try:
      page = browser.new_context(locale='en-US').new_page()

      if not load_page(page, start_url):
        raise RuntimeError("Unable to load homepage")

      hrefs = page.locator("a[href]").evaluate_all("els => els.map(el => el.href.split('#')[0])")

    finally:
      browser.close()

  links: list[str] = []
  seen: set[str] = set()
  
  for url in hrefs:
    if is_same_site(url, hostname) and url not in seen:
      links.append(url)
      seen.add(url)
      
  return links

def fetch_page_content(page: Page, url: str) -> str:
  if not load_page(page, url):
    return ""
  try:
    text = page.evaluate("""
      () => {
          const root = document.querySelector('main') || document.body;
          return root.innerText;
      }
    """)
  except PlaywrightError as e:
    print(f"Failed to extract content from {url}: {e}")
    return ""
    
  text = text.strip()[:4000]
  
  if not text:
    return ""

  return f"{page.url}\n\n{text}"

def fetch_relevant_pages(homepage_url: str, links: list[Link]) -> str:
  sections: list[str] = []
  
  with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)

    try:
      page = browser.new_context(locale='en-US').new_page()
      
      ## Fetch homepage
      homepage = fetch_page_content(page, homepage_url)
      
      if homepage:
        sections.append(f"## Homepage\n\n{homepage}")

      for link in links:
        content = fetch_page_content(page, link.url)
        
        if not content:
          continue
        
        heading = link.type.replace("_", " ").title()
        sections.append(f"## {heading}\n\n{content}")
        
    finally:
      browser.close()
      
    if not sections:
      raise RuntimeError("No website content could be extracted")
  
  return "\n\n".join(sections)