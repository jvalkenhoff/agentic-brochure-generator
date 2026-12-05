from openai import OpenAI

from config import MODEL
from prompts import SP_LINK_SELECT
from schemas import Link, LinkSelection, CrawlResult

def build_links_input(website_url: str, links: list[str]) -> str:
  return f"""
Here is the list of links on the website {website_url}.
Please decide which of these are relevant weblinks for a brochure about the company.
respond with the full https url in JSON format.
Do not include Terms of Service, Privacy, email links, links to PDF files.

Links (some might be relative links):
""" + "\n".join(links)

def extract_relevant_links(client: OpenAI, name: str, website_url: str, available_links: list[str]) -> CrawlResult:
  response = client.responses.parse(
    model=MODEL,
    instructions=SP_LINK_SELECT,
    input=build_links_input(website_url, available_links),
    text_format=LinkSelection,
    store=False,
  )
  
  selection = response.output_parsed
  
  if selection is None:
    raise RuntimeError(f"No structured output for {name}")
  
  # this ensures unique links, filtering out possible duplicates returned by the LLM
  allowed_urls = set(available_links)
  seen: set[str] = set()
  selected_links: list[Link] = []
  
  for link in selection.links:
    if link.url not in allowed_urls:
      print(f"Ignoring unlisted URL: {link.url}")
      continue
    
    if link.url not in seen:
      selected_links.append(link)
      seen.add(link.url)
  
  return CrawlResult(
    name=name,
    links=selected_links,
  )
