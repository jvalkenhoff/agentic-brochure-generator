from langchain.agents import create_agent

from agents.common import load_model, load_prompt, run_agent
from schemas import Link, LinkSelection, CrawlResult

# not wired into the graph yet; research agent discovers links itself
def build_links_input(website_url: str, links: list[str]) -> str:
  return f"""
Here is the list of links on the website {website_url}.
Please decide which of these are relevant weblinks for a brochure about the company.
respond with the full https url in JSON format.
Do not include Terms of Service, Privacy, email links, links to PDF files.

Links (some might be relative links):
""" + "\n".join(links)

def extract_relevant_links(name: str, website_url: str, available_links: list[str]) -> CrawlResult:
  selector = create_agent(model=load_model(), tools=[], system_prompt=load_prompt("link_selector"), response_format=LinkSelection)
  
  selection = run_agent(selector, build_links_input(website_url, available_links)).get("structured_response")
  
  if selection is None:
    raise RuntimeError(f"No structured output for {name}")
  
  # this ensures unique links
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
