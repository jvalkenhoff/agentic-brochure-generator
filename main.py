from time import perf_counter

from openai import OpenAI, OpenAIError
from playwright.sync_api import Error as PlaywrightError

from scraper import (
  crawl_homepage,
  fetch_relevant_pages,
)

from schemas import (
  Link,
  LinkSelection,
  CrawlResult,
  BrochureReview,
  SocialPost,
  BrochureAnalysis,
)

from prompts import (
  SP_LINK_SELECT,
  SP_BROCHURE,
  SP_REVIEW,
  SP_REVISE,
  SP_SOCIAL,
)

from agents.writer import (
  build_brochure_input,
  create_brochure,
  revise_brochure,
)

from config import (
  MAX_REVISIONS,
  MODEL,
  WEBSITE,
  get_api_key,
  get_website,
)

from observability import record_openai_response

from paths import LEGACY_OUTPUTS
OUTPUT_PATH = LEGACY_OUTPUTS.brochure

def openai_client (api_key: str) -> OpenAI:
  return OpenAI(api_key=api_key)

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


def review_brochure(client: OpenAI, source: str, brochure: str) -> BrochureReview:
  started = perf_counter()
  
  response = client.responses.parse(
    model=MODEL,
    instructions=SP_REVIEW,
    input=f"""
    Original website content:
    {source}
    
    Brochure to review:
    {brochure}
    """,
    text_format=BrochureReview,
    store=False,
  )
  
  record_openai_response(response, perf_counter() - started)
  
  if response.output_parsed is None:
    raise RuntimeError("No brochure review returned")
  
  return response.output_parsed

def create_linkedin_post(client: OpenAI, brochure: str) -> SocialPost:
  started = perf_counter()
  
  response = client.responses.parse(
    model=MODEL,
    instructions=SP_SOCIAL,
    input=brochure,
    text_format=SocialPost,
    store=False,
  )
  
  record_openai_response(response, perf_counter() - started)
  
  if response.output_parsed is None:
    raise RuntimeError("No LinkedIn post returned")
  
  return response.output_parsed

# This is where the workflow kicks off. in short:
# 1. writes the brochure
# 2. review brochure
# 3. revise the brochure after the review
def run_editorial_workflow(client: OpenAI, source: str, initial_brochure: str) -> tuple[str, BrochureReview, SocialPost | None]:
  brochure = initial_brochure
  
  for attempt in range(MAX_REVISIONS + 1):
    print(f"Reviewing brochure (round {attempt + 1})...")
    
    review = review_brochure(client, source, brochure)
    
    print(f"Score: {review.score}/10")
    print(f"Approved: {review.approved}")
    
    if review.approved:
      post = create_linkedin_post(client, brochure)
      return brochure, review, post
    
    if attempt < MAX_REVISIONS:
      print("Revising brochure...")
      ## instead of just saving the review.json, we use the review, to revise the brochure
      ## to create a better version of it.
      brochure = revise_brochure(client, source, brochure, review)
      
  print("Revision limit reached. Manual review required")
  return brochure, review, None

def main() -> None:
  try:
    get_website()
    LEGACY_OUTPUTS.ensure()
    client = OpenAI(api_key=get_api_key())
    
    print("Discovering website links...")
    links = crawl_homepage(WEBSITE["URL"])
    print(f"Found {len(links)} internal links")
    
    print("Selecting relevant links...")
    selection = extract_relevant_links(client, WEBSITE["Name"], WEBSITE["URL"], links)
    print(f"Selected {len(selection.links)} relevant pages")
    
    print("Fetching website content...")
    content = fetch_relevant_pages(WEBSITE["URL"], selection.links)
    
    print("Generating initial brochure...")
    brochure_input = build_brochure_input(WEBSITE["Name"], WEBSITE["URL"], content)
    initial_brochure = create_brochure(client, brochure_input)
    
    # Run the workflow:
    print("Running the workflow...")
    brochure, review, social_post = run_editorial_workflow(client, content, initial_brochure)
    OUTPUT_PATH.write_text(brochure + "\n", encoding="utf-8")
    print(f"Brochure saved to: {OUTPUT_PATH}")
    
    review_path = LEGACY_OUTPUTS.review
    LEGACY_OUTPUTS.review.write_text(review.model_dump_json(indent=2), encoding='utf-8')
    print(f"review saved to: {review_path}")
    
    
    # format the social media post
    if social_post is not None:
      hashtags = " ".join(
        f"#{tag.strip().lstrip("#").replace(' ', '')}" for tag in social_post.hashtags
        if tag.strip().lstrip("#")
      )
    
      linkedin = (
        f"# {social_post.title}\n\n"
        f"{social_post.content}\n\n"
        f"{hashtags}\n"
      )
      
      LEGACY_OUTPUTS.linkedin.write_text(linkedin, encoding='utf-8')
      
      print(f"Social media post saved to {LEGACY_OUTPUTS.linkedin}")
    
  except (RuntimeError, ValueError, OSError, OpenAIError, PlaywrightError) as e:
    raise SystemExit(f"Brochure generation failed: {e}") from e

if __name__ == "__main__":
  main()