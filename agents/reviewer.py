from time import perf_counter

from openai import OpenAI

from config import MODEL
from prompts import SP_REVIEW
from schemas import BrochureReview
from observability import record_openai_response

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