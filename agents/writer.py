from time import perf_counter

from openai import OpenAI

from config import MODEL
from observability import record_openai_response
from prompts import SP_BROCHURE, SP_REVISE
from schemas import BrochureReview

def build_brochure_input(name: str, website_url: str, content: str) -> str:
  return f"""
Company: {name}
Website: {website_url}

Website content:
{content}
""".strip()
  
def create_brochure(client: OpenAI, text: str) -> str:
  started = perf_counter()
  
  response = client.responses.create(
    model=MODEL,
    instructions=SP_BROCHURE,
    input=text,
    store=False,
  )
  
  record_openai_response(response, perf_counter() - started)
  
  brochure = response.output_text.strip()
  
  if not brochure:
    raise RuntimeError("LLM return an empty brochure")
  
  return brochure

def revise_brochure(client: OpenAI, source: str, brochure: str, review: BrochureReview) -> str:
  started = perf_counter()
  
  response = client.responses.create(
    model=MODEL,
    instructions=SP_REVISE,
    input=f"""
    Original website content:
    {source}
    
    Current brochure:
    {brochure}
    
    Reviewer feedback:
    {review.model_dump_json(indent=2)}
    """,
    store=False,
  )
  
  record_openai_response(response, perf_counter() - started)
  
  revised = response.output_text.strip()
  
  if not revised:
    raise RuntimeError("No revised brochure returned")
  
  return revised