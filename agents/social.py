from time import perf_counter

from openai import OpenAI

from config import MODEL
from prompts import SP_SOCIAL
from schemas import SocialPost
from observability import record_openai_response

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