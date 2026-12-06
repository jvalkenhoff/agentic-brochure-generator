from langchain.agents import create_agent

from agents.common import load_model, load_prompt, run_agent
from schemas import SocialPost, BrochureState

def create_linkedin_post(brochure: str) -> SocialPost:
  writer = create_agent(
    model=load_model(),
    tools=[],
    system_prompt=load_prompt("social"),
    response_format=SocialPost,
  )

  post = run_agent(writer, brochure).get("structured_response")

  if post is None:
    raise RuntimeError("No LinkedIn post returned")

  return post

def social_node(state: BrochureState) -> dict:
  print("[social] Generating LinkedIn post...")
  post = create_linkedin_post(state["brochure"])
  return {"social_post": post.model_dump()}
