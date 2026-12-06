from langchain.agents import create_agent

from agents.common import load_model, load_prompt, run_agent
from schemas import BrochureReview, BrochureState

def build_review_input(source: str, brochure: str) -> str:
  return f"""
Original website content:
{source}

Brochure to review:
{brochure}
""".strip()

def review_brochure(source: str, brochure: str) -> BrochureReview:
  reviewer = create_agent(
    model=load_model(),
    tools=[],
    system_prompt=load_prompt("reviewer"),
    response_format=BrochureReview,
  )

  result = run_agent(reviewer, build_review_input(source, brochure))
  review = result.get("structured_response")

  if review is None:
    raise RuntimeError("No brochure review returned")

  return review

def review_node(state: BrochureState) -> dict:
  print("[reviewer] Evaluating brochure...")
  result = review_brochure(state["rag_context"], state["brochure"])
  print(f"[reviewer] Score: {result.score}/10 | Approved: {result.approved}")
  return {"review": result.model_dump()}
