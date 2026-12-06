from langchain.agents import create_agent

from agents.common import load_model, load_prompt, run_agent
from config import MAX_REVISIONS
from schemas import BrochureReview, BrochureState

# One writer, two entry points: writing a first draft and revising a draft.
# Revising uses the same writer prompt plus the revision instructions.

def build_brochure_input(name: str, website_url: str, content: str) -> str:
  return f"""
Company: {name}
Website: {website_url}

Website content:
{content}
""".strip()

def build_revision_input(source: str, brochure: str, review: BrochureReview) -> str:
  return f"""
Original website content:
{source}

Current brochure:
{brochure}

Reviewer feedback:
{review.model_dump_json(indent=2)}
""".strip()

def _brochure_text(result: dict) -> str:
  content = result["messages"][-1].content
  return content.strip() if isinstance(content, str) else ""

def create_brochure(text: str) -> str:
  writer = create_agent(
    model=load_model(),
    tools=[],
    system_prompt=load_prompt("writer"),
  )

  brochure = _brochure_text(run_agent(writer, text))

  if not brochure:
    raise RuntimeError("LLM return an empty brochure")

  return brochure

def revise_brochure(source: str, brochure: str, review: BrochureReview) -> str:
  reviser = create_agent(
    model=load_model(),
    tools=[],
    system_prompt=load_prompt("writer") + "\n\n" + load_prompt("writer", "revise.md"),
  )

  revised = _brochure_text(run_agent(reviser, build_revision_input(source, brochure, review)))

  if not revised:
    raise RuntimeError("No revised brochure returned")

  return revised

def write_node(state: BrochureState) -> dict:
  print("[writer] Generating brochure...")
  prompt = build_brochure_input(state["name"], state["website_url"], state["rag_context"])
  return {"brochure": create_brochure(prompt)}

def revise_node(state: BrochureState) -> dict:
  number = state["revision_count"] + 1
  print(f"[writer] Revision {number}/{MAX_REVISIONS}...")

  feedback = BrochureReview.model_validate(state["review"])

  # human feedback
  human_feedback = state.get("human_feedback", "")

  if human_feedback:
    feedback.suggestions.append(f"Human reviewer: {human_feedback}")

  revised = revise_brochure(state["rag_context"], state["brochure"], feedback)
  return {"brochure": revised, "revision_count": number, "human_feedback": "", "human_decision": ""}
