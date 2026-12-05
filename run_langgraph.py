import argparse
import json
import os
import re
from uuid import uuid4
from typing import Literal, TypedDict
from pathlib import Path

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai import OpenAI

from schemas import BrochureReview
from config import MAX_REVISIONS, get_api_key, get_website

from agents.reviewer import review_brochure
from agents.social import create_linkedin_post

from agents.writer import (
  build_brochure_input,
  create_brochure,
  revise_brochure,
)

from paths import (
  DB_PATH,
  RUNS_DIR,
  OutputPaths,
  run_paths,
)

from observability import (
  observe_node,
  record_event,
  write_summary,
)

from research_langchain import research_company_langchain
from retrieval import retrieve_brochure_context

class BrochureState(TypedDict, total=False):
  name: str
  website_url: str
  
  notes: str
  pages: dict[str, str]
  rag_context: str
  
  brochure: str
  review: dict
  revision_count: int
  social_post: dict
  
  human_decision: str
  human_feedback: str
  
def build_workflow(client: OpenAI | None, checkpointer, run_id: str):
  # each node receives the current shared state and returns ONLY its updates
  def research(state: BrochureState) -> dict:
    print("[research] Gathering website information...")
    notes, pages = research_company_langchain(state["name"], state["website_url"])
    return { "notes": notes, "pages": pages}
  
  def retrieve(state: BrochureState) -> dict:
    print("[retrieve] Building RAG context...")
    context = retrieve_brochure_context(state["pages"])
    return {"rag_context": context}
  
  def write(state: BrochureState) -> dict:
    print("[writer] Generating brochure...")
    prompt = build_brochure_input(state['name'], state['website_url'], state['rag_context'])
    brochure = create_brochure(client, prompt)
    return {"brochure": brochure}
    
  def review(state: BrochureState) -> dict:
    print("[reviewer] Evaluating brochure...")
    result = review_brochure(client, state['rag_context'], state['brochure'])
    print(f"[reviewer] Score: {result.score}/10 | Approved: {result.approved}")
    return {"review": result.model_dump()}
  
  def human_review(state: BrochureState) -> dict:
    decision = interrupt({
      "message": "Review the brochure before continuing.",
      "ai_score": state["review"]["score"],
      "ai_approved": state["review"]["approved"],
      "actions": ["approve", "revise", "reject"]
    })
    
    # everything below runs when the graph resumes
    if not isinstance(decision, dict):
      raise ValueError("Invalid human review response")
    
    action = decision.get("action")
    feedback = decision.get("feedback", "")
    
    if action not in ("approve", "revise", "reject"):
      raise ValueError("Unknown human review decision")
    
    if not isinstance(feedback, str):
      raise ValueError("Human feedback must be a string")
    
    feedback = feedback.strip()
    
    if action == "revise" and not feedback:
      raise ValueError("Revision requests require written feedback")
    
    return {
      "human_decision": action,
      "human_feedback": feedback,
    }
  
  def revise(state: BrochureState) -> dict:
    number = state["revision_count"] + 1
    print(f"[writer] Revision {number}/{MAX_REVISIONS}...")
    
    feedback = BrochureReview.model_validate(state["review"])
    
    # human feedback
    human_feedback = state.get("human_feedback", "")
    
    if human_feedback:
      feedback.suggestions.append(f"Human reviewer: {human_feedback}")
    
    revised = revise_brochure(client, state['rag_context'], state['brochure'], feedback)
    return {"brochure": revised, "revision_count": number, "human_feedback": "", "human_decision": ""}
  
  def social(state: BrochureState) -> dict:
    print("[social] Generating LinkedIn post...")
    post = create_linkedin_post(client, state["brochure"])
    return {"social_post": post.model_dump()}

  def route_review(state: BrochureState,) -> Literal["human", "revise"]:
    # Ai recommends approval
    if state["review"]["approved"]:
      return "human"
    
    # ai requests automatic revisions
    if state["revision_count"] < MAX_REVISIONS:
      return "revise"
    
    # let huan decide
    return "human"
  
  def route_human(state: BrochureState,) -> Literal["approve", "revise", "reject"]:
    return state["human_decision"]
  
  def traced(name, function):
    def wrapper(state):
      with observe_node(run_id, name):
        return function(state)
    
    return wrapper
  
  graph = StateGraph(BrochureState)
  
  graph.add_node("research", traced("research", research))
  graph.add_node("retrieve", traced("retrieve", retrieve))
  graph.add_node("write", traced("write", write))
  graph.add_node("review", traced("review", review))
  graph.add_node("revise", traced("revise", revise))
  graph.add_node("human_review", human_review)
  graph.add_node("social", traced("social", social))
  
  graph.add_edge(START, "research")
  graph.add_edge("research", "retrieve")
  graph.add_edge("retrieve", "write")
  graph.add_edge("write", "review")
  graph.add_conditional_edges(
    "review",
    route_review,
    {
      "human": "human_review",
      "revise": "revise",
    }
  )
  
  graph.add_edge("revise", "review")
  
  graph.add_conditional_edges(
    "human_review",
    route_human,
    {
      "approve": "social",
      "revise": "revise",
      "reject": END,
    }
  )
  
  graph.add_edge("social", END)
  
  return graph.compile(checkpointer=checkpointer)

def save_outputs(files: OutputPaths, state: dict) -> None:
  if "notes" in state:
    files.research.write_text(state["notes"] + "\n", encoding="utf-8")
    
  if "pages" in state:
    files.research_sources.write_text("\n\n--\n\n".join(state["pages"].values()) + "\n", encoding="utf-8")
    
  if "rag_context" in state:
    files.rag_context.write_text(state["rag_context"] + "\n", encoding="utf-8")
    
  if "brochure" in state:
    files.brochure_agentic.write_text(state["brochure"] + "\n", encoding="utf-8")
    
  if "review" in state:
    files.review_langgraph.write_text(json.dumps(state["review"], indent=2) + "\n", encoding="utf-8")
    
  if "social_post" in state:
    post = state["social_post"]
    
    hashtags = " ".join(
      f"#{tag.strip().lstrip('#')}" for tag in post["hashtags"] if tag.strip().lstrip("#")
    )
    
    linkedin = (
      f"# {post['title']}\n\n"
      f"{post['content']}\n\n"
      f"{hashtags}\n"
    )
    
    files.linkedin_agentic.write_text(linkedin, encoding="utf-8")
    
def main() -> None:
  parser = argparse.ArgumentParser(description="Persistent LangGraph brochure workflow")
  
  parser.add_argument("command", choices=["start", "status", "resume"])
  parser.add_argument("--run-id", help="Run ID printed by the start command")
  parser.add_argument("--decision", choices=["approve", "revise", "reject"], help="Human review decision")
  parser.add_argument("--feedback", default="", help="Feedback for a requested revision")
  args = parser.parse_args()
  
  if args.command == "resume":
    if not args.decision:
      parser.error("resume requires --decision")
      
    if args.decision == "revise" and not args.feedback.strip():
      parser.error("Revision requests require --feedback")
  elif args.decision or args.feedback:
    parser.error("--decision and --feedback are only valid with resume")
  
  if args.command == "start" and args.run_id:
    parser.error("start creates its own run ID")
    
  if args.command != "start" and not args.run_id:
    parser.error("status and resume require --run-id")
    
  if args.run_id and not re.fullmatch(r"[0-9a-f]{32}", args.run_id):
    parser.error("Invalid run ID")
    
  run_id = (uuid4().hex if args.command == "start" else args.run_id)
  website = get_website() if args.command == "start" else None
  RUNS_DIR.mkdir(parents=True, exist_ok=True)
  
  files = run_paths(run_id)
  
  config = {
    "configurable": {
      "thread_id": run_id,
    },
    "recursion_limit": 30,
  }
  
  # keep the sqlite connection open during execution
  with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
    
    # status inspection doesn't need an openai key
    client = (None if args.command == "status" else OpenAI(api_key=get_api_key()))
    
    workflow = build_workflow(client, checkpointer, run_id)
    
    if args.command == "start":
      record_event(run_id, "workflow_started")
      files.ensure()
      
      print("Run ID:", run_id)
      
      # stop before the writer, after research and rag
      workflow.invoke({
        "name": website["Name"],
        "website_url": website["URL"],
        "revision_count": 0,
      }, config=config,)
    
    else:
      before = workflow.get_state(config)
      
      if not before.values:
        parser.error(f"No checkpoint found for {run_id}")
        
      if args.command == "resume":
        if not before.next:
          parser.error("This run is already finished")
          
        if tuple(before.next) != ("human_review",):
          parser.error("This run is not waiting for human review. " f"Next node: {before.next}")
          
        record_event(run_id, "human_decision", action=args.decision,)
        
        workflow.invoke(
          Command(resume={
            "action": args.decision,
            "feedback": args.feedback
          }), config=config
        )
    
    snapshot = workflow.get_state(config)
    state = dict(snapshot.values or {})
    
    if args.command != "status":
      files.ensure()
      save_outputs(files, state)

    if tuple(snapshot.next) == ("human_review",):
      status = "awaiting_human_review"
    elif snapshot.next:
      status = "pending"
    elif state.get("human_decision") == "reject":
      status = "rejected"
    elif "social_post" in state:
      status = "completed"
    else:
      status = "finished"
      
    # Record the workflow status and update the metrics report
    if args.command != "status":
        record_event(run_id, "workflow_state", status=status)
        summary = write_summary(run_id, state, status)

        print("Estimated model cost (USD):", summary["estimated_cost_usd"],)
      
    print("Run ID:", run_id)
    print("Status:", status)
    if "review" in state:
      review = state["review"]
      print(
          f"AI Review: {review['score']}/10 "
          f"| Approved: {review['approved']}"
      )
    print("Next:", list(snapshot.next))
    print("Files:", files.directory)
  
if __name__ == "__main__":
  main()