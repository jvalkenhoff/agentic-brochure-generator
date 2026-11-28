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
from openai import OpenAI

from main import (
  ROOT,
  WEBSITE,
  MAX_REVISIONS,
  BrochureReview,
  SocialPost,
  build_brochure_input,
  create_brochure,
  create_linkedin_post,
  get_api_key,
  review_brochure,
  revise_brochure
)

from paths import (
  DB_PATH,
  RUNS_DIR,
  OutputPaths,
  run_paths,
)

from config import get_website

from research_langchain import research_company_langchain
from run_agentic import retrieve_brochure_context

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
  
def build_workflow(client: OpenAI | None, checkpointer):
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
  
  def revise(state: BrochureState) -> dict:
    number = state["revision_count"] + 1
    print(f"[writer] Revision {number}/{MAX_REVISIONS}...")
    
    feedback = BrochureReview.model_validate(state["review"])
    
    revised = revise_brochure(client, state['rag_context'], state['brochure'], feedback)
    return {"brochure": revised, "revision_count": number}
  
  def social(state: BrochureState) -> dict:
    print("[social] Generating LinkedIn post...")
    post = create_linkedin_post(client, state["brochure"])
    return {"social_post": post.model_dump()}
  
  def route_review(state: BrochureState) -> Literal["approved", "revise", "stop"]:
    if state["review"]["approved"]:
        return "approved"

    if state["revision_count"] < MAX_REVISIONS:
        return "revise"

    return "stop"
  
  graph = StateGraph(BrochureState)
  
  graph.add_node("research", research)
  graph.add_node("retrieve", retrieve)
  graph.add_node("write", write)
  graph.add_node("review", review)
  graph.add_node("revise", revise)
  graph.add_node("social", social)
  
  graph.add_edge(START, "research")
  graph.add_edge("research", "retrieve")
  graph.add_edge("retrieve", "write")
  graph.add_edge("write", "review")
  graph.add_conditional_edges(
    "review",
    route_review,
    {"approved": "social", "revise": "revise", "stop": END}
  )
  graph.add_edge("revise", "review")
  graph.add_edge("social", END)
  
  return graph.compile(checkpointer=checkpointer)

def save_outputs(files: OutputPaths, state: dict) -> None:
  if "notes" in state:
    files.research.write_text(state["notes"] + "\n", encoding="utf-8")
    
  if "pages" in state:
    files.research.write_text("\n\n--\n\n".join(state["pages"].values()) + "\n", encoding="utf-8")
    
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
    
    files.linked_agentic.write_text(linkedin, encoding="utf-8")
    
def main() -> None:
  parser = argparse.ArgumentParser(description="Persistent LangGraph brochure workflow")
  
  parser.add_argument("command", choices=["start", "status", "resume"])
  parser.add_argument("--run-id", help="Run ID printed by the start command")
  args = parser.parse_args()
  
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
    
    workflow = build_workflow(client, checkpointer)
    
    if args.command == "start":
      files.ensure()
      
      print("Run ID:", run_id)
      
      # stop before the writer, after research and rag
      workflow.invoke({
        "name": website["Name"],
        "website_url": website["URL"],
        "revision_count": 0,
      }, config=config, interrupt_before=['write'])
    
    else:
      before = workflow.get_state(config)
      
      if not before.values:
        parser.error(f"No checkpoint found for {run_id}")
        
      if args.command == "resume":
        if not before.next:
          parser.error("This run is already finished")
          
        if tuple(before.next) != ("write",):
          parser.error(f"Run is not at the demo checkpoint: {before.next}")
          
        # continue from the existing checkpoint
        workflow.invoke(None, config=config)
    
    snapshot = workflow.get_state(config)
    state = dict(snapshot.values or {})
    
    if args.command != "status":
      files.ensure()
      save_outputs(files, state)
    
    if snapshot.next:
      status = ("paused_before_writer" if tuple(snapshot.next) == ("write",) else "pending")
    else:
      status = ("completed" if "social_post" in state else "finished_without_approval")
    
    print("Run ID:", run_id)
    print("Status:", status)
    print("Next:", list(snapshot.next))
    print("Files:", files.directory)
  
if __name__ == "__main__":
  main()