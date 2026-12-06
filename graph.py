"""The brochure workflow: which nodes exist and how they connect.

Each node lives next to the agent it runs (agents/<name>/node.py).
This file only wires them together and decides the routing.
"""
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.research.node import research_node
from agents.reviewer.node import review_node
from agents.social.node import social_node
from agents.writer.node import revise_node, write_node
from config import MAX_REVISIONS
from observability import observe_node
from retrieval import retrieve_node
from schemas import BrochureState

def human_review_node(state: BrochureState) -> dict:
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

def route_review(state: BrochureState) -> Literal["human", "revise"]:
  # Ai recommends approval
  if state["review"]["approved"]:
    return "human"

  # ai requests automatic revisions
  if state["revision_count"] < MAX_REVISIONS:
    return "revise"

  # let human decide
  return "human"

def route_human(state: BrochureState) -> Literal["approve", "revise", "reject"]:
  return state["human_decision"]

def build_workflow(checkpointer, run_id: str):
  def traced(name, function):
    def wrapper(state):
      with observe_node(run_id, name):
        return function(state)

    return wrapper

  graph = StateGraph(BrochureState)

  graph.add_node("research", traced("research", research_node))
  graph.add_node("retrieve", traced("retrieve", retrieve_node))
  graph.add_node("write", traced("write", write_node))
  graph.add_node("review", traced("review", review_node))
  graph.add_node("revise", traced("revise", revise_node))
  graph.add_node("human_review", human_review_node)
  graph.add_node("social", traced("social", social_node))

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
