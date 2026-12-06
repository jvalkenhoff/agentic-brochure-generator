from langchain.agents import create_agent

from agents.common import load_model, load_prompt, run_agent
from schemas import BrochureState
from tools import ResearchSession, build_research_tools

RECURSION_LIMIT = 24

def research_company(name: str, website_url: str) -> tuple[str, dict[str, str]]:
  session = ResearchSession(website_url)

  agent = create_agent(
    model=load_model(),
    tools=build_research_tools(session),
    system_prompt=load_prompt("research"),
  )

  result = run_agent(
    agent,
    f"Research {name} at {website_url} for a company brochure",
    config={"recursion_limit": RECURSION_LIMIT},
  )

  # the last message holds the research notes
  notes = result["messages"][-1].content

  if not isinstance(notes, str) or not notes.strip():
    raise RuntimeError("Research agent did not return notes")

  if not session.read_pages:
    raise RuntimeError("Research agent did not read pages")

  return notes.strip(), session.read_pages

def research_node(state: BrochureState) -> dict:
  print("[research] Gathering website information...")
  notes, pages = research_company(state["name"], state["website_url"])
  return {"notes": notes, "pages": pages}
