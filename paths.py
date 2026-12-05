from pathlib import Path
from config import ROOT

# shared dirs
RUNS_DIR = ROOT / "runs"

# langgraph db
DB_PATH = RUNS_DIR / "checkpoints.sqlite3"

class OutputPaths:
  def __init__(self, directory: Path):
    self.directory = directory
    
    # rag / research
    self.research = directory / "research.md"
    self.research_sources = directory / "research_sources.md"
    self.rag_context = directory / "rag_context.md"
    
    # brochure
    self.brochure_agentic = directory / "brochure_agentic.md"
    
    # reviews
    self.review_langgraph = directory / "review_langgraph.json"
    
    # social media
    self.linkedin_agentic = directory / "linkedin_agentic.md"
    
    # observability
    self.events = directory / "events.jsonl"
    self.summary = directory / "summary.json"
    
    # eval
    self.evaluation = directory / "evaluation.json"
    
  def ensure(self) -> None:
    self.directory.mkdir(parents=True, exist_ok=True)

# used by langgraph
def run_paths(run_id: str) -> OutputPaths:
  return OutputPaths(RUNS_DIR / run_id)