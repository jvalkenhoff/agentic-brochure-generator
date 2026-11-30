from pathlib import Path
from config import ROOT

# shared dirs
OUTPUTS_DIR = ROOT / "outputs"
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
    self.brochure = directory / "brochure.md"
    self.brochure_agentic = directory / "brochure_agentic.md"
    
    # reviews
    self.review = directory / "review.json"
    self.review_agentic = directory / "review_agentic.json"
    self.review_langgraph = directory / "review_langgraph.json"
    
    # social media
    self.linkedin = directory / "linkedin.md"
    self.linkedin_agentic = directory / "linkedin_agentic.md"
    
    # observability
    self.events = directory / "events.jsonl"
    self.summary = directory / "summary.json"
    
    # eval
    self.evaluation = directory / "evaluation.json"
    
  def ensure(self) -> None:
    self.directory.mkdir(parents=True, exist_ok=True)
    
# used by the original scripts
LEGACY_OUTPUTS = OutputPaths(OUTPUTS_DIR)

# used by langgraph
def run_paths(run_id: str) -> OutputPaths:
  return OutputPaths(RUNS_DIR / run_id)