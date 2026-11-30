import argparse
import json
import re

from datetime import datetime, timezone
from paths import run_paths

def main() -> None:
  parser = argparse.ArgumentParser(description="Evaluate an AI-generated brochure")
  parser.add_argument("--run-id", required=True)
  parser.add_argument("--grounding", type=int, required=True)
  parser.add_argument("--coverage", type=int, required=True)
  parser.add_argument("--clarity", type=int, required=True)
  parser.add_argument("--notes", default="")
  
  args = parser.parse_args()
  
  # validate the run id
  if not re.fullmatch(r"[0-9a-f]{32}", args.run_id):
    parser.error("Invalid run ID")
    
  # Ensure scores use 1 - 5
  scores = {
    "grounding": args.grounding,
    "coverage": args.coverage,
    "clarity": args.clarity,
  }
  
  for criterion, score in scores.items():
    if not 1 <= score <= 5:
      parser.error(f"{criterion} must be between 1 and 5")
  
  files = run_paths(args.run_id)
  
  # evaluate saved executions
  required = [
    files.brochure_agentic,
    files.research_sources,
    files.summary
  ]
  
  for path in required:
    if not path.exists():
      parser.error(f"Missing file: {path}")
      
  summary = json.loads(files.summary.read_text(encoding="utf-8"))
  quality_score = round(sum(scores.values()) / len(scores), 2)
  
  evaluation = {
    "run_id": args.run_id,
    "evaluated_at": datetime.now(timezone.utc).isoformat(),
    "evaluation_type": "human",
    "quality": {
      **scores,
      "average": quality_score,
    },
    "notes": args.notes,
    "ai_review": {
      "score": summary.get("ai_review_score"),
      "approved": summary.get("ai_approved"),
    },
    
    "efficiency": {
      "model_calls": summary.get("model_calls"),
      "input_tokens": summary.get("input_tokens"),
      "output_tokens": summary.get("output_tokens"),
      "estimated_cost_usd": summary.get("estimated_cost_usd"),
      "node_durations_seconds": summary.get("node_durations_seconds")
    }
  }
  
  files.evaluation.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
  
  print(f"Run ID: {args.run_id}")
  print(f"Quality score: {quality_score}/5")
  print("AI review score:", evaluation["ai_review"]["score"])
  print("Estimated cost (USD):", evaluation["efficiency"]["estimated_cost_usd"])
  print(f"Saved evaluation: {files.evaluation}")

if __name__ == "__main__":
  main()