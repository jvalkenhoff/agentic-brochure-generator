import argparse
import json
import re

from paths import run_paths

METRICS = [
    ("Grounding", ("quality", "grounding"), "int"),
    ("Coverage", ("quality", "coverage"), "int"),
    ("Clarity", ("quality", "clarity"), "int"),
    ("Quality average", ("quality", "average"), "decimal"),
    ("AI reviewer score", ("ai_review", "score"), "int"),
    ("Model calls", ("efficiency", "model_calls"), "int"),
    ("Input tokens", ("efficiency", "input_tokens"), "int"),
    ("Output tokens", ("efficiency", "output_tokens"), "int"),
    ("Estimated cost", ("efficiency", "estimated_cost_usd"), "usd"),
]

def load_evaluation(run_id: str) -> dict:
  if not re.fullmatch(r"[0-9a-f]{32}", run_id):
    raise ValueError(f"Invalid run ID: {run_id}")
  
  path = run_paths(run_id).evaluation
  
  if not path.is_file():
    raise FileNotFoundError(f"No evaluation found for run {run_id}")
  
  data = json.loads(path.read_text(encoding="utf-8"))
  
  if data.get("run_id") != run_id:
    raise ValueError(f"Run ID mismatch in {path}")
  
  return data

def get_metric(data: dict, keys: tuple):
  value = data
  
  for key in keys:
    if not isinstance(value, dict):
      return None
    
    value = value.get(key)
  
  return value

def format_value(value, kind: str) -> str:
    if value is None:
        return "N/A"

    if kind == "usd":
        return f"${value:.6f}"

    if kind == "decimal":
        return f"{value:.2f}"

    return f"{value:,}"

def format_delta(a, b, kind: str) -> str:
    if a is None or b is None:
        return "N/A"

    difference = b - a

    if kind == "usd":
        return f"{difference:+.6f}"

    if kind == "decimal":
        return f"{difference:+.2f}"

    return f"{difference:+,}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evaluated workflow runs")

    parser.add_argument("baseline")
    parser.add_argument("candidate")

    args = parser.parse_args()

    baseline = load_evaluation(args.baseline)
    candidate = load_evaluation(args.candidate)

    print(f"\nBaseline:  {args.baseline}")
    print(f"Candidate: {args.candidate}\n")

    print(
        f"{'Metric':<22}"
        f"{'Baseline':>15}"
        f"{'Candidate':>15}"
        f"{'Delta':>15}"
    )

    print("-" * 67)

    for label, keys, kind in METRICS:
        a = get_metric(baseline, keys)
        b = get_metric(candidate, keys)

        print(
            f"{label:<22}"
            f"{format_value(a, kind):>15}"
            f"{format_value(b, kind):>15}"
            f"{format_delta(a, b, kind):>15}"
        )

    print("\nDelta = candidate minus baseline.")


if __name__ == "__main__":
    main()