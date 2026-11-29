import json

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter

from paths import run_paths

# identifies the current run and graph node
_ACTIVE = ContextVar("active_observation", default=None)

PRICING = {
  "gpt-4.1-mini": {
    "input": 0.40,
    "cached_input": 0.10,
    "output": 1.60,
  }
}

def record_event(run_id: str, event: str, **fields) -> None:
  files = run_paths(run_id=run_id)
  files.ensure()
  
  entry = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "event": event,
    **fields,
  }
  
  with files.events.open("a", encoding="utf-8") as file:
    file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
def estimate_cost(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0,) -> float | None:
  prices = next((rates for name, rates in PRICING.items() if model.startswith(name)), None)
  
  if prices is None:
    return None
  
  cached_tokens = min(cached_tokens, input_tokens)
  uncached_tokens = input_tokens - cached_tokens
  
  cost = (uncached_tokens * prices["input"] + cached_tokens * prices["cached_input"] + output_tokens * prices["output"]) / 1_000_000
  
  return round(cost, 8)

@contextmanager
def observe_node(run_id: str, node: str):
  """Measure a LangGraph node and active model logging."""
  
  token = _ACTIVE.set((run_id, node))
  started = perf_counter()
  
  record_event(run_id, "node_start", node=node)
  
  try:
    yield
  except Exception as e:
    record_event(run_id, "node_error", node=node, error_type=type(e).__name__, duration_seconds=round(perf_counter() - started, 3))
    raise
  else:
    record_event(run_id, "node_end", node=node, duration_seconds=round(perf_counter() - started, 3))
  finally:
    _ACTIVE.reset(token)
    
def record_model_usage(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0, duration_seconds: float | None = None) -> None:
  active = _ACTIVE.get()
  
  if active is None:
    return
  
  run_id, node = active
  
  record_event(run_id, "model_call", node=node, model=model, input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens, duration_seconds=duration_seconds, estimated_cost_usd=estimate_cost(model, input_tokens, output_tokens, cached_tokens))

def record_openai_response(response, duration_seconds: float) -> None:
  """Captures token usage from the API"""
  active = _ACTIVE.get()
  
  if active is None:
    return
  
  usage = getattr(response, "usage", None)
  model = getattr(response, "model", "unknown")
  
  if usage is None:
    run_id, node = active
    record_event(run_id, "model_usage_unavailable", node=node, model=model)
    return
  
  details = getattr(usage, "input_tokens_details", None)
  cached = getattr(details, "cached_tokens", 0) or 0
  
  record_model_usage(model=model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cached_tokens=cached, duration_seconds=round(duration_seconds, 3))
  
def record_langchain_messages(messages: list, default_model: str) -> None:
  """Collect usage and tool requests from research-agent messages."""
  
  active = _ACTIVE.get()
  
  if active is None:
    return
  
  run_id, node = active
  
  for message in messages:
    # model could request multiple tools
    for call in getattr(message, "tool_calls", []) or []:
      record_event(
        run_id,
        "tool_requested",
        node=node,
        tool=call["name"],
      )
      
    usage = getattr(message, "usage_metadata", None)
    
    if not usage:
      continue
    
    metadata = getattr(message, "response_metadata", {}) or {}
    
    model = (metadata.get("model_name") or metadata.get("model") or default_model)
    
    details = usage.get("input_token_details") or {}
    
    record_model_usage(model=model, input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0), cached_tokens=details.get("cache_read", 0))
    
def write_summary(run_id: str, state: dict, status: str) -> dict:
  """rebuild the report from recorded events"""
  files = run_paths(run_id)
  
  events = [
    json.loads(line) for line in files.events.read_text(encoding="utf-8").splitlines() if line.strip()
  ] if files.events.exists() else []
  
  calls = [
    item for item in events if item["event"] == "model_call"
  ]
  
  completed_nodes = [
    item for item in events if item["event"] == "node_end"
  ]
  
  costs = [
    item["estimated_cost_usd"] for item in calls if item["estimated_cost_usd"] is not None
  ]
  
  unpriced = sum(item["estimated_cost_usd"] is None for item in calls)
  
  review = state.get("review") or {}
  
  summary = {
    "run_id": run_id,
    "status": status,
    "model_calls": len(calls),
    "tool_requests": sum(item["event"] == "tool_requested" for item in events),
    "input_tokens": sum(item["input_tokens"] for item in calls),
    "output_tokens": sum(item["output_tokens"] for item in calls),
    "estimated_cost_usd": (round(sum(costs), 8) if not unpriced else None),
    "unpriced_model_calls": unpriced,
    "node_durations_seconds": {
      name: round(sum(item["duration_seconds"] for item in completed_nodes if item["node"] == name), 3) for name in sorted({ item["node"] for item in completed_nodes })
    },
    "ai_review_score": review.get("score"),
    "ai_approved": review.get("approved"),
    "revision_count": state.get("revision_count", 0),
    "human_decision": state.get("human_decision"),
  }
  
  files.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  
  return summary