from functools import cache
from pathlib import Path

from langchain_openai import ChatOpenAI

from config import MODEL, get_api_key
from observability import record_langchain_messages

AGENTS_DIR = Path(__file__).parent

# created on first use, so command like 'status' that don't call a model
# doesn't need an api key
@cache
def load_model() -> ChatOpenAI:
  return ChatOpenAI(model=MODEL, api_key=get_api_key())

def load_prompt(agent: str, file: str = "prompt.md") -> str:
  return (AGENTS_DIR / agent / file).read_text(encoding="utf-8")

def run_agent(agent, content: str, config: dict | None = None) -> dict:
  """Invoke an agent with a single user message and record its token usage."""
  result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config=config
  )
  
  record_langchain_messages(result["messages"], default_model=MODEL)
  
  return result