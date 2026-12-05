from pathlib import Path
from langchain_openai import ChatOpenAI
from config import get_api_key, MODEL

AGENTS_DIR = Path(__file__).parent

def load_prompt(agent: str, file: str = "prompt.md") -> str:
  return (AGENTS_DIR / agent / file).read_text(encoding="utf-8")

def load_model() -> ChatOpenAI:
  return ChatOpenAI(model=MODEL, api_key=get_api_key(),)