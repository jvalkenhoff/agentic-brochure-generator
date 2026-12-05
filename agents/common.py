from pathlib import Path

AGENTS_DIR = Path(__file__).parent

def load_prompt(agent: str, file: str = "prompt.md") -> str:
  return (AGENTS_DIR / agent / file).read_text(encoding="utf-8")
