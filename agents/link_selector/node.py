from langchain.agents import create_agent

from agents.common import load_prompt, load_model
from config import MODEL
from schemas import LinkSelection

link_selector = create_agent(model=load_model(), system_prompt=load_prompt("link_selector"), response_format=LinkSelection)

def review_node(state) -> dict:
  result = link_selector.invoke({
    "messages": [
      {
        "role": "user",
        "content": (
          f"Research {name} at {website_url} "
          "for a company brochure"
        )
      }
    ]
  }, config={"recursion_limit": 24}))