"""All tools the agents can call.

Tools that need per-run state (which pages were read, how many calls are left)
are built by a factory that closes over a session object. The agent decides
*when* to call a tool; the session only holds what the tools share.
"""
import json

from threading import Lock
from urllib.parse import urlparse

from langchain.tools import tool
from sentence_transformers import SentenceTransformer

from scraper import crawl_homepage, fetch_single_page, is_same_site
from rag_search import (
  EMBEDDING_MODEL,
  create_chunks,
  create_embeddings,
  semantic_search,
)

MAX_TOOL_CALLS = 8

class ResearchSession:
  """State shared by the research tools during one research run."""

  def __init__(self, website_url: str, max_tool_calls: int = MAX_TOOL_CALLS):
    hostname = urlparse(website_url).hostname
    if not hostname:
      raise ValueError("Invalid website URL")

    self.website_url = website_url
    self.hostname = hostname
    self.max_tool_calls = max_tool_calls

    self.allowed_urls = {website_url}
    self.discovered_links: list[str] | None = None
    self.read_pages: dict[str, str] = {}
    self.tool_calls_used = 0

    # local knowledge base
    self.embedding_model: SentenceTransformer | None = None
    self.indexed_chunks: list[dict] = []
    self.indexed_embeddings = None
    self.indexed_page_count = 0

    # in order to prevent concurrent tool calls
    self.lock = Lock()

  def use_tool_call(self) -> bool:
    """Count a tool call. Returns False once the limit is reached."""
    if self.tool_calls_used >= self.max_tool_calls:
      return False

    self.tool_calls_used += 1
    return True

def build_research_tools(session: ResearchSession) -> list:
  # langchain helps combining the json tool calling and the functions in one,
  # eliminating the need to build separate schemas for each tool call
  @tool
  def discover_links() -> str:
    """Discover links on the company's homepage"""
    with session.lock:
      if not session.use_tool_call():
        return "Tool limit reached."

      print("Tool requested: discover_links")

      if session.discovered_links is None:
        session.discovered_links = crawl_homepage(session.website_url)
        session.allowed_urls.update(session.discovered_links)

      return json.dumps({"links": session.discovered_links})

  @tool
  def read_page(url: str) -> str:
    """Read the webpage from discovered links."""
    with session.lock:
      if not session.use_tool_call():
        return "Tool limit reached."

      print(f"Tool requested: read_page({url})")

      if url not in session.allowed_urls:
        return "Error: URL is not in the allowed list"

      # reuse already collected content
      if url in session.read_pages:
        content = session.read_pages[url]
      else:
        content, final_url = fetch_single_page(url)

        if not is_same_site(final_url, session.hostname):
          return "Error: page went off site"

        if not content:
          return "Error: Could not read page."

        session.read_pages[url] = content

      print(f"  Indexed: {len(content)} characters")

      return json.dumps({
        "url": url,
        "status": "indexed",
        "characters": len(content),
        "preview": content[:300]
      }, ensure_ascii=False)

  @tool
  def search_knowledge_base(query: str) -> str:
    """Search indexed company webpages using semantic similarity."""
    with session.lock:
      if not session.use_tool_call():
        return "Tool limit reached."

      print(f"Tool requested: search_knowledge_base({query})")

      if not session.read_pages:
        return "Knowledge base is empty. Read some pages first."

      # Build or refresh the vector index
      if session.indexed_page_count != len(session.read_pages):
        if session.embedding_model is None:
          session.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

        session.indexed_chunks = create_chunks(session.read_pages)

        if not session.indexed_chunks:
          return "No chunks available for semantic search."

        session.indexed_embeddings = create_embeddings(session.embedding_model, session.indexed_chunks)
        session.indexed_page_count = len(session.read_pages)
        print(
          f"Knowledge base indexed: "
          f"{len(session.read_pages)} pages, "
          f"{len(session.indexed_chunks)} chunks"
        )

      results = semantic_search(
        query=query,
        model=session.embedding_model,
        chunks=session.indexed_chunks,
        embeddings=session.indexed_embeddings,
        top_k=3,
      )

      return json.dumps(
        {
          "query": query,
          "results": [
            {
              "url": result["url"],
              "score": round(result["score"], 3),
              "text": result["text"],
            }
            for result in results
          ]
        },
        ensure_ascii=False,
      )

  return [discover_links, read_page, search_knowledge_base]
