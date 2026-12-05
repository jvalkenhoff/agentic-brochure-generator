from openai import OpenAI
from research_langchain import research_company_langchain

from main import (
  WEBSITE,
  get_api_key,
  run_editorial_workflow
)

from agents.writer import (
  build_brochure_input,
  create_brochure,
)

from retrieval import retrieve_brochure_context

from paths import LEGACY_OUTPUTS

def main() -> None:
  LEGACY_OUTPUTS.ensure()
  client = OpenAI(api_key=get_api_key())
  
  print("Starting research agent...")
  
  notes, pages = research_company_langchain(WEBSITE["Name"], WEBSITE["URL"])
  
  source_content = "\n\n--\n\n".join(pages.values())
  
  LEGACY_OUTPUTS.research.write_text(notes + "\n", encoding='utf-8')
  LEGACY_OUTPUTS.research_sources.write_text(source_content + "\n", encoding='utf-8')
  
  print(f"Research completed. Read {len(pages)} pages.")
  print("Generating initial brochure...")
  
  print("Building RAG context...")
  rag_context = retrieve_brochure_context(pages)
  
  # save the retrieved context
  LEGACY_OUTPUTS.rag_context.write_text(rag_context + "\n", encoding='utf-8')
  
  print(
    f"Original content: {len(source_content)} characters\n"
    f"Retrieved context: {len(rag_context)} characters"
  )
  
  brochure_input = build_brochure_input(WEBSITE["Name"], WEBSITE["URL"], rag_context,)
  initial_brocure = create_brochure(client, brochure_input)
  
  print("Starting editorial workflow...")
  brochure, review, social_post = run_editorial_workflow(client, rag_context, initial_brocure)
  LEGACY_OUTPUTS.brochure_agentic.write_text(brochure + "\n", encoding='utf-8')
  LEGACY_OUTPUTS.review_agentic.write_text(review.model_dump_json(indent=2), encoding="utf-8")
  
  if social_post is not None:
    hashtags = " ".join(f"#{tag.strip().lstrip('#').replace(' ', '')}" for tag in social_post.hashtags if tag.strip().lstrip("#"))
    linkedin = (
      f"# {social_post.title}\n\n"
      f"{social_post.content}\n\n"
      f"{hashtags}\n"
    )
    LEGACY_OUTPUTS.linkedin_agentic.write_text(linkedin, encoding='utf-8')
  
  print("Agentic workflow completed!")
  
if __name__ == "__main__":
  main()