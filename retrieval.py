
from sentence_transformers import SentenceTransformer

from rag_search import (
    EMBEDDING_MODEL,
    create_chunks,
    create_embeddings,
    semantic_search,
)

RAG_QUERIES = [
    "What is the company's background and expertise?",
    "What services, products and solutions does the company offer?",
    "Which industries and customers does the company serve?",
    "What projects or customer success stories are available?",
    "What is the company culture like and what careers are available?",
    "What contact information is provided?",
]

TOP_K_PER_QUERY = 2


def retrieve_brochure_context(pages: dict[str, str]) -> str:
    # Chunk the collected website pages
    chunks = create_chunks(pages)

    if not chunks:
        raise RuntimeError("No research chunks available")

    print(f"Created {len(chunks)} research chunks")

    # Load local embedding model and generate embeddings
    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    embeddings = create_embeddings(model, chunks)

    # Retrieve relevant chunks
    selected: list[str] = []
    seen: set[tuple[str, str]] = set()

    for query in RAG_QUERIES:
        print(f"Searching: {query}")

        results = semantic_search(
            query=query,
            model=model,
            chunks=chunks,
            embeddings=embeddings,
            top_k=TOP_K_PER_QUERY,
        )

        for result in results:
            key = (result["url"], result["text"])

            if key in seen:
                continue

            seen.add(key)
            selected.append(
                f"Source: {result['url']}\n\n"
                f"{result['text']}"
            )

    if not selected:
        raise RuntimeError("RAG returned no relevant context")

    print(f"Selected {len(selected)} unique chunks")

    return "\n\n---\n\n".join(selected)

def retrieve_node(state: BrochureState) -> dict:
    print("[retrieve] Building RAG context...")
    return {"rag_context": retrieve_brochure_context(state["pages"])}