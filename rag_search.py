import torch

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# local embedding model
EMBEDDING_MODEL = (
  "sentence-transformers/"
  "paraphrase-multilingual-MiniLM-L12-v2"
)

## sets the length of each splitted text
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3

def create_chunks(pages: dict[str, str]) -> list[dict]:
  ## defines the text splitter for RAG
  splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
  )
  
  chunks = []
  
  ## creates the chunks
  for url, content in pages.items():
    for chunk in splitter.split_text(content):
      chunks.append({
        "url": url,
        "text": chunk
      })
  
  return chunks

def create_embeddings(model: SentenceTransformer, chunks: list[dict]) -> torch.Tensor:
  texts = [chunk["text"] for chunk in chunks]
  
  ## running the local embedding model
  return model.encode_document(texts, convert_to_tensor=True, normalize_embeddings=True,)

def semantic_search(query: str, model: SentenceTransformer, chunks: list[dict], embeddings: torch.Tensor, top_k: int = TOP_K) -> list[dict]:
  query_vector = model.encode_query(query, convert_to_tensor=True, normalize_embeddings=True)
  
  scores = embeddings @ query_vector
  
  values, indices = torch.topk(scores, k=min(top_k, len(chunks)))
  
  results = []
  
  for score, index in zip(values.tolist(), indices.tolist()):
    results.append({
      "score": score,
      "url": chunks[index]["url"],
      "text": chunks[index]["text"],
    })
    
  return results