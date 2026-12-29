import tempfile, hashlib
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

class Boom(Embeddings):
    """Embedding function that must NOT be called when vectors are precomputed."""
    def embed_documents(self, texts): raise RuntimeError("embed_documents called")
    def embed_query(self, t): raise RuntimeError("embed_query called")

print("Chroma methods:", [m for m in dir(Chroma) if not m.startswith('_') and ('vector' in m or 'embed' in m or 'upsert' in m or m.startswith('add'))])
vs = Chroma(collection_name="vec1", embedding_function=Boom(), persist_directory=tempfile.mkdtemp(),
            collection_metadata={"hnsw:space": "cosine"})
def v(i): return [1.0 if j == i else 0.0 for j in range(4)]
col = vs._collection
col.upsert(ids=["a", "b"], embeddings=[v(0), v(1)], documents=["A", "B"], metadatas=[{"k": "x"}, {"k": "y"}])
col.upsert(ids=["a"], embeddings=[v(0)], documents=["A2"], metadatas=[{"k": "x2"}])
print("count", col.count(), col.get(ids=["a"])["documents"])
try:
    r = vs.similarity_search_by_vector_with_relevance_scores(v(0), k=2)
    print("by_vector_with_relevance_scores:", [(d.page_content, round(s, 3)) for d, s in r])
except Exception as e:
    print("by_vector_with_relevance_scores FAIL", type(e).__name__, str(e)[:100])
try:
    r = vs.similarity_search_by_vector(v(0), k=2, filter={"k": "y"})
    print("by_vector filter:", [d.page_content for d in r])
except Exception as e:
    print("by_vector FAIL", type(e).__name__, str(e)[:100])
try:
    r = vs.similarity_search_with_score_by_vector(v(0), k=2) if hasattr(vs, "similarity_search_with_score_by_vector") else None
    print("with_score_by_vector:", r and [(d.page_content, round(s, 3)) for d, s in r])
except Exception as e:
    print("with_score_by_vector FAIL", type(e).__name__, str(e)[:100])
