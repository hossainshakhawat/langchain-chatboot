import tempfile, hashlib
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

class Fake(Embeddings):
    def _v(self, t):
        h = hashlib.sha256(t.encode()).digest()
        return [b / 255.0 + 0.01 for b in h[:16]]
    def embed_documents(self, texts): return [self._v(t) for t in texts]
    def embed_query(self, t): return self._v(t)

d = tempfile.mkdtemp()
vs = Chroma(collection_name="spike", embedding_function=Fake(), persist_directory=d,
            collection_metadata={"hnsw:space": "cosine"})
vs.add_documents([Document(page_content="alpha", metadata={"k": "a", "page": 1})], ids=["c1"])
try:
    vs.add_documents([Document(page_content="alpha CHANGED", metadata={"k": "b", "page": 2})], ids=["c1"])
    got = vs.get(ids=["c1"])
    print("add_documents same id: no error; count =", vs._collection.count(), "| text now:", got["documents"], got["metadatas"])
except Exception as e:
    print("add_documents same id raised:", type(e).__name__, e)
vs.update_documents(ids=["c1"], documents=[Document(page_content="alpha UPDATED", metadata={"k": "c"})])
print("update_documents:", vs.get(ids=["c1"])["documents"])

# list metadata
try:
    vs.add_documents([Document(page_content="x", metadata={"l": ["a", "b"]})], ids=["c2"])
    print("list metadata accepted")
except Exception as e:
    print("list metadata rejected:", type(e).__name__, str(e)[:120])

# scores + filter
vs.add_documents([Document(page_content="beta", metadata={"k": "z"}), Document(page_content="gamma", metadata={"k": "z"})], ids=["c3", "c4"])
r = vs.similarity_search_with_score("alpha UPDATED", k=3)
print("similarity_search_with_score (distance, lower=closer):", [(d.page_content, round(s, 4)) for d, s in r])
r = vs.similarity_search_with_relevance_scores("alpha UPDATED", k=3)
print("relevance_scores:", [(d.page_content, round(s, 4)) for d, s in r])
r = vs.similarity_search("beta", k=5, filter={"k": "z"})
print("filter equality:", sorted(d.page_content for d in r))
vs.delete(ids=["c3"])
print("after delete count:", vs._collection.count())
# empty store search
e = Chroma(collection_name="empty", embedding_function=Fake(), persist_directory=tempfile.mkdtemp())
print("empty search:", e.similarity_search("q", k=3))
# space is fixed at creation
vs2 = Chroma(collection_name="spike", embedding_function=Fake(), persist_directory=d, collection_metadata={"hnsw:space": "l2"})
print("reopen with different space ->", vs2._collection.metadata)
mm = vs.max_marginal_relevance_search("alpha", k=2, fetch_k=4)
print("mmr ok", len(mm))
