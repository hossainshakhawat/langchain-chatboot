import tempfile, chromadb
c = chromadb.PersistentClient(path=tempfile.mkdtemp())
print("max_batch_size:", c.get_max_batch_size())
col = c.get_or_create_collection("cfgtest1", configuration={"hnsw": {"space": "cosine"}})
print("configuration hnsw.space:", col.configuration["hnsw"]["space"], "| metadata:", col.metadata)
col.upsert(ids=["a", "b"], embeddings=[[1, 0, 0, 0], [0, 1, 0, 0]], documents=["A", "B"])
r = col.query(query_embeddings=[[1, 0, 0, 0]], n_results=2)
print("distances:", r["distances"])
for w in ({}, {"k": "x", "j": 1}):
    try:
        col.query(query_embeddings=[[1, 0, 0, 0]], n_results=1, where=w)
        print("where", w, "OK")
    except Exception as e:
        print("where", w, "->", type(e).__name__, str(e)[:70])
try:
    c.get_or_create_collection("p")
except Exception as e:
    print("short name ->", type(e).__name__, str(e)[:60])
c2 = c.get_or_create_collection("cfgtest1", configuration={"hnsw": {"space": "l2"}})
print("reopen with l2 ->", c2.configuration["hnsw"]["space"])

# batch limit: upsert one more id than get_max_batch_size() allows, then the same ids in slices
n = c.get_max_batch_size() + 1
big = c.get_or_create_collection("bigbatch", configuration={"hnsw": {"space": "cosine"}})
ids = [f"id{i}" for i in range(n)]
vecs = [[1.0, 0.0, 0.0, float(i % 7)] for i in range(n)]
try:
    big.upsert(ids=ids, embeddings=vecs)
    print(f"upsert of {n} ids in one call: OK")
except Exception as e:
    print(f"upsert of {n} ids in one call -> {type(e).__name__}: {str(e)[:90]}")
step = c.get_max_batch_size()
for i in range(0, n, step):
    big.upsert(ids=ids[i:i + step], embeddings=vecs[i:i + step])
print("upsert in slices of get_max_batch_size(): count =", big.count())
