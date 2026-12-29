import tempfile, os, json, inspect
import pyarrow as pa, pyarrow.parquet as pq
from datasets import load_dataset
import datasets
print("datasets", datasets.__version__)
d = tempfile.mkdtemp()
tbl = pa.table({"id": list(range(20)), "text": [f"row {i} text" for i in range(20)], "meta": [i % 3 for i in range(20)]})
pq.write_table(tbl, os.path.join(d, "train-00000.parquet"))

def t(label, fn):
    try:
        r = fn()
        print("OK  ", label, "->", r)
    except Exception as e:
        print("FAIL", label, "->", type(e).__name__, str(e)[:160].replace("\n", " "))

# local dir with parquet (what an attacker-supplied 'dataset' string could be)
t("local dir, streaming, split=train", lambda: type(load_dataset(d, split="train", streaming=True)).__name__)
t("local dir, streaming, split='train[:5]'", lambda: len(list(load_dataset(d, split="train[:5]", streaming=True))))
t("local dir, NON-streaming, split='train[:5]'", lambda: len(load_dataset(d, split="train[:5]")))
t("local dir, streaming, .take(5)", lambda: len(list(load_dataset(d, split="train", streaming=True).take(5))))
t("local dir, streaming, .skip(2).take(3)", lambda: [r["id"] for r in load_dataset(d, split="train", streaming=True).skip(2).take(3)])
# generic builders reach the filesystem
jf = os.path.join(d, "x.jsonl"); open(jf, "w").write('{"text":"leak"}\n')
t("builder 'json' with data_files (FS access)", lambda: list(load_dataset("json", data_files=jf, split="train", streaming=True)))
t("builder 'text' with data_files", lambda: list(load_dataset("text", data_files=jf, split="train", streaming=True)))
# remote code
t("trust_remote_code kwarg accepted?", lambda: len(list(load_dataset(d, split="train", streaming=True, trust_remote_code=False).take(1))))
print("load_dataset params:", [p for p in inspect.signature(load_dataset).parameters][:20])
# invalid repo-id style strings
t("nonexistent hub id offline", lambda: load_dataset("nonexistent-org/definitely-missing-ds-xyz", split="train", streaming=True))
# split name not present
t("missing split", lambda: list(load_dataset(d, split="validation", streaming=True)))
# features / columns
ds = load_dataset(d, split="train", streaming=True)
print("features:", ds.features, "| n_shards:", ds.num_shards)
