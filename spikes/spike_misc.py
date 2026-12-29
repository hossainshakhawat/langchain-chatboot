import inspect, importlib
def t(label, fn):
    try:
        print("OK  ", label, "->", fn())
    except Exception as e:
        print("FAIL", label, "->", type(e).__name__, str(e)[:200].replace("\n", " "))

t("init_chat_model import", lambda: importlib.import_module("langchain.chat_models").init_chat_model.__name__)
t("init_embeddings import", lambda: importlib.import_module("langchain.embeddings").init_embeddings.__name__)
t("fake chat models", lambda: [n for n in dir(importlib.import_module("langchain_core.language_models.fake_chat_models")) if "Fake" in n or "Generic" in n])
t("fake embeddings", lambda: [n for n in dir(importlib.import_module("langchain_core.embeddings.fake")) if "Fake" in n])
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from pydantic import BaseModel
class Out(BaseModel):
    ok: bool
t("FakeChat.with_structured_output", lambda: GenericFakeChatModel(messages=iter([])).with_structured_output(Out))

from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
sp = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20, add_start_index=True)
docs = sp.create_documents(["word " * 100], metadatas=[{"page": 3}])
print("recursive: n=", len(docs), "max len=", max(len(d.page_content) for d in docs), "meta0=", docs[0].metadata, "meta1=", docs[1].metadata)
t("overlap>=size raises", lambda: RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=10))
t("from_tiktoken_encoder (needs encoding download?)", lambda: len(RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=50, chunk_overlap=5).split_text("hello world " * 100)))
md = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "Header 1"), ("##", "Header 2")])
r = md.split_text("# A\ntext a\n## B\ntext b")
print("markdown:", [(d.page_content, d.metadata) for d in r])
t("MarkdownHeaderTextSplitter signature", lambda: str(inspect.signature(MarkdownHeaderTextSplitter.__init__)))

# callbacks: do handler exceptions propagate?
from langchain_core.callbacks import BaseCallbackHandler
class H(BaseCallbackHandler):
    raise_error = False
    def on_llm_end(self, response, **kw):
        raise RuntimeError("budget")
class H2(H):
    raise_error = True
from langchain_core.language_models.fake_chat_models import FakeListChatModel
m = FakeListChatModel(responses=["hi"])
t("handler raise_error=False swallows", lambda: m.invoke("x", config={"callbacks": [H()]}).content)
m = FakeListChatModel(responses=["hi"])
t("handler raise_error=True propagates", lambda: m.invoke("x", config={"callbacks": [H2()]}).content)
t("usage_metadata attr on AIMessage", lambda: "usage_metadata" in importlib.import_module("langchain_core.messages").AIMessage.model_fields)

# pydantic-settings yaml
try:
    import yaml, tempfile, os
    from pydantic_settings import BaseSettings, SettingsConfigDict, YamlConfigSettingsSource, PydanticBaseSettingsSource
    p = os.path.join(tempfile.mkdtemp(), "c.yaml"); open(p, "w").write("agents:\n  n: 3\n")
    class Agents(BaseModel):
        n: int = 1
    class Cfg(BaseSettings):
        model_config = SettingsConfigDict(env_prefix="RAG_", env_nested_delimiter="__", yaml_file=p, extra="forbid")
        agents: Agents = Agents()
        @classmethod
        def settings_customise_sources(cls, s, init_settings, env_settings, dotenv_settings, file_secret_settings):
            return (init_settings, env_settings, YamlConfigSettingsSource(s))
    print("yaml only:", Cfg().agents.n)
    os.environ["RAG_AGENTS__N"] = "8"
    print("env over yaml:", Cfg().agents.n)
except Exception as e:
    print("FAIL pydantic-settings yaml:", type(e).__name__, e)

# httpx
import httpx
t("httpx version", lambda: httpx.__version__)
t("httpx trust_env param", lambda: httpx.AsyncClient(trust_env=False).trust_env)
t("httpx sni_hostname extension supported (docs: request extensions)", lambda: httpx.Request("GET", "https://1.2.3.4/", headers={"Host": "example.com"}, extensions={"sni_hostname": "example.com"}).extensions)
