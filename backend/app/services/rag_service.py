import hashlib
import json
import logging
from pathlib import Path
from typing import Callable

try:
    import chromadb
except Exception:
    chromadb = None

try:
    from google import genai
except Exception:
    genai = None

LOGGER = logging.getLogger(__name__)


class GeminiEmbeddingProvider:
    def __init__(self, api_key: str, model: str = "gemini-embedding-001"):
        self.api_key = api_key
        self.model = model
        self.client = genai.Client(api_key=api_key) if api_key and genai is not None else None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.client is None:
            raise RuntimeError("Gemini embeddings are not configured.")
        vectors = []
        for text in texts:
            result = self.client.models.embed_content(model=self.model, contents=text)
            embedding = result.embeddings[0].values if result.embeddings else None
            if embedding is None:
                raise RuntimeError("Gemini returned no embedding.")
            vectors.append(list(embedding))
        return vectors


class HotelKnowledgeIndex:
    def __init__(
        self,
        knowledge_dir: Path,
        persist_dir: Path,
        embedding_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ):
        self.knowledge_dir = knowledge_dir
        self.persist_dir = persist_dir
        self.embedding_fn = embedding_fn
        self.documents: list[dict] = []
        self.collection = None
        self.semantic_retrieval_enabled = False
        self._query_cache: dict[tuple[str, int], list[dict]] = {}
        if chromadb is not None and embedding_fn is not None:
            try:
                client = chromadb.PersistentClient(path=str(persist_dir))
                self.collection = client.get_or_create_collection(
                    name="resortvoice_hotel_knowledge",
                    metadata={"hnsw:space": "cosine"},
                )
                self.semantic_retrieval_enabled = True
            except Exception as error:
                LOGGER.warning("Chroma initialization failed: error_category=%s", type(error).__name__)

    def rebuild(self) -> int:
        chunks = self._load_documents()
        self.documents = chunks
        if self.collection is not None and self.embedding_fn is not None:
            try:
                embeddings = self.embedding_fn([chunk["text"] for chunk in chunks])
                if len(embeddings) != len(chunks):
                    raise RuntimeError("Embedding provider returned an unexpected number of vectors.")
                self.collection.delete(ids=[chunk["id"] for chunk in chunks])
                self.collection.add(
                    ids=[chunk["id"] for chunk in chunks],
                    embeddings=embeddings,
                    documents=[chunk["text"] for chunk in chunks],
                    metadatas=[{"source": chunk["source"], "index": str(index)} for index, chunk in enumerate(chunks)],
                )
                LOGGER.info("Semantic hotel knowledge index rebuilt chunk_count=%d", len(chunks))
            except Exception as error:
                LOGGER.error("Semantic index rebuild failed: error_category=%s", type(error).__name__)
                self.semantic_retrieval_enabled = False
        return len(chunks)

    def _load_documents(self) -> list[dict]:
        chunks = []
        for path in sorted(self.knowledge_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".md", ".json"}:
                continue
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".md":
                sections = self._chunk_markdown(text)
            else:
                sections = self._chunk_json(path.name, json.loads(text))
            for index, section in enumerate(sections):
                if not section.strip():
                    continue
                chunks.append({
                    "id": hashlib.sha256(f"{path.name}:{index}".encode()).hexdigest(),
                    "text": section[:12000],
                    "source": path.name,
                })
        return chunks

    def ensure_index(self, rebuild: bool = False) -> int:
        if rebuild:
            return self.rebuild()
        self.documents = self._load_documents()
        if self.collection is not None:
            try:
                if self.collection.count() > 0:
                    return len(self.documents) or 0
            except Exception as error:
                LOGGER.warning("Chroma index check failed: error_category=%s", type(error).__name__)
        return self.rebuild()

    @staticmethod
    def _chunk_markdown(text: str) -> list[str]:
        chunks = []
        current = []
        for line in text.splitlines():
            if line.startswith("#") and current:
                chunks.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            chunks.append("\n".join(current).strip())
        return [chunk for chunk in chunks if len(chunk) >= 20]

    @staticmethod
    def _chunk_json(filename: str, value: dict) -> list[str]:
        return [
            f"{filename}: {key} - {json.dumps(item, ensure_ascii=False)}"
            for key, item in value.items()
        ]

    def retrieve(self, query: str, limit: int = 4) -> list[dict]:
        cache_key = (query.strip().lower(), limit)
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            return [dict(item) for item in cached]
        results: list[dict]
        if self.collection is not None and self.embedding_fn is not None and self.semantic_retrieval_enabled:
            try:
                query_embeddings = self.embedding_fn([query])
                result = self.collection.query(
                    query_embeddings=query_embeddings,
                    n_results=min(limit, max(1, len(self.documents))),
                )
                docs = result.get("documents", [[]])[0]
                metas = result.get("metadatas", [[]])[0]
                results = [
                    {"text": doc, "source": meta.get("source", "unknown")}
                    for doc, meta in zip(docs, metas)
                ]
            except Exception:
                results = []
        else:
            results = []
        if not results:
            query_terms = set(query.lower().split())
            scored = []
            for document in self.documents:
                terms = set(document["text"].lower().split())
                scored.append((len(query_terms & terms), document))
            scored.sort(key=lambda item: item[0], reverse=True)
            results = [{"text": d["text"], "source": d["source"]} for _, d in scored[:limit]]
        if len(self._query_cache) >= 128:
            self._query_cache.pop(next(iter(self._query_cache)))
        self._query_cache[cache_key] = [dict(item) for item in results]
        return [dict(item) for item in results]
