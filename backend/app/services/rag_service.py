import hashlib
import json
from pathlib import Path

try:
    import chromadb
except Exception:
    chromadb = None


class HotelKnowledgeIndex:
    def __init__(self, knowledge_dir: Path, persist_dir: Path):
        self.knowledge_dir = knowledge_dir
        self.persist_dir = persist_dir
        self.documents: list[dict] = []
        self.collection = None

    def rebuild(self) -> int:
        chunks = []
        for path in sorted(self.knowledge_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".md", ".json"}:
                continue
            text = path.read_text(encoding="utf-8")
            sections = [text] if path.suffix == ".md" else [
                json.dumps(json.loads(text), ensure_ascii=False, indent=2)
            ]
            for index, section in enumerate(sections):
                if not section.strip():
                    continue
                chunks.append({
                    "id": hashlib.sha256(f"{path.name}:{index}".encode()).hexdigest(),
                    "text": section[:12000],
                    "source": path.name,
                })
        self.documents = chunks
        if self.collection is not None:
            self.collection.delete(ids=[chunk["id"] for chunk in chunks])
            self.collection.add(
                ids=[chunk["id"] for chunk in chunks],
                documents=[chunk["text"] for chunk in chunks],
                metadatas=[{"source": chunk["source"]} for chunk in chunks],
            )
        return len(chunks)

    def retrieve(self, query: str, limit: int = 4) -> list[dict]:
        if self.collection is not None:
            try:
                result = self.collection.query(
                    query_texts=[query],
                    n_results=min(limit, max(1, len(self.documents))),
                )
                docs = result.get("documents", [[]])[0]
                metas = result.get("metadatas", [[]])[0]
                return [
                    {"text": doc, "source": meta.get("source", "unknown")}
                    for doc, meta in zip(docs, metas)
                ]
            except Exception:
                pass
        query_terms = set(query.lower().split())
        scored = []
        for document in self.documents:
            terms = set(document["text"].lower().split())
            scored.append((len(query_terms & terms), document))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [{"text": d["text"], "source": d["source"]} for _, d in scored[:limit]]
