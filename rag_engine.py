"""智能客服 RAG 引擎：文档加载 → 切割 → 向量化存储 → 检索 → 增强提示词 → 回答。"""

import json
import os
import re
import urllib.request

import chromadb
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MODELS = os.path.join(BASE_DIR, "models", "bge-small-zh-v1.5")
SIBLING_MODELS = os.path.join(os.path.dirname(BASE_DIR), "models", "bge-small-zh-v1.5")
DEFAULT_MODEL = next(
    (path for path in (LOCAL_MODELS, SIBLING_MODELS) if os.path.isdir(path)),
    "BAAI/bge-small-zh-v1.5",
)


def split_text(text, chunk_size=200, chunk_overlap=40):
    """按字符窗口切割文本，优先在中文句末断开。"""
    if chunk_size <= chunk_overlap or chunk_overlap < 0:
        raise ValueError("chunk_size 必须大于 chunk_overlap，且 chunk_overlap 不能为负数")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            min_end = start + chunk_size // 2
            punctuation_end = max(text.rfind(mark, min_end, end) for mark in "。！？；")
            if punctuation_end >= min_end:
                end = punctuation_end + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - chunk_overlap
    return chunks


class RAGEngine:
    def __init__(
        self,
        kb_dir=None,
        persist_path=None,
        collection_name="customer_service_kb",
        model_name=DEFAULT_MODEL,
        chunk_size=200,
        chunk_overlap=40,
    ):
        self.kb_dir = kb_dir or os.path.join(BASE_DIR, "knowledge_base")
        self.persist_path = persist_path or os.path.join(BASE_DIR, "chroma_db")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=self.persist_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ---------- 文档加载与切割 ----------
    def load_documents(self):
        """读取知识库目录下所有 txt/md，按空行分段。"""
        documents = []
        if not os.path.isdir(self.kb_dir):
            raise FileNotFoundError(f"知识库目录不存在：{self.kb_dir}")

        for name in sorted(os.listdir(self.kb_dir)):
            path = os.path.join(self.kb_dir, name)
            if not os.path.isfile(path) or not name.lower().endswith((".txt", ".md")):
                continue
            with open(path, "r", encoding="utf-8") as f:
                blocks = [b.strip() for b in f.read().split("\n\n") if b.strip()]
            for block in blocks:
                documents.append(
                    (" ".join(line.strip() for line in block.splitlines()), name)
                )
        return documents

    def build_chunks(self):
        chunks, metadatas, ids = [], [], []
        for doc_index, (text, name) in enumerate(self.load_documents()):
            pieces = split_text(text, self.chunk_size, self.chunk_overlap)
            for chunk_index, piece in enumerate(pieces):
                chunks.append(piece)
                metadatas.append(
                    {
                        "source": name,
                        "type": "faq",
                        "doc_index": doc_index,
                        "chunk_index": chunk_index,
                        "chunk_count": len(pieces),
                    }
                )
                ids.append(f"doc_{doc_index}_chunk_{chunk_index}")
        return chunks, metadatas, ids

    def sync(self):
        """清空并重建向量库，返回入库文本块数量。"""
        chunks, metadatas, ids = self.build_chunks()
        existing = self.collection.get()["ids"]
        if existing:
            self.collection.delete(ids=existing)
        if chunks:
            embeddings = self.model.encode(
                chunks, normalize_embeddings=True, show_progress_bar=False
            ).tolist()
            self.collection.add(
                ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas
            )
        return len(chunks)

    # ---------- 向量检索 ----------
    def search(self, query, top_k=3):
        if self.collection.count() == 0:
            return []
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        result = self.collection.query(
            query_embeddings=query_vector,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for i in range(len(result["documents"][0])):
            hits.append(
                {
                    "id": result["ids"][0][i],
                    "text": result["documents"][0][i],
                    "distance": float(result["distances"][0][i]),
                    "metadata": result["metadatas"][0][i] or {},
                }
            )
        return hits

    # ---------- 增强提示词 ----------
    def build_prompt(self, query, hits):
        if hits:
            context = "\n\n".join(
                f"[资料{i}] 来源：{hit['metadata'].get('source', 'unknown')}\n{hit['text']}"
                for i, hit in enumerate(hits, 1)
            )
        else:
            context = "未检索到相关资料。"

        return f"""你是一个严谨的客服问答助手。请仅依据下面的资料回答用户问题，不要编造资料中没有的信息。
如果资料不足，请明确回答"根据现有资料无法确定"，并建议用户联系人工客服。
回答时引用对应的资料编号，例如[资料1]。

资料：
{context}

用户问题：{query}

回答："""

    def _call_llm(self, prompt):
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            return None
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = json.dumps(
            {
                "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _extract_answer(text):
        match = re.search(r"A[:：]\s*(.+)", text)
        return match.group(1).strip() if match else text

    def answer(self, query, top_k=3):
        hits = self.search(query, top_k)
        prompt = self.build_prompt(query, hits)

        llm_answer = self._call_llm(prompt)
        if llm_answer:
            return {"answer": llm_answer, "hits": hits, "prompt": prompt, "mode": "LLM 生成"}

        if not hits:
            return {
                "answer": "根据现有资料无法确定，建议您联系人工客服进一步确认。",
                "hits": [],
                "prompt": prompt,
                "mode": "检索无结果",
            }

        best = self._extract_answer(hits[0]["text"])
        related = "；".join(
            self._extract_answer(hit["text"])[:40] + "…" for hit in hits[1:]
        )
        answer = f"{best}"
        if related:
            answer += f"\n\n相关信息：{related}"
        answer += (
            f"\n\n参考依据：[资料1] {hits[0]['metadata'].get('source')} "
            f"（相似度 {1 - hits[0]['distance']:.2f}）等 {len(hits)} 条知识库内容"
        )
        return {"answer": answer, "hits": hits, "prompt": prompt, "mode": "检索拼接（未配置 LLM）"}

    # ---------- 数据展示 ----------
    def stats(self):
        return {
            "documents": len(self.load_documents()),
            "chunks": self.collection.count(),
            "model": os.path.basename(self.model_name) if os.path.isdir(self.model_name) else self.model_name,
            "dim": self.model.get_embedding_dimension(),
            "path": self.persist_path,
        }

    def embedding_records(self, limit=100):
        data = self.collection.get(limit=limit, include=["documents", "metadatas", "embeddings"])
        records = []
        for i, doc_id in enumerate(data["ids"]):
            embedding = data["embeddings"][i] if data["embeddings"] is not None else []
            records.append(
                {
                    "id": doc_id,
                    "document": data["documents"][i],
                    "metadata": data["metadatas"][i] or {},
                    "embedding_dim": len(embedding),
                    "embedding_preview": [round(float(v), 4) for v in embedding[:5]],
                }
            )
        return records
