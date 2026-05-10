"""
向量数据库 — 存储文档块及其向量，支持相似度检索
"""
import chromadb
from chromadb.config import Settings
from config import CHROMA_PERSIST_DIR


class VectorStore:
    """
    基于 ChromaDB 的向量存储。
    数据持久化到磁盘，重启不丢失。
    """

    def __init__(self, collection_name: str = "knowledge_base"):
        self.client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # 余弦相似度
        )

    def add_documents(self, ids: list[str], texts: list[str],
                      embeddings: list[list[float]],
                      metadata: list[dict] = None):
        """
        将文档块存入向量库。
        ids: 每个块的唯一ID
        texts: 原始文本
        embeddings: 对应的向量
        metadata: 附加信息（来源文件、页码等）
        """
        if metadata is None:
            metadata = [{} for _ in texts]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadata
        )

    def search(self, query_embedding: list[float], top_k: int = 4,
               query_text: str = None) -> list[dict]:
        """
        混合搜索：向量相似度 + 关键词匹配。
        先用向量搜索取更多候选，再按关键词权重重新排序。
        """
        # 向量搜索取 top_k * 3 候选（预留重排空间）
        fetch_k = min(top_k * 3, self.count())
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            include=["documents", "distances", "metadatas"]
        )

        documents = []
        for i in range(len(results["documents"][0])):
            vector_score = 1 - results["distances"][0][i]
            text = results["documents"][0][i]
            meta = results["metadatas"][0][i]

            # 关键词匹配分数
            keyword_score = 0.0
            if query_text:
                keyword_score = self._keyword_score(query_text, text)

            # 混合分数：40% 向量 + 60% 关键词（关键词权重更高以提高精确匹配能力）
            hybrid_score = 0.4 * vector_score + 0.6 * keyword_score

            documents.append({
                "text": text,
                "score": hybrid_score,
                "vector_score": vector_score,
                "keyword_score": keyword_score,
                "metadata": meta
            })

        # 按混合分数重新排序，取 top_k
        documents.sort(key=lambda d: d["score"], reverse=True)
        return documents[:top_k]

    def _keyword_score(self, query: str, document: str) -> float:
        """
        计算查询与文档的关键词重叠分数。
        使用混合分词：中文 2-gram + 英文/数字词 + 完整子串匹配。
        """
        import re

        def tokenize(text: str) -> set:
            text_lower = text.lower()
            tokens = set()

            # 英文/数字词
            for w in re.findall(r'[a-zA-Z0-9]+', text_lower):
                tokens.add(w)

            # 中文 2-gram：遍历相邻字符对（用 Unicode 范围判断）
            prev = None
            for ch in text_lower:
                if '一' <= ch <= '鿿':
                    if prev is not None:
                        tokens.add(prev + ch)
                    tokens.add(ch)
                    prev = ch
                else:
                    prev = None

            return tokens

        query_tokens = tokenize(query)
        if not query_tokens:
            return 0.0

        doc_tokens = tokenize(document)
        if not doc_tokens:
            return 0.0

        # 召回率：查询词中有多少比例在文档中出现
        # （比 Jaccard 更适合文档检索——不因文档大而惩罚）
        overlap = query_tokens & doc_tokens
        overlap_ratio = len(overlap) / len(query_tokens) if query_tokens else 0.0

        # 完整查询子串直接命中加分
        bonus = 0.0
        q_clean = query.lower().strip()
        if len(q_clean) >= 2 and q_clean in document.lower():
            bonus = 0.3

        return min(overlap_ratio + bonus, 1.0)

    def count(self) -> int:
        return self.collection.count()

    def clear(self):
        """清空知识库"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
