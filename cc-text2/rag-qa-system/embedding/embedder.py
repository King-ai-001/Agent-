"""
向量嵌入器 — 把文本变成数学向量（一串数字）
BGE 模型为查询添加指令前缀以提升检索精度。
"""
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL


# BGE 系列模型需要对查询添加指令前缀
_BGE_MODELS = {"BAAI/bge-small-zh-v1.5", "BAAI/bge-base-zh-v1.5",
               "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"}
_BGE_QUERY_INSTRUCTION = "为这个句子生成表示："


class Embedder:
    """
    嵌入器封装。使用 sentence-transformers 本地运行，无需 API。
    首次使用会自动下载模型，之后缓存到本地。
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"Loading embedding model: {model_name} ...")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self._is_bge = model_name in _BGE_MODELS
        print(f"Model loaded. Embedding dimension: {self.dimension}"
              f"  {'(BGE query instruction enabled)' if self._is_bge else ''}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """将文档文本列表转换为向量列表（不添加指令前缀）"""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """将查询文本转换为向量（BGE 模型添加指令前缀）"""
        if self._is_bge:
            query = _BGE_QUERY_INSTRUCTION + query
        return self.model.encode(query, normalize_embeddings=True).tolist()
