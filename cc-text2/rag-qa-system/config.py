"""
全局配置 — 智能客服/知识库 RAG 系统
所有配置项集中管理，通过环境变量覆盖
"""
import os

# ===== LLM 配置 =====
# 使用 OpenAI API（也可用兼容的 API，如 DeepSeek、智谱等）
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")

# ===== 嵌入模型配置 =====
# 使用本地 sentence-transformers 模型，免费、无需 API
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"  # 512维，中文优化，效果好
# 备选：all-MiniLM-L6-v2（英文为主，速度快但中文效果一般）
# 备选：paraphrase-multilingual-MiniLM-L12-v2（多语言，470MB）

# ===== 向量数据库配置 =====
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "data", "chroma_db")

# ===== 文档分块配置 =====
CHUNK_SIZE = 1200       # 软上限，优先在章节边界切分（确保主题聚焦）
CHUNK_OVERLAP = 80      # 上下文重叠量（仅在强制切分长段落时使用）

# ===== 检索配置 =====
RETRIEVAL_TOP_K = 5     # 每次检索返回最相关的5个文档块

# ===== 对话记忆配置 =====
MAX_HISTORY_LENGTH = 6  # 保留最近6轮对话
