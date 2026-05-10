"""
智能客服/知识库问答系统 — FastAPI 入口
启动命令: python main.py
访问地址: http://localhost:8000
"""
import sys
import os

# HuggingFace 缓存目录（避免占用 C 盘空间）
os.environ.setdefault("HF_HOME", "d:/hf-cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "d:/hf-cache")
# 使用 HuggingFace 国内镜像加速模型下载（注释掉即用官方源）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 将 .venv 目录加入 Python 搜索路径
venv_path = os.path.join(os.path.dirname(__file__), ".venv")
if os.path.exists(venv_path):
    sys.path.insert(0, venv_path)

# 确保项目根目录在 sys.path 中（使其能导入 document, embedding 等模块）
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

# 懒初始化 — 首次使用时才加载（加快启动速度）
embedder = None
vector_store = None
rag_engine = None


def get_embedder():
    """懒加载嵌入模型（首次使用下载模型，约80MB）"""
    global embedder
    if embedder is None:
        from embedding.embedder import Embedder
        embedder = Embedder()
    return embedder


def get_vector_store():
    """懒加载向量数据库"""
    global vector_store
    if vector_store is None:
        from vectorstore.store import VectorStore
        vector_store = VectorStore()
    return vector_store


def create_llm_function():
    """
    创建 LLM 调用函数。
    支持 OpenAI 及兼容 API（DeepSeek、智谱、通义千问等）。
    设置环境变量 OPENAI_API_KEY 和 OPENAI_BASE_URL 即可。
    如果没有配置 API Key，自动降级为「纯检索模式」。
    """
    if LLM_API_KEY == "your-api-key-here" or not LLM_API_KEY:
        print("  [WARNING] 未配置 LLM API Key，将使用深度检索模式")
        print("  设置方法: set OPENAI_API_KEY=your-key")
        print("  支持的API: OpenAI / DeepSeek / 智谱 / 通义千问 等")
        # 返回特殊标记，由 engine 检测后自动构建结构化检索答案
        return lambda prompt: "<<RETRIEVAL_MODE>>"

    try:
        from openai import OpenAI
        client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

        def call_llm(prompt: str) -> str:
            try:
                response = client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "你是一个专业的智能客服助手。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=1000
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                return f"[LLM调用失败: {e}]\n\n知识库中相关内容：\n请查看上方文档片段。"

        return call_llm
    except Exception as e:
        print(f"  [WARNING] LLM初始化失败: {e}")
        return lambda prompt: f"[检索模式] LLM初始化失败。以下是知识库中匹配到的相关内容。"


def get_rag_engine():
    """懒加载 RAG 引擎"""
    global rag_engine
    if rag_engine is None:
        from rag.engine import RAGEngine
        rag_engine = RAGEngine(
            embedder=get_embedder(),
            vector_store=get_vector_store(),
            llm_function=create_llm_function()
        )
    return rag_engine


# ===== 创建 FastAPI 应用 =====
app = FastAPI(
    title="智能客服 RAG 系统",
    description="基于检索增强生成（RAG）的智能知识库问答系统",
    version="1.0.0"
)

# 挂载静态文件目录
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# 注册 API 路由
from api.routes import router, setup_routes


@app.on_event("startup")
async def startup():
    """应用启动时初始化 RAG 引擎"""
    print("=" * 50)
    print("  智能客服 RAG 系统 启动中...")
    print("=" * 50)

    engine = get_rag_engine()
    setup_routes(
        engine,
        get_embedder(),
        get_vector_store(),
        create_llm_function()
    )
    print(f"  知识库文档数: {get_vector_store().count()}")
    print(f"  LLM 模型: {LLM_MODEL}")
    print(f"  访问地址: http://localhost:8000")
    print("=" * 50)


app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
