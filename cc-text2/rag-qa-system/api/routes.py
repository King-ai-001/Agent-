"""
FastAPI 路由 — Web API 端点
"""
import os
import uuid
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from config import RETRIEVAL_TOP_K

router = APIRouter()

# 全局实例（由 main.py 注入）
rag_engine = None
embedder = None
vector_store = None
llm_function = None


def setup_routes(engine, emb, vs, llm_fn):
    global rag_engine, embedder, vector_store, llm_function
    rag_engine = engine
    embedder = emb
    vector_store = vs
    llm_function = llm_fn


@router.get("/", response_class=HTMLResponse)
async def index():
    """返回 Web 聊天界面"""
    import os
    template_path = os.path.join(os.path.dirname(__file__),
                                 "..", "templates", "index.html")
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


@router.post("/api/chat")
async def chat(question: str = Form(None), json_data: dict = None):
    """
    聊天接口（支持表单和JSON两种方式）
    返回: {
        "answer": str,
        "sources": [{"text": str, "score": float, "source": str}],
        "mode": "retrieval" | "llm"
    }
    """
    if json_data and "question" in json_data:
        question = json_data["question"]

    if not question or not question.strip():
        return JSONResponse({"error": "问题不能为空"}, status_code=400)

    if rag_engine is None:
        return JSONResponse({"error": "知识库未初始化，请先上传文档"},
                            status_code=500)

    try:
        result = rag_engine.ask(question.strip())
        # 判断当前模式
        is_retrieval_mode = result["answer"].startswith("【知识库检索结果】")
        result["mode"] = "retrieval" if is_retrieval_mode else "llm"
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    上传文档接口。
    支持 .txt .pdf .docx 格式。
    流程：读取 → 分块 → 嵌入 → 存入向量库
    """
    from document.loader import load_document
    from document.splitter import split_text

    # 检查格式
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    if ext not in [".txt", ".pdf", ".docx"]:
        return JSONResponse(
            {"error": f"不支持的格式: {ext}，支持 .txt .pdf .docx"},
            status_code=400
        )

    # 保存文件
    upload_dir = os.path.join(os.path.dirname(__file__),
                              "..", "data", "documents")
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, filename)
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    # 处理文档
    try:
        # 1. 加载文本
        text = load_document(file_path)
        if not text or not text.strip():
            return JSONResponse({"error": "文档内容为空或无法解析"},
                                status_code=400)

        # 2. 分块
        chunks = split_text(text)
        if not chunks:
            return JSONResponse({"error": "文档分块失败"}, status_code=400)

        # 3. 生成嵌入向量
        chunk_ids = [f"{filename}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": filename, "chunk_index": i}
                     for i in range(len(chunks))]
        embeddings = embedder.embed(chunks)

        # 4. 存入向量库
        vector_store.add_documents(chunk_ids, chunks, embeddings, metadatas)

        return JSONResponse({
            "success": True,
            "filename": filename,
            "chunks": len(chunks),
            "total_documents": vector_store.count()
        })

    except Exception as e:
        return JSONResponse({"error": f"文档处理失败: {str(e)}"},
                            status_code=500)


@router.get("/api/stats")
async def get_stats():
    """获取知识库统计信息"""
    if vector_store is None:
        return JSONResponse({"document_count": 0})
    return JSONResponse({
        "document_count": vector_store.count(),
        "retrieval_top_k": RETRIEVAL_TOP_K
    })


@router.post("/api/clear")
async def clear_knowledge():
    """清空知识库和对话历史"""
    if vector_store:
        vector_store.clear()
    if rag_engine and rag_engine.memory:
        rag_engine.memory.clear()
    return JSONResponse({"success": True})


@router.post("/api/reset-conversation")
async def reset_conversation():
    """重置对话历史（保留知识库）"""
    if rag_engine and rag_engine.memory:
        rag_engine.memory.clear()
    return JSONResponse({"success": True})
