"""
RAG 引擎 — 检索增强生成的核心
流程：用户问题 → 向量化 → 检索相关文档块 → 拼成 Prompt → LLM 生成回答
当无 LLM 时，自动切换为「深度检索模式」，将知识库内容以结构化方式直接呈现。
"""
from typing import Callable
from config import RETRIEVAL_TOP_K
from embedding.embedder import Embedder
from vectorstore.store import VectorStore
from memory.conversation import ConversationMemory

# 检测是否为检索模式的标记
_RETRIEVAL_MODE_MARKER = "<<RETRIEVAL_MODE>>"


class RAGEngine:
    """
    检索增强生成引擎。
    结合「检索」（从知识库找相关内容）和「生成」（LLM 根据内容回答问题）。
    当 LLM 不可用时，自动切换为深度检索模式，将知识库匹配内容结构化呈现。
    """

    def __init__(self, embedder: Embedder, vector_store: VectorStore,
                 llm_function: Callable, memory: ConversationMemory = None):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm_function
        self.memory = memory or ConversationMemory()
        self.top_k = RETRIEVAL_TOP_K

    def ask(self, question: str) -> dict:
        """
        处理用户问题，返回回答和结构化来源。
        返回: {"answer": str, "sources": [{"text": str, "score": float, "source": str}]}
        """
        # Step 1: 用对话历史改写问题（让检索更准）
        enhanced_question = self.memory.enhance_query(question)

        # Step 2: 问题 → 向量
        query_embedding = self.embedder.embed_query(enhanced_question)

        # Step 3: 混合检索（向量相似度 + 关键词匹配）
        docs = self.vector_store.search(query_embedding, self.top_k,
                                        query_text=question)

        # Step 4: 构造 Prompt
        prompt = self._build_prompt(question, docs)

        # Step 5: 调用 LLM 生成回答
        llm_answer = self.llm(prompt)

        # Step 6: 检测是否回退到检索模式（无 LLM 配置或 LLM 调用失败）
        if _RETRIEVAL_MODE_MARKER in llm_answer:
            answer = self._build_retrieval_answer(question, docs)
            # 去掉标记，防止暴露给用户
            answer = answer.replace(_RETRIEVAL_MODE_MARKER, "")
        else:
            answer = llm_answer

        # Step 7: 保存对话历史
        self.memory.add(question, answer)

        # 构建带分数的来源列表
        sources = []
        for d in docs:
            sources.append({
                "text": d["text"],
                "score": round(d["score"] * 100, 1),
                "vector_score": round(d.get("vector_score", d["score"]) * 100, 1),
                "keyword_score": round(d.get("keyword_score", 0) * 100, 1),
                "source": d.get("metadata", {}).get("source", "未知文档")
            })

        return {
            "answer": answer,
            "sources": sources
        }

    def _build_retrieval_answer(self, question: str, docs: list[dict]) -> str:
        """
        纯检索模式下，将知识库匹配内容以结构化方式呈现。
        展示混合评分（向量相似度 + 关键词匹配）的详细信息。
        """
        lines = []
        lines.append(f'【知识库检索结果】您的问题："{question}"')
        lines.append(f"共匹配到 {len(docs)} 个相关内容片段，按综合相关度从高到低排列：")
        lines.append("")

        for i, doc in enumerate(docs, 1):
            hybrid_pct = doc["score"] * 100
            vector_pct = doc.get("vector_score", doc["score"]) * 100
            kw_pct = doc.get("keyword_score", 0) * 100
            source = doc.get("metadata", {}).get("source", "未知文档")

            if hybrid_pct >= 80:
                level = "高度匹配"
                icon = ""
            elif hybrid_pct >= 60:
                level = "较好匹配"
                icon = ""
            elif hybrid_pct >= 40:
                level = "部分匹配"
                icon = ""
            else:
                level = "弱匹配"
                icon = ""

            lines.append("┌" + "─" * 58 + "┐")
            lines.append(f"│ 片段 {i}  ·  来源：{source}")
            lines.append(f"│ 综合相关度：{hybrid_pct:.0f}% ({level} {icon})  |  语义相似度：{vector_pct:.0f}%  |  关键词匹配：{kw_pct:.0f}%")
            lines.append("└" + "─" * 58 + "┘")
            lines.append("")
            lines.append(doc["text"].strip())
            lines.append("")

        lines.append("─" * 60)
        lines.append("")
        lines.append(" 提示：设置 LLM API Key 后，系统将基于上述内容自动生成 AI 回答。")
        lines.append(" 命令：set OPENAI_API_KEY=你的密钥")
        lines.append(" 支持：OpenAI / DeepSeek / 智谱 / 通义千问")

        return "\n".join(lines)

    def _build_prompt(self, question: str, docs: list[dict]) -> str:
        """
        构造发送给 LLM 的提示词。
        把检索到的文档块「塞」进 Prompt，让 LLM 基于这些内容回答。
        """
        context_parts = []
        for i, doc in enumerate(docs, 1):
            score_pct = doc["score"] * 100
            source = doc.get("metadata", {}).get("source", "未知文档")
            context_parts.append(
                f"━━━ [资料{i}] 来源:{source} | 相关度:{score_pct:.0f}% ━━━\n{doc['text']}"
            )
        context = "\n\n".join(context_parts)

        # 最近对话历史
        history_text = ""
        if self.memory.get_history():
            recent = self.memory.get_history()[-3:]
            history_text = "【对话历史】\n" + "\n".join(
                f"用户: {h['question']}\n助手: {h['answer']}"
                for h in recent
            )
            history_text += "\n\n"

        return f"""你是一个专业的知识库智能助手。你必须严格基于以下知识库资料回答问题。

{history_text}【知识库资料 — 以下是你唯一的信息来源】
{context}

【回答规则 — 必须严格遵守】
1. 认真阅读上述知识库资料，基于资料内容回答用户问题
2. 如果资料中有明确答案，请详细、完整地回答，可引用资料编号
3. 如果资料中完全没有相关信息，请回答：「抱歉，知识库中暂时没有找到关于这个问题的相关信息。建议您查阅官方文档或联系人工客服获取进一步帮助。」
4. 绝对禁止编造知识库资料中没有的信息，宁可说不知道也不要胡编
5. 回答时尽量引用资料原文，确保信息准确

【用户问题】
{question}

【助手回答】"""
