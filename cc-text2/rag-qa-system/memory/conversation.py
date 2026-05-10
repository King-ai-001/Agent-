"""
多轮对话记忆 — 让客服能「记住」之前的对话上下文
"""
from config import MAX_HISTORY_LENGTH


class ConversationMemory:
    """
    管理对话历史。支持：
    - 记住最近的对话（滑动窗口）
    - 用历史改写当前问题（处理指代消除）
    """

    def __init__(self, max_length: int = MAX_HISTORY_LENGTH):
        self.history: list[dict] = []
        self.max_length = max_length

    def add(self, question: str, answer: str):
        """记录一轮对话"""
        self.history.append({"question": question, "answer": answer})
        # 只保留最近 N 轮，防止内存溢出
        if len(self.history) > self.max_length:
            self.history = self.history[-self.max_length:]

    def get_history(self) -> list[dict]:
        return self.history

    def enhance_query(self, current_question: str) -> str:
        """
        用对话历史增强当前问题。
        比如用户先问「苹果14的价格？」，再问「它的续航呢？」
        → 增强为「苹果14的续航呢？」（把「它」替换为「苹果14」）

        这里的实现是简化版：把最近几轮问答拼接到问题前面。
        """
        if not self.history:
            return current_question

        # 取最近2轮对话作为上下文
        recent = self.history[-2:]
        context_parts = []
        for h in recent:
            context_parts.append(f"Q: {h['question']}")
            context_parts.append(f"A: {h['answer']}")
        context = "\n".join(context_parts)

        return f"{context}\n当前问题: {current_question}"

    def clear(self):
        """清空对话历史"""
        self.history.clear()
