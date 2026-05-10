"""
文本分块器 — 按章节标题切分，确保每个块主题聚焦。
核心思路：文档的「## 标题」自然划分了主题边界，以此为最小单位组块。
"""
import re
from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str, chunk_size: int = CHUNK_SIZE,
               chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    按章节边界分块：
    1. 先在 ## 或 === 边界处拆成"节"
    2. 短的节合并到相邻节，直到接近 chunk_size
    3. 长节按段落边界细分
    """
    if len(text) <= chunk_size:
        return [text]

    # Step 1: 按章节边界拆分
    sections = _split_by_sections(text)
    if not sections:
        return [text]

    # Step 2: 组装块（合并短节，拆分长节）
    # 过滤掉纯 header/title 块（没有实际内容的）
    content_sections = []
    for sec in sections:
        # 去掉标题和分隔线后还有实际内容吗
        body = re.sub(r'^[=\-]+$', '', sec, flags=re.MULTILINE)
        body = re.sub(r'^##.*$', '', body, flags=re.MULTILINE)
        body = body.strip()
        if len(body) >= 20:
            content_sections.append(sec)

    if not content_sections:
        return [text]

    chunks = []
    buf = ""

    for sec in content_sections:
        # 短节（低于 chunk_size 的 30%）：拼入缓冲区
        if len(sec) < chunk_size * 0.3:
            if buf:
                buf += "\n\n" + sec
            else:
                buf = sec
            if len(buf) >= chunk_size * 0.7:
                chunks.append(buf)
                buf = ""
            continue

        if buf:
            chunks.append(buf)
            buf = ""

        if len(sec) <= chunk_size:
            chunks.append(sec)
        else:
            chunks.extend(_split_long_section(sec, chunk_size, chunk_overlap))

    if buf:
        if chunks and len(buf) < 150:
            chunks[-1] += "\n\n" + buf
        else:
            chunks.append(buf)

    return chunks


def _split_by_sections(text: str) -> list[str]:
    """在 ## 标题和 === 分隔线处拆分，同时保留标题与其内容在一起"""
    lines = text.split("\n")
    sections = []
    current = ""

    for line in lines:
        stripped = line.strip()
        # 遇到 ## 标题行：新节开始
        if stripped.startswith("## "):
            if current.strip():
                sections.append(current.strip())
            current = line
        # 遇到 === 分隔线：如果后面跟着标题，新节开始
        elif stripped.startswith("===") and not current.strip():
            current = line
        else:
            if current:
                current += "\n" + line
            else:
                current = line

    if current.strip():
        sections.append(current.strip())

    return sections


def _split_long_section(text: str, chunk_size: int, overlap: int) -> list[str]:
    """拆分超长节：优先在段落边界/句号处切"""
    # 先按空行拆段落
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) + 2 <= chunk_size:
            current = current + "\n\n" + para if current else para
        else:
            if current:
                chunks.append(current)
            # 单个段落超长，在句号处切
            if len(para) > chunk_size:
                chunks.extend(_split_long_paragraph(para, chunk_size, overlap))
                current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks if chunks else [text]


def _split_long_paragraph(text: str, chunk_size: int, overlap: int) -> list[str]:
    """单个超长段落：在句号/分号处切"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break

        segment = text[start:end]
        # 从后往前找最佳切点
        cut = -1
        for ch_seq in ["。", "？", "！", "；", "，", "\n", ".", "?", "!"]:
            pos = segment.rfind(ch_seq, len(segment) // 3)
            if pos > 0:
                cut = pos + len(ch_seq)
                break
        if cut < 0:
            cut = len(segment)

        chunks.append(text[start:start + cut])
        start += cut - overlap

    return chunks
