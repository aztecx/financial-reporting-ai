"""Reading and pre-processing Chinese annual-report text files."""
import re

ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312")

# Section keywords (as they appear in headings of Chinese annual reports).
SECTION_KEYWORDS = ["董事会报告", "管理层讨论与分析", "审计报告", "重要事项", "财务报表"]

# Other major headings, used to detect where a section ends.
_HEADING_RE = re.compile(
    r"^[ \t\u3000]*(第[一二三四五六七八九十百]+[节章]|[一二三四五六七八九十]+、)[ \t\u3000]*\S.{0,40}$",
    re.M,
)


def decode_bytes(raw: bytes):
    """Decode bytes trying utf-8, gb18030, gbk, gb2312. Returns (text, encoding)."""
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc.replace("-sig", "")
        except UnicodeDecodeError:
            continue
    return raw.decode("gb18030", errors="replace"), "gb18030 (with replacements)"


def read_text_file(path):
    with open(path, "rb") as f:
        return decode_bytes(f.read())


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[... 文本已截断 / truncated ...]"


def extract_financial_sections(text: str, max_chars: int = 30000):
    """Pull out the key sections of an annual report.

    Each keyword is located at the start of a line (headings); the section runs
    until the next major heading of a *different* kind or a size cap. If nothing is
    found, falls back to the head + tail of the document. The result is capped
    at max_chars, with the budget split evenly across the sections found.
    """
    starts = []
    for kw in SECTION_KEYWORDS:
        pat = re.compile(r"^[ \t\u3000]*(?:第[一二三四五六七八九十百]+[节章][ \t\u3000]*|[一二三四五六七八九十]+、[ \t\u3000]*)?" + kw + r"[^\n]{0,20}$", re.M)
        matches = list(pat.finditer(text))
        if not matches:
            continue
        # A table of contents also matches; the real section is usually the one
        # followed by the most text before the next heading -> pick the longest.
        best = None
        best_len = -1
        for m in matches:
            nxt = _HEADING_RE.search(text, m.end())
            end = nxt.start() if nxt else len(text)
            if end - m.start() > best_len:
                best, best_len = m, end - m.start()
        starts.append((kw, best.start(), best.start() + best_len))

    if not starts:
        half = max_chars // 2
        if len(text) <= max_chars:
            return text, []
        return text[:half] + "\n\n[... 中间部分省略 ...]\n\n" + text[-half:], []

    budget = max_chars // len(starts)
    parts, found = [], []
    for kw, s, e in sorted(starts, key=lambda x: x[1]):
        chunk = text[s:e]
        if len(chunk) > budget:
            chunk = chunk[:budget] + "\n[... 本节已截断 ...]"
        parts.append(f"【{kw}】\n{chunk.strip()}")
        found.append(kw)
    # Always keep the cover/beginning (company name & stock code).
    head = text[:600].strip()
    result = f"【报告开头】\n{head}\n\n" + "\n\n".join(parts)
    return truncate_text(result, max_chars + 1000), found


def preprocess(text: str, mode: str, max_chars: int):
    """Returns (processed_text, info_message)."""
    if mode.startswith("Smart"):
        out, found = extract_financial_sections(text, max_chars)
        info = ("Sections found: " + ", ".join(found)) if found else "No section headings found; used beginning + end of the report."
        return out, info
    out = truncate_text(text, max_chars)
    return out, f"Full text, {len(out):,} of {len(text):,} characters used."
