"""Rules for Chinese brokerage reports, adapted from AITEST."""

import re

MIN_PARAGRAPH_CHARS = 50

# Section headers (## xxx) containing any of these keywords are skipped entirely.
SKIP_SECTIONS = [
    "references",
    "acknowledgments",
    "appendix",
    "disclaimer",
    "参考文献",
    "致谢",
    "附录",
    "免责声明",
    "风险提示",
    "目录",  # 正文目录 / 内容目录 / 图表目录
    "证券研究报告",
    "深度报告",
    "相关研究报告",
    "相关研究",
    "相关报告",
    "评级说明",  # 投资评级说明 / 股票投资评级说明 / XX证券投资评级说明
    "评级定义",  # 投资评级定义
    "评级体系",  # 公司评级体系 / 行业评级体系 / 行业公司评级体系
    "评级标准",  # 投资评级的比较标准 / 投资建议的评级标准 / XX投资评级标准
    "评级声明",  # 投资评级声明
    "投资评级与说明",  # 投资评级与说明（"与"打断子串，不会误伤"盈利预测与投资评级"）
    "评级方法",  # 投资评级方法 / 股票评级方法
    "公司投资评级",  # 公司投资评级标准的说明子节（模板）
    "行业投资评级",  # 行业投资评级标准的说明子节（模板）
    "行业公司评级",  # 行业公司评级体系 / 行业公司评级标准
    "声明",  # 重要声明 / 法律声明 / 特别声明 / 一般声明 / 独立性声明
    "申明",  # 分析师申明 / 重要申明（同义异体字）
    "信息披露",
    "证券投资咨询业务",  # 证券投资咨询业务的说明 / 具备证券投资咨询业务资格的说明
    "局限性说明",  # 分析、估值方法的局限性说明
    "资料来源",  # 资料来源 / 主要资料来源
    "数据来源",  # 数据来源
    "附注",  # 附注 / 重要附注
    "封底",  # 封底说明
    "尾页",  # 尾页信息
    # -- research team --
    "分析师",  # 分析师 / 证券分析师 / 分析师声明 / 分析师承诺
    "研究所",  # 各券商研究所介绍 / 联系方式
    "研究员",
    "研究团队",  # 研究团队联系人 / 研究团队介绍
    "销售团队",  # 销售团队联系人 / 销售团队通讯录
    "分析师助理",  # 分析师助理（比裸"助理"更精确）
    "研究助理",  # 研究助理（比裸"助理"更精确）
    # -- sales team contacts --
    "销售经理",
    "公募组",  # 北京公募组 / 北京非公募组
    "机构销售",  # 机构销售负责人 / 机构销售团队联系人
    "研究服务",
    "销售通讯录",
    "联系我们",
    "地址",
    # -- other appendix --
    "图表索引",
    "股票数据",
    "附表",
]

# Heading keywords that trigger "forecast" content_type in the body phase.
FORECAST_SECTIONS = [
    "盈利预测",
    "投资建议",
    "估值",
    "盈利预测与估值",
    "盈利预测及投资建议",
    "投资评级",
    "业绩预测",
    "盈利展望",
    "盈利假设",
    "盈利测算",
    "财务预测",
    "核心假设",
    "未来展望",
]

# Per-line noise patterns (matched against stripped line text).
RE_FIGURE_CAPTION = re.compile(r"^(?:图表|图)\s*\d+[\s：:]+")
RE_TABLE_CAPTION = re.compile(r"^表\s*\d+[\s：:]+")

# Matches MinerU metadata tags that were erroneously formatted as headings,
# e.g. "## Table\_Bas eInfo …", "## HeadertTabl e_Discl ai mer …"
# Scanned within the first 30 chars after stripping heading markers.
# "t+abl" (with optional duplicated 't') catches OCR artifacts.
RE_HEADING_TABLE_META = re.compile(r"\[?t+abl\s*e?\s*[_\\]", re.IGNORECASE)

# Fallback chapter-heading pattern for when no explicit TOC heading is found.
# Matches headings like "一、公司概况", "1. 从财务角度看", "1.1 折旧",
# "(一) 基本分析", "(1) 行业概况" — used to auto-flip from "front" to "body"
# phase when the traditional "目录" keyword is absent.
RE_CHAPTER_HEADING = re.compile(
    r"^(?:"
    r"[一二三四五六七八九十]+[、，．.：:\s)）]"  # 一、二、三.
    r"|"
    r"\d+(?:\.\d+)*[\.、，\s)）]"  # 1. 1.1 2.
    r"|"
    r"[（(][一二三四五六七八九十\d]+[)）]"  # (一) (1)
    r")"
)

# If no TOC is found and a report's paragraphs never leave "front" phase,
# treat reports with more than this many paragraphs as having body content.
FRONT_MAX_PARAGRAPHS = 8

# ---------- PUA (Private Use Area) character stripping ----------
# PDFs with custom-encoded fonts (e.g. Wingdings, Symbol) can produce
# PUA codepoints (U+E000–U+F8FF).  MinerU faithfully preserves them,
# but they are decorative bullets / dingbats with no semantic value.
# Strip them globally so they don't pollute detection input text.
_RE_PUA_RANGE = re.compile("[-]")


def clean_pua(text: str) -> str:
    """Remove all PUA (Private Use Area) characters from *text*."""
    return _RE_PUA_RANGE.sub("", text)
