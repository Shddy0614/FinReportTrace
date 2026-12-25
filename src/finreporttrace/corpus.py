"""Convert Markdown into four traceable layers. No model imports at module load."""

import re
from . import rules as config


def _classify_line(stripped: str, in_table: bool) -> str:
    """Classify a single stripped line's type."""
    if in_table:
        return "table_html"
    if not stripped:
        return "empty"
    if stripped.startswith("<table"):
        return "table_html"

    # Pre-check: MinerU sometimes emits metadata lines as headings, e.g.
    #   ## Table\_Bas eInfo 投资评级 ...
    #   ## 资料来源
    #   # Table\_Disclaimer 分析师申明
    #   ## HeadertTabl e_Discl ai mer 免责声明   (OCR artifact)
    # Check the content *after* stripping heading markers so these are
    # classified as metadata / source_note, not as headings.
    #
    # We use a regex scan within the first 30 characters rather than
    # exact prefixes because MinerU sometimes garbles the text
    # (e.g. "HeaderTable" → "HeadertTabl").  The pattern looks for
    # "tabl" + optional "e" + optional whitespace + "_" or "\_".
    heading_content = stripped.lstrip("#").strip()
    heading_lower = heading_content.lower()
    if config.RE_HEADING_TABLE_META.search(heading_lower[:30]):
        return "metadata_tag"
    if heading_content.startswith("资料来源") or heading_content.startswith("数据来源"):
        return "source_note"

    if re.match(r"^#{1,6}\s+", stripped):
        return "heading"
    if stripped.startswith("!["):
        return "image_ref"
    if stripped.startswith("[Table_") or stripped.startswith("[TABLE_"):
        return "metadata_tag"
    if config.RE_FIGURE_CAPTION.match(stripped):
        return "figure_caption"
    if config.RE_TABLE_CAPTION.match(stripped):
        return "table_caption"
    if stripped.startswith("|") and stripped.endswith("|"):
        return "table_markdown"
    return "text"


def _split(text, count, budget):
    """Preserve the source string, including the tail of oversized paragraphs."""
    start = 0
    while start < len(text):
        lo, hi = start, min(len(text), start + budget)
        while hi < len(text) and count(text[start:hi]) <= budget:
            lo, hi = hi, min(len(text), start + 2 * (hi - start))
        if count(text[start:hi]) <= budget:
            lo = hi
        else:
            while lo + 1 < hi:
                mid = (hi + lo) // 2
                if count(text[start:mid]) <= budget:
                    lo = mid
                else:
                    hi = mid
        if lo <= start:
            raise ValueError("A character exceeds the unit budget")
        if lo < len(text):
            end = max(text.rfind(p, start, lo) for p in "。！？；")
            if end >= start + (lo - start) // 2 and count(text[start : end + 1]) <= budget:
                lo = end + 1
        yield start, lo
        start = lo


def _units(paragraphs, report_id, tokenizer, budget):
    def count(text):
        if tokenizer is None:
            return len(text)
        return len(tokenizer.encode(text, add_special_tokens=False))

    units = []
    spans = []
    buffer = ""

    def flush():
        nonlocal buffer, spans
        if not spans:
            return
        ids = list(dict.fromkeys(s["paragraph"] for s in spans))
        first = paragraphs[ids[0]]
        units.append(
            {
                "unit_id": f"{report_id}_u{len(units):04d}",
                "section": first["section"],
                "content_type": first["content_type"],
                "source_paragraph_ids": ids,
                "spans": spans,
                "text": buffer,
                "chars": len(buffer),
                "bert_tokens": count(buffer) if tokenizer is not None else None,
                "n_paragraphs": len(ids),
                "truncated": False,
                "unit_type": "merged" if len(ids) > 1 else "single_paragraph",
                "include_for_detection": int(first["content_type"] == "body"),
            }
        )
        buffer, spans = "", []

    previous = None
    for para in paragraphs:
        key = (para["section"], para["content_type"], para["section_id"])
        if key != previous:
            flush()
        previous = key
        for start, end in _split(para["text"], count, budget):
            piece = para["text"][start:end]
            if buffer and count(buffer + piece) > budget:
                flush()
            spans.append({"paragraph": para["idx"], "start": start, "end": end})
            buffer += piece
    flush()
    return units


def build_corpus(
    markdown: str,
    report_id: str,
    *,
    tokenizer=None,
    budget=510,
    min_chars=config.MIN_PARAGRAPH_CHARS,
    replacements=None,
):
    """Build deterministic, zero-based line, paragraph and unit references."""
    if budget < 1 or min_chars < 1:
        raise ValueError("budget and min_chars must be positive")
    lines = markdown.lstrip("\ufeff").splitlines()
    section_id = -1
    # ── Accumulators ──
    raw_md_lines: list[dict] = []
    clean_lines: list[dict] = []
    paragraphs: list[dict] = []

    current_section = ""
    in_skip_zone = False
    skip_level = None
    skip_title = ""
    in_table = False
    content_phase = "front"  # "front" until first non-TOC heading after TOC
    toc_seen = False  # set True when a TOC heading is encountered
    forecast_heading_level: int | None = None  # heading level that entered forecast phase
    buf_lines: list[tuple[int, str]] = []  # (line_id, text) for paragraph assembly

    def _flush_paragraph() -> None:
        nonlocal buf_lines
        if buf_lines:
            line_ids = [lid for lid, _ in buf_lines]
            text = "".join(t for _, t in buf_lines).strip()
            if len(text) < min_chars:
                for lid in line_ids:
                    clean_lines[lid].update(include_for_detection=0, exclude_reason="short_paragraph")
            else:
                paragraphs.append(
                    {
                        "idx": len(paragraphs),
                        "section_id": section_id,
                        "text": text,
                        "section": current_section,
                        "chars": len(text),
                        "content_type": content_phase,
                        "source_line_ids": line_ids,
                    }
                )
            buf_lines = []

    # ── Single pass over all lines ──
    for line_id, raw_text in enumerate(lines):
        stripped = config.clean_pua(raw_text.strip())
        line_type = _classify_line(stripped, in_table)

        # --- Update state & decide detection eligibility ---
        include: int
        reason: str | None

        if line_type == "table_html":
            _flush_paragraph()
            include = 0
            reason = "table_html"
            if stripped.startswith("<table") and "</table>" not in stripped:
                in_table = True
            elif in_table and "</table>" in stripped:
                in_table = False

        elif line_type == "empty":
            _flush_paragraph()
            include = 0
            reason = "empty_line"

        elif line_type == "heading":
            _flush_paragraph()
            include = 0
            reason = "heading"
            heading_level = len(stripped) - len(stripped.lstrip("#"))
            section_id = line_id
            current_section = stripped.lstrip("#").strip()
            if skip_level is not None and (
                heading_level <= skip_level
                or "目录" in skip_title.replace(" ", "")
            ):
                skip_level = None
            skip = any(kw in current_section.lower() for kw in config.SKIP_SECTIONS)
            skip = skip or "目录" in current_section.replace(" ", "")
            if heading_level == 1 and (
                "深度报告" in current_section or "证券研究报告" in current_section
            ):
                skip = False
            if skip_level is None and skip:
                skip_level = heading_level
                skip_title = current_section
            in_skip_zone = skip_level is not None
            # TOC-based phase flip: everything before the TOC is "front",
            # everything after the last TOC heading is "body".
            if "目录" in current_section.replace(" ", ""):
                toc_seen = True
            elif toc_seen and content_phase == "front" and not in_skip_zone:
                content_phase = "body"
            elif not toc_seen and content_phase == "front":
                # Fallback: no TOC heading found — detect the first
                # content-chapter heading by pattern (e.g. "一、", "1.",
                # "(一)") and treat it as the front→body boundary.
                if config.RE_CHAPTER_HEADING.match(current_section):
                    content_phase = "body"

            # Forecast phase tracking (only active in body/forecast phases)
            if content_phase in ("body", "forecast") and not in_skip_zone:
                is_forecast = any(kw in current_section for kw in config.FORECAST_SECTIONS)
                if content_phase == "body":
                    if is_forecast:
                        content_phase = "forecast"
                        forecast_heading_level = heading_level
                else:  # content_phase == "forecast"
                    if heading_level > forecast_heading_level:
                        pass  # sub-section, stay in forecast
                    elif is_forecast:
                        forecast_heading_level = heading_level
                    else:
                        content_phase = "body"
                        forecast_heading_level = None

        elif line_type in (
            "table_markdown",
            "image_ref",
            "metadata_tag",
            "source_note",
            "figure_caption",
            "table_caption",
        ):
            _flush_paragraph()
            include = 0
            reason = line_type

        elif line_type == "text":
            if in_skip_zone:
                include = 0
                reason = "skip_section"
            else:
                include = 1
                reason = None
                buf_lines.append((line_id, stripped))

        else:
            include = 0
            reason = "unknown"

        # --- Record both layers ---
        raw_md_lines.append(
            {
                "line_id": line_id,
                "raw_text": raw_text.rstrip("\n"),
                "line_type": line_type,
                "section": current_section,
            }
        )

        clean_lines.append(
            {
                "line_id": line_id,
                "text": stripped,
                "section": current_section,
                "include_for_detection": include,
                "exclude_reason": reason,
            }
        )

    _flush_paragraph()

    # ── Post-pass: reports without TOC or chapter headings ──
    # If the phase never left "front" but the report has substantial
    # content, retroactively mark the latter paragraphs as body / forecast.
    if content_phase == "front" and not toc_seen and len(paragraphs) > config.FRONT_MAX_PARAGRAPHS:
        # First ~1/4 treated as front matter, rest as body.
        # Also apply forecast keyword detection on the switched paragraphs.
        split = max(1, len(paragraphs) // 4)
        for p in paragraphs[split:]:
            if p["content_type"] == "front":
                is_forecast = any(kw in p["text"][:200] for kw in config.FORECAST_SECTIONS)
                p["content_type"] = "forecast" if is_forecast else "body"

    if replacements:
        terms = sorted({x for x in replacements if x}, key=len, reverse=True)
        if terms:
            pattern = re.compile("|".join(map(re.escape, terms)))
            for para in paragraphs:
                para["text"] = pattern.sub("公司A", para["text"])
                para["chars"] = len(para["text"])

    units = _units(paragraphs, report_id, tokenizer, budget)
    return {
        "schema": 1,
        "report_id": report_id,
        "settings": {
            "counter": "bert" if tokenizer is not None else "characters",
            "budget": budget,
            "min_chars": min_chars,
            "mask_paragraphs": bool(replacements),
        },
        "layers": {
            "raw_md_lines": raw_md_lines,
            "clean_lines": clean_lines,
            "paragraphs": paragraphs,
            "detection_units": units,
        },
        "stats": {
            "n_raw_lines": len(raw_md_lines),
            "n_clean_lines": len(clean_lines),
            "n_paragraphs": len(paragraphs),
            "n_detection_units": len(units),
            "n_detection_units_merged": sum(u["n_paragraphs"] > 1 for u in units),
            "n_body": sum(u["content_type"] == "body" for u in units),
        },
    }
