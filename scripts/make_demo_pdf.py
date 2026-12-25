"""Regenerate the synthetic one-page PDF from examples/demo.md (requires reportlab)."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
blocks = (ROOT / "examples/demo.md").read_text(encoding="utf-8").split("\n\n")
pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
c = Canvas(str(ROOT / "examples/demo.pdf"), pagesize=(595, 842), invariant=True)
c.setTitle("FinReportTrace | Synthetic research note")
navy, teal, muted = "#132F46", "#087568", "#516572"


def label(x, y, text, size, color=navy, font="STSong-Light"):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, 842 - y, text)


def para(y, text, size=11):
    line = ""
    for char in text.strip():
        if pdfmetrics.stringWidth(line + char, "STSong-Light", size) > 482 and char not in "。，、":
            label(48, y, line, size)
            line = ""
            y += 18
        line += char
    label(48, y, line, size)
    return y + 18


label(48, 44, "FinReportTrace", 14, teal, "Helvetica-Bold")
label(396, 44, "虚构样本    /    制造业    /    半年观察", 10, muted)
c.setStrokeColor(HexColor(teal))
c.line(48, 786, 547, 786)
label(48, 96, blocks[0].lstrip("# "), 25)
y = para(125, blocks[1]) + 16
for block in blocks[2:]:
    if block.startswith("##"):
        label(48, y + 6, block[3:], 15, teal)
        y += 30
    elif block.startswith("表1"):
        c.setFillColor(HexColor("#EDF5F4"))
        c.rect(48, 842 - y - 23, 499, 35, stroke=0, fill=1)
        label(58, y + 10, block, 11)
        label(370, y + 10, "交付周期", 11)
        label(498, y + 10, "15 天", 12, teal)
        y += 40
    elif block.startswith("<table"):
        continue
    elif block.startswith("资料来源"):
        label(48, y, block, 9, muted)
        y += 26
    else:
        y = para(y, block) + 12
assert y < 790
c.line(48, 56, 547, 56)
label(48, 806, "本页仅用于测试文档解析，所有公司及数据均为虚构。", 9, muted)
label(510, 806, "01 / 01", 9, muted, "Helvetica")
c.save()
