"""Build the editable six-slide presentation deck from project measurements and the spoken script.

Key modules:
- Parse spoken paragraphs from `讲稿.md` into PowerPoint speaker notes (`slides`)
- Read quantitative metrics directly from `results/experiment.json` and `results/optimized/summary.json`
- Render structured rounded cards, tables, annotated disparity maps, border schematics, and rotating 3D GIF (`build`)
"""
import json
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
INK = "182B36"
TEAL = "006B67"
GRAY = "42545B"
PALE = "E6F2F0"
CARD = "F3F8F7"
BORDER = "C7DDD9"
RED = "B02230"
WHITE = "FFFFFF"


def slides():
    """Assemble layout items and speaker notes for all six slides."""
    script = (HERE / "讲稿.md").read_text(encoding="utf-8")
    notes = re.findall(r"^## Slide \d+[^\n]*\n+(.*?)(?=^## Slide |\Z)", script, re.M | re.S)
    if len(notes) != 6:
        raise ValueError("The script must contain six slide sections.")
    base = json.loads((RESULTS / "experiment.json").read_text())["means"]
    scores = json.loads((RESULTS / "optimized/summary.json").read_text())["means"]
    pages = []

    def page(section, title):
        pages.append({"notes": notes[len(pages)].strip(), "items": []})
        label(60, 32, 1120, 26, section.upper(), 16, TEAL, True)
        label(60, 68, 1162, 74, title, 43, INK, True)
        label(1201, 672, 40, 25, str(len(pages)), 15, GRAY)

    def label(x, y, w, h, value, size=24, color=INK, bold=False):
        pages[-1]["items"].append(dict(kind="text", box=[x, y, w, h], value=value, size=size, color=color, bold=bold))

    def card(x, y, w, h, fill=CARD, line=BORDER):
        pages[-1]["items"].append(dict(kind="card", box=[x, y, w, h], fill=fill, line=line))

    def table(x, y, widths, row_height, values, size=21, highlight_rows=()):
        pages[-1]["items"].append(dict(kind="table", box=[x, y, sum(widths), row_height * len(values)],
                                       widths=widths, values=values, size=size, highlight_rows=highlight_rows))

    def picture(x, y, w, h, name):
        with Image.open(RESULTS / name) as im:
            scale = min(w / im.width, h / im.height)
            pw, ph = im.width * scale, im.height * scale
        pages[-1]["items"].append(dict(kind="image", file=name, box=[x + (w - pw) / 2, y + (h - ph) / 2, pw, ph]))

    def arrow(x, y, w=36, h=18):
        pages[-1]["items"].append(dict(kind="arrow", box=[x, y, w, h]))

    # Slide 1: Overview & Hero Reconstruction
    page("Computer vision  /  Final project", "Which stereo matches are worth keeping?")
    picture(55, 156, 1170, 342, "optimized/Motorcycle_reconstruction.png")
    card(60, 514, 1160, 88, CARD, BORDER)
    label(82, 526, 1116, 36, "Goal: Filter wrong stereo matches without throwing away accurate 3D surface points.", 24, INK, True)
    label(82, 563, 1116, 30, "Motorcycle example  ·  318,902 metric colored points  ·  Foreground bike separates cleanly from background shelves", 19, TEAL, True)
    label(60, 624, 1160, 36,
          "Xiangyu You (1230006152 · Data & Evaluation)    Yanqing Zhao (1230004811 · 3D Vis & Slides)    Yutong Wu (1220017548 · Matching & Geometry)",
          17, GRAY, True)

    # Slide 2: Dataset and Protocol (Structured 3-Stage Cards)
    page("Dataset and protocol", "Twelve stereo pairs split into three strict roles")
    stages = [
        (60, "2", "1. Tuning", "Adirondack, Piano",
         "Select block window widths and reverse-check threshold τ.\nNo test scenes touched here."),
        (464, "4", "2. Initial diagnosis", "Motorcycle, Pipes,\nPlayroom, Recycle",
         "Benchmark BM, SGBM, and SGBM+LR.\nAudit rejected matches & border loss."),
        (868, "6", "3. Frozen confirmation", "ArtL, Jadeplant, Playtable,\nShelves, Teddy, Vintage",
         "Lock all parameters and verify generalization on six unseen scenes."),
    ]
    for x, count, role, names, job in stages:
        card(x, 168, 352, 405, CARD, BORDER)
        label(x + 24, 184, 200, 82, count, 64, TEAL, True)
        label(x + 24, 272, 304, 42, role, 28, INK, True)
        label(x + 24, 326, 304, 72, names, 21, INK)
        label(x + 24, 418, 304, 130, job, 20, GRAY)
    arrow(420, 355, 36, 20)
    arrow(824, 355, 36, 20)
    card(60, 600, 1160, 56, PALE, BORDER)
    label(82, 613, 1116, 32,
          "Middlebury Stereo v3 public benchmark   ·   Quarter resolution   ·   Subpixel PFM ground truth   ·   1 CPU thread",
          21, TEAL, True)

    # Slide 3: Method + Left-Border Geometry Diagram
    page("Method", "How a pixel becomes a 3D point")
    steps = [
        (60, "1. Estimate disparity",
         "Search along the same horizontal row.\nBM window: 15×15 px\nSGBM window: 3×3 px (3-way paths)"),
        (464, "2. Check reverse match",
         "Swap & mirror views to estimate d_{R}.\nx_{R} = round(x − d_{L})   |d_{L} − d_{R}(x_{R}, y)| ≤ τ\nOriginal τ = 1 px  →  Optimized τ = 0.5 px"),
        (868, "3. Triangulate 3D point",
         "Z = f_{x} B / (d + Δc)   (Δc = doffs)\nX = (x − c_{x})Z / f_{x},  Y = (y − c_{y})Z / f_{y}\nColor each 3D vertex from left RGB view"),
    ]
    for x, title, body in steps:
        card(x, 156, 352, 232, CARD, BORDER)
        label(x + 20, 170, 312, 42, title, 25, TEAL, True)
        label(x + 20, 220, 316, 155, body, 19.5, INK)
    arrow(420, 260, 36, 18)
    arrow(824, 260, 36, 18)
    card(60, 412, 1160, 248, WHITE, BORDER)
    picture(74, 420, 1132, 232, "optimized/border_geometry.png")

    # Slide 4: Baseline Results & Border Loss Diagnosis
    page("Baseline results  /  Four initial scenes", "The reverse check cuts error—but drops good matches")
    rows = [["Method", "MAE (px) ↓", "Bad-2 (%) ↓", "Coverage (%) ↑", "Good-2 (%) ↑", "Time (ms)"]]
    for name in ("BM", "SGBM", "SGBM+LR"):
        row = base["BM"] if name == "BM" else scores["original"][name]
        rows.append([name] + [f"{row[k]:.2f}" for k in ("mae", "bad2", "coverage", "good2")] + [f"{row['ms']:.1f}"])
    table(60, 154, [205, 185, 180, 215, 195, 180], 39, rows, size=20, highlight_rows=(3,))
    picture(76, 322, 1128, 256, "Motorcycle_baseline.png")
    card(60, 590, 1160, 74, CARD, BORDER)
    label(80, 598, 1120, 34,
          "Diagnosis on Motorcycle: 61% of rejected valid matches were already accurate (error ≤ 2 px).",
          23, TEAL, True)
    label(80, 632, 1120, 26,
          "Red box: unmatched left border strip (search lacks room).  Good-2 scores all reference pixels, so holes earn zero credit.",
          18, GRAY)

    # Slide 5: Optimization & Confirmation on Six Unseen Scenes
    page("Optimized matching  /  Confirmation", "Higher coverage and lower error on six unseen scenes")
    card(60, 156, 616, 178, CARD, BORDER)
    label(80, 168, 576, 34, "Three targeted upgrades (selected on 2 tuning scenes)", 22, TEAL, True)
    label(80, 208, 580, 118,
          "1. Pad left column by D + drop out-of-image matches (x − d_{L} < 0).\n"
          "2. Switch to 3-way SGBM aggregation + 50-px speckle filter.\n"
          "3. Tighten reverse consistency tolerance τ from 1.0 to 0.5 px.", 19.5, INK)
    rows = [["Group", "LR method", "MAE (px)", "Coverage", "Good-2", "Time"]]
    for group, tag in [("original", "Initial 4"), ("fresh", "New 6")]:
        for method, tag_method in [("SGBM+LR", "Original"), ("Selected+LR", "Optimized")]:
            r = scores[group][method]
            rows.append([tag, tag_method, f"{r['mae']:.2f}", f"{r['coverage']:.2f}%", f"{r['good2']:.2f}%", f"{r['ms']:.1f} ms"])
    table(60, 352, [96, 116, 98, 108, 104, 94], 43, rows, size=18, highlight_rows=(2, 4))

    card(696, 156, 524, 412, WHITE, BORDER)
    label(716, 168, 488, 36, "Motorcycle  ·  Left-border recovery", 23, TEAL, True)
    picture(710, 210, 496, 255, "optimized/Motorcycle_before_after.png")
    label(716, 474, 490, 84,
          "Red box (Original): dead gray border strip.\n"
          "Teal box (Optimized): true short-disparity points recovered (+11.8% coverage, −33% MAE on New 6).",
          18.5, GRAY)

    card(60, 586, 1160, 72, PALE, BORDER)
    label(80, 597, 1120, 52,
          "Fairness check (shared pixels kept by both): error fell in all 10 scenes (1.46 → 1.34 px on the 6 new scenes),\n"
          "proving the gain comes from better disparity estimates as well as higher pixel survival.",
          19, TEAL, True)

    # Slide 6: Practical Takeaways, Animated 3D Cloud & Team Division
    page("Takeaways, 3D demo and team", "Choosing a matcher & project division")
    card(60, 156, 372, 236, CARD, BORDER)
    label(80, 170, 336, 40, "Fast dense preview", 25, TEAL, True)
    label(80, 214, 336, 34, "Optimized single-pass SGBM", 20, INK, True)
    label(80, 256, 336, 120, "• 70.77% Good-2 (6 new scenes)\n• 45.6 ms per pair (1 CPU thread)\n• Depth MAE: 5.41 cm", 20, INK)

    card(452, 156, 372, 236, CARD, BORDER)
    label(472, 170, 336, 40, "3D surface measurement", 25, TEAL, True)
    label(472, 214, 336, 34, "Optimized reverse-checked LR", 20, INK, True)
    label(472, 256, 336, 120, "• Depth MAE cut to 3.43 cm (−37%)\n• 65.95% Good-2 · 73.01% coverage\n• 100.7 ms per pair", 20, INK)

    card(844, 156, 376, 236, WHITE, BORDER)
    picture(852, 162, 360, 196, "optimized/cloud_rotation.gif")
    label(856, 360, 352, 26, "Rotating 3D cloud · Motorcycle (318,902 pts)", 16.5, TEAL, True)

    members = [
        (60, "Xiangyu You (1230006152)", "Data pipeline, disjoint scene protocol, quantitative metrics & reproducibility audit"),
        (452, "Yanqing Zhao (1230004811)", "Metric depth maps, 3D point-cloud views, rotating demo & presentation slides"),
        (844, "Yutong Wu (1220017548)", "Dense stereo matchers, border-aware LR check, 3D triangulation & geometry tests"),
    ]
    for x, name, role in members:
        card(x, 414, 374, 196, CARD, BORDER)
        label(x + 20, 430, 336, 40, name, 21, INK, True)
        label(x + 20, 480, 336, 115, role, 19, GRAY)

    label(60, 636, 860, 34, "github.com/YouXiangyu/cv-must-final-project", 19, TEAL, True)
    pages[-1]["items"][-1]["url"] = "https://github.com/YouXiangyu/cv-must-final-project"
    label(930, 634, 290, 38, "Thank you  ·  Q & A", 23, TEAL, True)
    return pages


def build():
    """Render all six slides and speaker notes to `Stereo_Reconstruction.pptx`."""
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13 + 1 / 3), Inches(7.5)
    for page in slides():
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.notes_slide.notes_text_frame.text = page["notes"]
        for item in page["items"]:
            box = [Inches(n / 96) for n in item["box"]]
            kind = item["kind"]
            if kind == "image":
                slide.shapes.add_picture(str(RESULTS / item["file"]), *box)
            elif kind == "card":
                shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *box)
                shape.adjustments[0] = 0.04
                shape.fill.solid()
                shape.fill.fore_color.rgb = RGBColor.from_string(item["fill"])
                shape.line.color.rgb = RGBColor.from_string(item["line"])
                shape.line.width = Pt(1.1)
            elif kind == "arrow":
                arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, *box)
                arrow.fill.solid()
                arrow.fill.fore_color.rgb = RGBColor.from_string(TEAL)
                arrow.line.fill.background()
            elif kind == "table":
                values = item["values"]
                highlights = set(item.get("highlight_rows", ()))
                table = slide.shapes.add_table(len(values), len(values[0]), *box).table
                for col, width in zip(table.columns, item["widths"]):
                    col.width = Inches(width / 96)
                for i, row in enumerate(values):
                    for j, value in enumerate(row):
                        cell = table.cell(i, j)
                        cell.fill.solid()
                        bg = TEAL if i == 0 else ("D6ECE8" if i in highlights else (WHITE if i % 2 else PALE))
                        cell.fill.fore_color.rgb = RGBColor.from_string(bg)
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        cell.text = value
                        style(cell.text_frame, item["size"], WHITE if i == 0 else INK, i == 0 or i in highlights)
            else:
                frame = slide.shapes.add_textbox(*box).text_frame
                frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
                frame.word_wrap = True
                if "_{" in item["value"]:
                    paragraphs = item["value"].split("\n")
                    for p_idx, line_text in enumerate(paragraphs):
                        paragraph = frame.paragraphs[0] if p_idx == 0 else frame.add_paragraph()
                        for piece in re.split(r"(_\{[^}]+\})", line_text):
                            if piece:
                                run = paragraph.add_run()
                                if piece.startswith("_{"):
                                    run.text = piece[2:-1]
                                    run._r.get_or_add_rPr().set("baseline", "-25000")
                                else:
                                    run.text = piece
                else:
                    frame.text = item["value"]
                if "url" in item:
                    frame.paragraphs[0].runs[0].hyperlink.address = item["url"]
                style(frame, item["size"], item["color"], item["bold"])
    deck.save(HERE / "Stereo_Reconstruction.pptx")


def style(frame, size, color, bold):
    """Apply consistent Aptos typography across slide text frames and table cells."""
    for p in frame.paragraphs:
        p.font.name = "Aptos"
        p.font.size = Pt(size * .75)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color)


if __name__ == "__main__":
    build()
