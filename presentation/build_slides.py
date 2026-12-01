"""Build the editable six-slide deck from project measurements and the spoken script."""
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
WHITE = "FFFFFF"


def slides():
    script = (HERE / "讲稿.md").read_text(encoding="utf-8")
    notes = re.findall(r"^## Slide \d+[^\n]*\n+(.*?)(?=^## Slide |\Z)", script, re.M | re.S)
    if len(notes) != 6:
        raise ValueError("The script must contain six slide sections.")
    base = json.loads((RESULTS / "experiment.json").read_text())["means"]
    scores = json.loads((RESULTS / "optimized/summary.json").read_text())["means"]
    pages = []

    def page(section, title):
        pages.append({"notes": notes[len(pages)].strip(), "items": []})
        label(62, 35, 1120, 26, section.upper(), 17, TEAL, True)
        label(60, 81, 1162, 86, title, 46, INK, True)
        label(1201, 665, 40, 27, str(len(pages)), 16, GRAY)

    def label(x, y, w, h, value, size=24, color=INK, bold=False):
        pages[-1]["items"].append(dict(kind="text", box=[x,y,w,h], value=value, size=size, color=color, bold=bold))

    def table(x, y, widths, row_height, values, size=22):
        pages[-1]["items"].append(dict(kind="table", box=[x,y,sum(widths),row_height*len(values)],
                                       widths=widths, values=values, size=size))

    def picture(x, y, w, h, name):
        with Image.open(RESULTS / name) as im:
            scale = min(w / im.width, h / im.height)
            pw, ph = im.width * scale, im.height * scale
        pages[-1]["items"].append(dict(kind="image", file=name, box=[x+(w-pw)/2,y+(h-ph)/2,pw,ph]))

    def arrow(x, y):
        pages[-1]["items"].append(dict(kind="arrow", box=[x,y,45,20]))

    page("Computer vision  /  Final project", "Which stereo matches are worth keeping?")
    picture(50,157,716,468,"optimized/cloud.png")
    label(87,635,650,34,"Motorcycle  /  Optimized reconstruction, 318,902 points",18,GRAY)
    label(790,205,410,75,"Stereo reconstruction on Middlebury",31,TEAL,True)
    label(790,305,414,100,"We measure how a reverse check changes depth accuracy and surface coverage.",27)
    label(790,464,425,145,"Xiangyu You   (1230006152)\nYanqing Zhao   (1230004811)\nYutong Wu   (1220017548)",22)

    page("Dataset and protocol", "Twelve stereo pairs, three different roles")
    for x,count,role,names,job in [
        (62,"2","Tuning","Adirondack, Piano","Choose the window size and reverse-check threshold."),
        (467,"4","Initial evaluation","Motorcycle, Pipes,\nPlayroom, Recycle","Score the baseline and inspect rejected matches."),
        (869,"6","Confirmation","ArtL, Jadeplant, Playtable,\nShelves, Teddy, Vintage","Evaluate the frozen settings on six further scenes.")]:
        label(x,185,330,88,count,68,TEAL,True)
        label(x,275,345,43,role,32,INK,True)
        label(x,349,350,84,names,22)
        label(x,457,347,97,job,23,GRAY)
    label(62,605,1140,45,"Middlebury v3 public training pairs   /   Quarter resolution   /   One CPU thread",22,TEAL,True)

    page("Method", "How a pixel becomes a 3D point")
    for x,title,body in [
        (62,"Estimate disparity","Search the same row in the other view.\nBM window 15 px\nSGBM window 3 px"),
        (466,"Check the reverse match","Swap and mirror the views. Keep a match when both disparities agree within the tolerance."),
        (873,"Recover depth","Use calibration for position in metres and the left image for point color.")]:
        label(x,202,347,76,title,29,TEAL,True)
        label(x,290,338,190,body,24)
    arrow(400,218)
    arrow(807,218)
    label(62,437,655,47,"x_{R} = round(x − d_{L}(x, y))",28,INK,True)
    label(62,494,655,47,"e_{LR} = |d_{L}(x, y) − d_{R}(x_{R}, y)|",28,INK,True)
    label(62,555,665,90,"Keep valid in-bounds pairs with error ≤ τ.\nOriginal τ = 1 px, optimized τ = 0.5 px.",22,GRAY)
    label(771,437,443,47,"Z = f_{x} B / (d + Δc)",28,INK,True)
    label(771,502,455,44,"f_{x} = horizontal focal length (px)",22,GRAY)
    label(771,550,455,44,"B = camera baseline (m)",22,GRAY)
    label(771,598,465,50,"Δc = c_{x,R} − c_{x,L} (principal-point offset, px)",21,GRAY)

    page("Baseline results  /  Four initial scenes", "The reverse check also removes accurate matches")
    rows = [["Method","MAE (px)","Bad-2 (%)","Coverage (%)","Good-2 (%)","Time (ms)"]]
    for name in ("BM","SGBM","SGBM+LR"):
        row = base["BM"] if name == "BM" else scores["original"][name]
        rows.append([name] + [f"{row[k]:.2f}" for k in ("mae","bad2","coverage","good2")] + [f"{row['ms']:.1f}"])
    table(62,162,[207,184,175,218,193,175],40,rows)
    picture(80,334,1120,257,"Motorcycle_baseline.png")
    label(62,602,1150,42,"Motorcycle: 61% of rejected matches were already within 2 px of the reference.",26,TEAL,True)
    label(62,655,1130,35,"Red box: missing border strip. Gray pixels have no disparity. A hole earns no credit in Good-2.",19,GRAY)

    page("Optimized matching  /  Confirmation", "Higher coverage and lower error on six new scenes")
    label(62,170,635,39,"Changes to the matcher",26,TEAL,True)
    label(62,223,640,134,"Extend the border and reject out-of-image matches.\nSwitch to three-way SGBM with speckle filtering.\nTighten the reverse tolerance to 0.5 px.",23)
    rows = [["Group","LR method","MAE (px)","Coverage","Good-2","ms"]]
    for group,tag in [("original","Initial 4"),("fresh","New 6")]:
        for method,tag_method in [("SGBM+LR","Original"),("Selected+LR","Optimized")]:
            r = scores[group][method]
            rows.append([tag,tag_method,f"{r['mae']:.2f}",f"{r['coverage']:.2f}%",f"{r['good2']:.2f}%",f"{r['ms']:.1f}"])
    table(62,365,[92,118,106,115,110,80],43,rows,18)
    label(712,170,490,69,"Motorcycle · initial evaluation group",25,TEAL,True)
    picture(705,246,508,255,"optimized/Motorcycle_before_after.png")
    label(712,499,510,100,"Both maps use the same disparity scale. The optimized check recovers part of the missing border.",21,GRAY)
    label(62,618,1130,72,"On shared pixels, mean error fell in all 10 scenes. On the six new scenes it fell from 1.46 to 1.34 px.",22,TEAL,True)

    page("Takeaways and team", "Which matcher would we use?")
    label(62,169,510,58,"For a quick, dense preview",31,TEAL,True)
    label(62,233,514,125,"Optimized single pass\n70.77% Good-2 in 45.6 ms\nRetained depth MAE: 5.41 cm",26)
    label(654,169,550,58,"For surface measurements",31,TEAL,True)
    label(654,233,550,125,"Optimized reverse check\n65.95% Good-2 in 100.7 ms\nRetained depth MAE: 3.43 cm",26)
    label(62,372,1120,51,"Both comparisons use the six confirmation scenes.",20,GRAY)
    for x,name,role in [(62,"Xiangyu You","Data preparation and quantitative evaluation"),(466,"Yanqing Zhao","Depth maps, point clouds, rotating demo and presentation materials"),(870,"Yutong Wu","Stereo matching, calibrated reconstruction and geometric checks")]:
        label(x,439,342,52,name,27,INK,True)
        label(x,494,339,119,role,23,GRAY)
    label(62,654,870,37,"github.com/YouXiangyu/cv-must-final-project",20,TEAL)
    pages[-1]["items"][-1]["url"] = "https://github.com/YouXiangyu/cv-must-final-project"
    label(940,652,242,44,"Thank you · Q&A",24,TEAL,True)
    return pages


def build():
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13+1/3), Inches(7.5)
    for page in slides():
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.notes_slide.notes_text_frame.text = page["notes"]
        for item in page["items"]:
            box = [Inches(n/96) for n in item["box"]]
            kind = item["kind"]
            if kind == "image":
                slide.shapes.add_picture(str(RESULTS/item["file"]), *box)
            elif kind == "arrow":
                arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, *box)
                arrow.fill.solid()
                arrow.fill.fore_color.rgb = RGBColor.from_string(TEAL)
                arrow.line.fill.background()
            elif kind == "table":
                values = item["values"]
                table = slide.shapes.add_table(len(values),len(values[0]),*box).table
                for col, width in zip(table.columns,item["widths"]):
                    col.width = Inches(width/96)
                for i,row in enumerate(values):
                    for j,value in enumerate(row):
                        cell = table.cell(i,j)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = RGBColor.from_string(TEAL if not i else WHITE if i%2 else PALE)
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        cell.text = value
                        style(cell.text_frame,item["size"],WHITE if not i else INK,i==0)
            else:
                frame = slide.shapes.add_textbox(*box).text_frame
                frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
                frame.word_wrap = True
                if "_{" in item["value"]:
                    paragraph = frame.paragraphs[0]
                    for piece in re.split(r"(_\{[^}]+\})", item["value"]):
                        if piece:
                            run = paragraph.add_run()
                            if piece.startswith("_{"):
                                run.text = piece[2:-1]
                                run._r.get_or_add_rPr().set("baseline", "-25000")
                            else:
                                run.text = piece
                else:
                    frame.text = item["value"]
                style(frame,item["size"],item["color"],item["bold"])
                if "url" in item:
                    frame.paragraphs[0].runs[0].hyperlink.address = item["url"]
    deck.save(HERE / "Stereo_Reconstruction.pptx")


def style(frame, size, color, bold):
    for p in frame.paragraphs:
        p.font.name = "Aptos"
        p.font.size = Pt(size * .75)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color)


if __name__ == "__main__":
    build()

