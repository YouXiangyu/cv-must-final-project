from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from PIL import Image

root=Path(__file__).resolve().parents[1]
out=root/'presentation'
r=Presentation()
r.slide_width=Inches(13.333); r.slide_height=Inches(7.5)
navy='182B36'; teal='006B67'; grey='42545B'

def text(sl,x,y,w,h,msg,size=21,color=navy,bold=False):
    box=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=box.text_frame;tf.word_wrap=True
    for i,line in enumerate(msg.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        run=p.add_run();run.text=line
        font=run.font;font.name='Aptos';font.size=Pt(size);font.bold=bold;font.color.rgb=RGBColor.from_string(color)
    return box

def pic(sl,name,x,y,w,h):
    file=root/'results'/name
    with Image.open(file) as im: aspect=im.width/im.height
    a=min(w,h*aspect);b=a/aspect
    sl.shapes.add_picture(str(file), Inches(x+(w-a)/2), Inches(y+(h-b)/2), Inches(a), Inches(b))

def slide(k,top,title,note):
    sl=r.slides.add_slide(r.slide_layouts[6])
    text(sl,.65,.33,11,.32,top,14,teal,True)
    text(sl,.62,.86,12.1,.94,title,34,navy,True)
    text(sl,12.1,7,.6,.3,str(k),12,grey)
    sl.notes_slide.notes_text_frame.text=note
    return sl

sl=slide(1,"COMPUTER VISION  /  FINAL PROJECT","Which stereo matches are worth keeping?",
"0:00–0:35. We want to reconstruct indoor scenes from two cameras. A disagreement between views may reveal a wrong depth, but removing a point also leaves a hole. Our question is how much accuracy we gain for the coverage we lose.")
pic(sl,'optimized/cloud.png',.55,1.85,8.4,4.9)
text(sl,9.05,2.24,3.55,1.25,"Two views, one point cloud",25,teal,True)
text(sl,9.05,3.55,3.95,2.55,"Xiangyu You (1230006152)\nYanqing Zhao (1230004811)\nYutong Wu (1220017548)",18)
sl=slide(2,"RESEARCH PLAN","Two scenes for tuning, ten for evaluation",
"0:35–1:15. Our data come from the public Middlebury evaluation set. We used quarter resolution so all methods run on CPU. We tuned on Adirondack and Piano, then froze the parameters. Motorcycle, Pipes, Playroom and Recycle were reserved for evaluation. Six additional scenes were reserved for confirmation. We assessed the frozen settings against their reference disparities.")
pic(sl,'comparison.png',.55,1.89,8.25,4.9)
text(sl,9,2.02,3.57,.65,"2 development scenes",21,teal,True)
text(sl,9,2.75,3.5,.85,"Adirondack and Piano",19)
text(sl,9,3.91,3.57,.65,"4 original + 6 new",21,teal,True)
text(sl,9,4.67,3.6,1.68,"Four original pairs and six fresh scenes with public reference disparity.",19)
sl=slide(3,"METHOD","Check the match from both directions",
"1:15–2:05. We compare local block matching with semi-global matching, which aggregates evidence along multiple paths. For each estimated left disparity we look up the corresponding pixel in the right view. We keep the estimate if the reverse prediction agrees within one pixel. Calibrated focal length, baseline and principal-point offset then convert disparity to depth.")
for x,head,body in [(0.7,"1   Find disparity","Compare BM and SGBM on the rectified image pair. The tuning scenes selected windows of 15 and 3 pixels."),(4.85,"2   Check agreement","Look up the reverse disparity at the matched right pixel. Initial rule: 1 pixel. Optimized rule: 0.5 pixel."),(8.95,"3   Recover depth","Use the focal length, baseline and principal-point offset. Export a colored point for each valid depth.")]:
    text(sl,x,2.3,3.75,.8,head,22,teal,True)
    text(sl,x,3.35,3.6,2.8,body,20)
sl=slide(4,"HELD-OUT RESULTS","Lower error comes with fewer points",
"2:05–3:00. The unfiltered semi-global method recovered about 75 percent of reference pixels within two pixels, the best of the three. The reverse check cut retained error from 2.47 to 1.27 pixels. Coverage fell by nearly 15 percentage points. Our Good-2 score includes holes in its denominator, so removing an accurate prediction counts against the method.")
table=sl.shapes.add_table(4,4, Inches(.82), Inches(2.1), Inches(11.55), Inches(2.65)).table
for row,values in enumerate([["Method","MAE (px)","Coverage","Good-2 / all reference"],["BM","2.67","75.62%","64.56%"],["SGBM","2.47","87.17%","75.08%"],["SGBM + LR","1.27","72.35%","66.65%"]]):
    for j,v in enumerate(values):
        c=table.cell(row,j);c.text=v;c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string(teal if row==0 else 'E8F3F1' if row==3 else 'F2F5F6')
        for para in c.text_frame.paragraphs:
            para.font.name="Aptos";para.font.size=Pt(18);para.font.bold=(row==0)
            para.font.color.rgb=RGBColor.from_string('FFFFFF' if row==0 else navy)
text(sl,.88,5.35,11.8,1.05,"On Motorcycle, 61% of rejected predictions were already within 2 pixels of the reference.",22)
sl=slide(5,"OPTIMIZATION","More valid depths on six fresh scenes",
"3:00–3:55. We switched to three-way matching and extended the image border to recover short disparities near the edge. We reject any correspondence outside the real right image. A half-pixel consistency check was chosen on the development scenes. On six fresh scenes coverage rose by nearly twelve percentage points and retained error fell from 2.13 to 1.42 pixels. Runtime stayed near 100 milliseconds. Shared-pixel error also fell in every scene.")
pic(sl,'optimized/paired.png',.55,1.75,8.4,4.75)
text(sl,.83,6.48,7.8,.4,"Example image: Motorcycle (original evaluation group)",14,grey)
text(sl,9.0,2.15,3.8,.8,"61.17% → 73.01%",24,teal,True)
text(sl,9.0,3.04,3.75,.88,"Coverage on six new scenes",19)
text(sl,9.0,4.17,3.8,.8,"2.13 → 1.42 px",24,teal,True)
text(sl,9.0,5.06,3.75,1.15,"Mean disparity error among retained points",19)
sl=slide(6,"TEAM AND NEXT STEPS","Who owns each part of the project?",
"3:55–4:40. Xiangyu You owns data preparation and quantitative evaluation. Yanqing Zhao owns visualization, the rotating demo and presentation. Yutong Wu leads the most technically demanding part: stereo matching, consistency checking and calibrated reconstruction. For the final review we will reproduce the metrics from a clean setup, check the example clouds, and document how results change with occlusion.")
for y,name,student_id,role in [(2.02,"Xiangyu You","1230006152","Data preparation, scene split, quantitative evaluation and results audit"),(3.15,"Yanqing Zhao","1230004811","Depth and point-cloud visualization, rotating demo and presentation"),(4.29,"Yutong Wu","1220017548","Technical lead for disparity matching, consistency checks and calibrated 3D geometry")]:
    text(sl,.8,y,3.0,.5,name,23,teal,True)
    text(sl,.8,y+.51,3.0,.38,student_id,15,grey)
    text(sl,4.0,y,8.4,.96,role,20)
text(sl,.83,6.05,11.8,.75,"Next review: reproduce the four held-out scenes and inspect the points removed near boundaries.",18,grey)
r.save(out/'Stereo_Reconstruction.pptx')
notes=['# 五分钟汇报讲稿','按一人汇报设计。建议由技术负责人吴宇桐主讲，小组可自行调整。目标时长 4 分 40 秒。']
for i,s in enumerate(r.slides,1):
    notes.extend(['',f'## Slide {i}','',s.notes_slide.notes_text_frame.text])
(out/'讲稿.md').write_text('\n'.join(notes),encoding='utf-8')


