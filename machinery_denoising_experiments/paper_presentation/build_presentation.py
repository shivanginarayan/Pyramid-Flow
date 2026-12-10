"""Convert the supplied manuscript into an editable research presentation.

Native PowerPoint text, tables and charts; manuscript architecture artwork is
embedded as images. A PDF/PNG preview is drawn from the same layout/content.
"""
import io
import json
import math
import re
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / "overleaf_images" / "all_figures"
SOURCE = (ROOT / "source_manuscript.tex").read_text()
OUT = ROOT / "flow_based_machinery_denoising.pptx"
W, H, SCALE = 13.333333, 7.5, 120
FONT = Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')
BOLD = Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf')
if not FONT.exists():
    FONT = Path('/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf')
    BOLD = Path('/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf')


def clean(value):
    value = value.replace(r'\hline', '').replace('$', '')
    swaps = {r'\%':'%', r'\pm':'±', r'\times':'×', r'\alpha':'α',
             r'\beta':'β', r'\sigma':'σ', r'\epsilon':'ε', r'\theta':'θ',
             r'\varnothing':'∅', r'\ss':'ß', r'\&':'&', r'\_':'_',
             r'\,':' ', r'\!':'', '~':' ', '---':'—', '--':'–',
             '``':'“', "''":'”'}
    for a,b in swaps.items(): value=value.replace(a,b)
    for _ in range(6):
        value=re.sub(r'\\(?:textbf|mathbf|emph|text|mathrm|uppercase)\{([^{}]*)\}',r'\1',value)
    value=value.replace('{','').replace('}','')
    return re.sub(r'\s+', ' ', value).strip()


TABLES = {}
for match in re.finditer(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}', SOURCE, re.S):
    block=match.group(1)
    label=re.search(r'\\label\{([^}]+)\}',block)
    body=re.search(r'\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}',block,re.S)
    if not label or not body: continue
    rows=[]
    for row in body.group(1).split(r'\\'):
        cells=[clean(c) for c in row.split('&')]
        if any(cells): rows.append(cells)
    assert len(set(map(len,rows))) == 1, (label.group(1),rows)
    TABLES[label.group(1)] = rows


class Deck:
    def __init__(self):
        self.ppt=Presentation()
        self.ppt.slide_width=Inches(W); self.ppt.slide_height=Inches(H)
        self.items=[]
        self.ppt.core_properties.title='Flow-Based Denoising of Machinery Audio for Condition Classification'
        self.ppt.core_properties.subject='Presentation converted from the supplied IEEE Access manuscript'
        self.ppt.core_properties.author='Author Name — replace before presenting'
        self.ppt.core_properties.keywords='machinery audio, flow matching, PF, FlowSE, CNN-TCN, IDMT'

    def font(self,size,bold=False):
        return ImageFont.truetype(str(BOLD if bold else FONT),round(size*SCALE/72))

    def wrap(self,text,width,size,bold=False):
        font=self.font(size,bold); lines=[]
        for paragraph in str(text).split('\n'):
            words=paragraph.split(); line=''
            for word in words:
                candidate=(line+' '+word).strip()
                if font.getlength(candidate)>width*SCALE and line:
                    lines.append(line); line=word
                else: line=candidate
            lines.append(line)
        return lines

    def slide(self,title,section='MAIN STUDY',subtitle=None):
        self.slide_obj=self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.canvas=Image.new('RGB',(round(W*SCALE),round(H*SCALE)),'white')
        self.draw=ImageDraw.Draw(self.canvas)
        self.entry={'title':title,'section':section,'notes':[]}
        self.text(.55,.24,12.2,.25,section,10,bold=True,color='555555')
        self.text(.55,.69,12.2,.74,title,29,bold=True)
        self.rule(.55,1.47,12.2)
        if subtitle:self.text(.58,1.61,12.15,.45,subtitle,16,color='555555')
        return self.slide_obj

    def text(self,x,y,w,h,text,size=22,bold=False,color='111111',align='left'):
        original=size
        while True:
            lines=self.wrap(text,w,size,bold)
            line_h=size*1.16/72
            if len(lines)*line_h<=h or size<=10:break
            size-=.5
        assert len(lines)*line_h <= h+.025, (self.entry['title'],text,size,h)
        box=self.slide_obj.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        tf=box.text_frame;tf.clear();tf.word_wrap=False
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            p.text=line;p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold
            p.font.color.rgb=RGBColor.from_string(color)
            p.space_after=Pt(0);p.space_before=Pt(0);p.line_spacing=Pt(size*1.16)
            p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align]
        font=self.font(size,bold)
        for i,line in enumerate(lines):
            px=x*SCALE
            if align=='center':px+=(w*SCALE-font.getlength(line))/2
            if align=='right':px+=w*SCALE-font.getlength(line)
            self.draw.text((round(px),round((y+i*line_h)*SCALE)),line,font=font,fill='#'+color)
        if size<original-3:self.entry['notes'].append('Auto-fit text to %.1f pt'%size)
        return box

    def rule(self,x,y,w):
        shape=self.slide_obj.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x),Inches(y),Inches(w),Inches(.012))
        shape.fill.solid();shape.fill.fore_color.rgb=RGBColor(0,0,0);shape.line.fill.background()
        self.draw.line((x*SCALE,y*SCALE,(x+w)*SCALE,y*SCALE),fill='black',width=2)

    def bullets(self,items,x=.68,y=1.94,w=11.95,size=23,gap=.91):
        for index,item in enumerate(items):
            self.text(x,y+index*gap,w,gap-.13,'•  '+item,size)

    def note(self,text):
        self.slide_obj.notes_slide.notes_text_frame.text=text
        self.entry['speaker_notes']=text

    def image(self,name,x,y,w,h):
        path=ASSETS/(name+'.png')
        with Image.open(path) as im:
            ratio=min(w/im.width,h/im.height)
            iw,ih=im.width*ratio,im.height*ratio
            xx=x+(w-iw)/2;yy=y+(h-ih)/2
            self.slide_obj.shapes.add_picture(str(path),Inches(xx),Inches(yy),width=Inches(iw),height=Inches(ih))
            rendered=im.convert('RGB').resize((round(iw*SCALE),round(ih*SCALE)),Image.Resampling.LANCZOS)
            self.canvas.paste(rendered,(round(xx*SCALE),round(yy*SCALE)))

    def table(self,rows,x=.58,y=1.94,w=12.15,h=3.8,size=18,widths=None):
        nrows=len(rows);ncols=len(rows[0]);rh=h/nrows
        if widths is None: widths=[1.5]+[1]*(ncols-1)
        widths=[w*a/sum(widths) for a in widths]
        shape=self.slide_obj.shapes.add_table(nrows,ncols,Inches(x),Inches(y),Inches(w),Inches(h))
        table=shape.table
        for col,cw in zip(table.columns,widths):col.width=Inches(cw)
        for r,row in enumerate(rows):
            table.rows[r].height=Inches(rh)
            xx=x
            for c,value in enumerate(row):
                cell=table.cell(r,c);cell.margin_left=cell.margin_right=Inches(.10)
                cell.margin_top=cell.margin_bottom=Inches(.025)
                cell.vertical_anchor=MSO_ANCHOR.MIDDLE
                cell.fill.solid();bg='161616' if r==0 else ('F0F0F0' if r%2 else 'FFFFFF')
                cell.fill.fore_color.rgb=RGBColor.from_string(bg)
                fg='FFFFFF' if r==0 else '111111'
                cw=widths[c];fs=size
                while True:
                    lines=self.wrap(value,cw-.20,fs,r==0)
                    if len(lines)*fs*1.10/72<=rh-.06 or fs<=10:break
                    fs-=.5
                cell.text='\n'.join(lines)
                for p in cell.text_frame.paragraphs:
                    p.font.name='Arial';p.font.size=Pt(fs);p.font.bold=r==0
                    p.font.color.rgb=RGBColor.from_string(fg)
                    p.space_after=Pt(0);p.space_before=Pt(0);p.line_spacing=Pt(fs*1.10)
                    p.alignment=PP_ALIGN.LEFT if c==0 else PP_ALIGN.CENTER
                self.draw.rectangle((xx*SCALE,(y+r*rh)*SCALE,(xx+cw)*SCALE,(y+(r+1)*rh)*SCALE),fill='#'+bg,outline='#D0D0D0',width=1)
                font=self.font(fs,r==0);lh=fs*1.10/72
                ty=y+r*rh+(rh-len(lines)*lh)/2
                for line in lines:
                    tx=xx+.10 if c==0 else xx+(cw-font.getlength(line)/SCALE)/2
                    self.draw.text((round(tx*SCALE),round(ty*SCALE)),line,font=font,fill='#'+fg)
                    ty+=lh
                xx+=cw
        return shape

    def chart(self,categories,series,x,y,w,h,line=False):
        data=CategoryChartData();data.categories=categories
        for name,values in series:data.add_series(name,values)
        shape=self.slide_obj.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS if line else XL_CHART_TYPE.COLUMN_CLUSTERED,
                  Inches(x),Inches(y),Inches(w),Inches(h),data)
        chart=shape.chart;chart.has_legend=line
        if line:
            chart.legend.position=XL_LEGEND_POSITION.BOTTOM
            chart.legend.include_in_layout=False
        chart.chart_style=10
        for axis in (chart.category_axis,chart.value_axis):
            axis.tick_labels.font.name='Arial';axis.tick_labels.font.size=Pt(13)
        chart.value_axis.minimum_scale=0;chart.value_axis.maximum_scale=105;chart.value_axis.major_unit=20
        chart.value_axis.tick_labels.number_format='0'
        chart.value_axis.has_major_gridlines=True
        shades=['111111','777777','AAAAAA','444444']
        dashes=[MSO_LINE_DASH_STYLE.SOLID,MSO_LINE_DASH_STYLE.DASH,MSO_LINE_DASH_STYLE.ROUND_DOT,MSO_LINE_DASH_STYLE.DASH_DOT]
        for i,ser in enumerate(chart.series):
            if line:
                ser.format.line.color.rgb=RGBColor.from_string(shades[i%4]);ser.format.line.width=Pt(2)
                ser.format.line.dash_style=dashes[i%4]
                ser.marker.style=[XL_MARKER_STYLE.CIRCLE,XL_MARKER_STYLE.SQUARE,XL_MARKER_STYLE.TRIANGLE,XL_MARKER_STYLE.DIAMOND][i%4]
                ser.marker.size=6
            else:
                for j,p in enumerate(ser.points):
                    p.format.fill.solid();p.format.fill.fore_color.rgb=RGBColor.from_string(shades[j%4])
                chart.plots[0].has_data_labels=True
                dl=chart.plots[0].data_labels;dl.position=XL_LABEL_POSITION.OUTSIDE_END;dl.number_format='0.00'
                dl.font.size=Pt(15)
        # Companion preview; native charts remain editable in PowerPoint.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(w,h),dpi=SCALE)
        fig.patch.set_facecolor('white');ax.spines[['top','right']].set_visible(False)
        if line:
            for i,(name,values) in enumerate(series):
                ax.plot(categories,values,label=name,color='#'+shades[i],linestyle=['-','--',':','-.'][i],marker=['o','s','^','D'][i],markersize=5)
            ax.legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=2,frameon=False,fontsize=10)
        else:
            bars=ax.bar(categories,series[0][1],color=['#'+shades[i%4] for i in range(len(categories))],width=.62)
            for bar,val in zip(bars,series[0][1]): ax.text(bar.get_x()+bar.get_width()/2,val+2,f'{val:.2f}',ha='center',fontsize=11)
        ax.set_ylim(0,108);ax.set_yticks(range(0,101,20));ax.set_ylabel('Accuracy (%)',fontsize=11)
        ax.grid(axis='y',color='.88',linewidth=.5);ax.set_axisbelow(True);ax.tick_params(labelsize=10)
        fig.subplots_adjust(left=.12,right=.99,top=.94,bottom=.27 if line else .18)
        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=SCALE);plt.close(fig);buf.seek(0)
        self.canvas.paste(Image.open(buf).convert('RGB'),(round(x*SCALE),round(y*SCALE)))

    def finish(self,footer=''):
        number=len(self.items)+1
        self.text(.58,6.91,11.55,.32,footer or 'Flow-based machinery denoising • Supplied manuscript',11,color='555555')
        self.text(12.12,6.91,.55,.32,str(number),11,color='555555',align='right')
        self.rule(.55,6.77,12.2)
        self.entry['number']=number
        path=ROOT/'previews'/f'slide_{number:02}.png';path.parent.mkdir(exist_ok=True)
        self.canvas.save(path)
        self.entry['preview']=str(path.relative_to(ROOT));self.items.append(self.entry)


def table_slide(deck,title,label,subtitle,takeaway,footer='',size=18,widths=None):
    supporting={'tab:asdkit','tab:idmt_imcra','tab:data_a','tab:groups','tab:severity'}
    deck.slide(title,section='SUPPORTING EXPERIMENTS' if label in supporting else 'MAIN STUDY',subtitle=subtitle)
    rows=TABLES[label]
    height=min(3.85,.45*len(rows)+.28)
    deck.table(rows,y=2.16,h=height,size=size,widths=widths)
    deck.text(.65,2.16+height+.22,12.0,min(.80,6.53-(2.16+height+.22)),takeaway,19,bold=True)
    deck.note('Source manuscript table: '+label+'. '+subtitle+' '+takeaway)
    deck.finish(footer)


def picture_slide(deck,title,name,source,description=''):
    deck.slide(title)
    deck.image(name,.60,1.67,12.1,4.72)
    if description:deck.text(.65,6.39,12,.28,description,12,color='555555')
    deck.note(source+' '+description)
    deck.finish(source)


def build():
    d=Deck()
    d.slide('Flow-Based Denoising of Machinery Audio',section='RESEARCH PRESENTATION')
    d.text(.68,2.00,11.9,1.1,'For condition classification',34,bold=True)
    d.text(.70,3.40,11.8,1.1,'Pyramidal Flow and adapted FlowSE\nIDMT–DataSEC paired recordings • CNN–TCN condition classifier',24)
    d.text(.70,5.35,11.8,.65,'Author Name | Department and Institution\nReplace author and affiliation before presenting',16,color='555555')
    d.note('Converted from the manuscript supplied on 2 December 2026. Presenter and affiliation placeholders are retained because the manuscript did not provide final names.')
    d.finish('Based on the supplied IEEE Access manuscript; no new experiments introduced')

    d.slide('Does denoising improve condition classification?')
    d.bullets(['Workshop noise can hide machinery sound patterns.',
               'We compare PF and FlowSE on the same paired noisy–clean recordings.',
               'We test classifiers trained on clean, noisy, and denoised inputs.',
               'We measure reconstruction, classification, robustness, and computation cost.'],gap=1.02)
    d.note('The study is an application and evaluation of existing models, not a claim to have invented flow matching. Published scores from other datasets are not directly comparable.')
    d.finish('Related work: Liu et al. [1]; FlowSE [4]; Pyramidal Flow [5]')

    d.slide('The end-to-end pipeline')
    d.image('adapted_end_to_end',.65,1.72,5.3,4.77)
    d.bullets(['Shared normalized log-Mel frontend.', 'PF or FlowSE denoising; separate alternative paths.',
               'CNN–TCN predicts good, broken, or heavy load.', 'Direct noisy-input classification provides the control.'],x=6.35,y=2.05,w=6.1,size=22,gap=1.02)
    d.note('This diagram is our pipeline. The classifier is not trained jointly with the denoiser. Each input/training protocol uses a separately trained classifier or the relevant frozen existing classifier.')
    d.finish('Our implemented pipeline; the main classifier receives Mel representations directly')

    table_slide(d,'Dataset: 357 clean clips, 1,028 retained pairs','tab:dataset_split',
                'IDMT electric motors + five DataSEC workshop-noise categories',
                'Test set: 159 mixtures from 55 held-out three-second clips.',
                'Clean counts are before pair filtering; parent recordings and engine groups are shared across splits.',21)

    d.slide('Noise mixing and the shared representation')
    d.text(.70,1.88,5.7,.45,'Paired data construction',24,bold=True)
    d.bullets(['Air compressor, drill, grinder, jackhammer, and saw.',
               'One assigned category and selected crop per clean clip; reuse at −6, 0, +6 dB.',
               'Split noise recording files before mixing; preserve SNR with a common gain.'],x=.7,y=2.60,w=5.75,size=21,gap=1.12)
    d.text(7.0,1.88,5.65,.45,'Shared frontend',24,bold=True)
    d.bullets(['Mono, 44.1 kHz; three-second clips.', 'FFT 2,048; hop 512; 128 Mel bands.',
               'log(Mel + 10⁻⁶); global clean-training normalization.', 'One clip → 128 × 259 values.'],x=7,y=2.60,w=5.65,size=21,gap=.87)
    d.note('Mixing initially produced 1,071 pairs; 43 excluded pairs all had common gain below 0.25. The filtering script was not retained; the threshold is inferred from manifests, not verified code. Noise assignment was not a complete clip-by-category cross product.')
    d.finish('Datasets [6, 7] • Normalization estimated from 248 distinct clean training clips')

    picture_slide(d,'Pyramidal Flow: published spatial-pyramid structure','original_pyramidal_flow',
                  'Jin et al. [5], Figure 2; cropped original artwork',
                  'The published video method; our changes are shown on the next slide.')
    picture_slide(d,'Adapted PF: direct Mel input, three shared stages','adapted_pyramidal_flow',
                  'Our PF adaptation, based on [5]',
                  'Observed noisy start • No video VAE • One temporal slice • 24 velocity evaluations')

    d.slide('PF: training and inference')
    d.bullets(['Pad 128 × 259 to 128 × 288; pixel-unshuffle into 16 × 1 × 32 × 72.',
               'Predict a stage velocity: Vₛ = Aₛ − Bₛ; mask padded positions in the MSE loss.',
               'Fine-tune pretrained weights: 10 epochs, AdamW, learning rate 10⁻⁵, batch size 3.',
               'Eight Euler steps per stage; upsample estimated clean structure and mix with the noisy next scale.'],size=22,gap=1.02)
    d.note('Training uses clean lower-scale targets to construct paths; inference uses predicted clean estimates. Text encoder frozen with machinery audio prompt. BF16, weight decay 0.01, gradient clipping 1. Validation selection uses 156/158 pairs due to dropped incomplete batches. Input state: Z_s(r)=r A_s+(1-r) B_s; target A_s-B_s. Earlier endpoints are partially cleaned; final endpoint is fully clean.')
    d.finish('PF starts from the observed noisy representation; inference never receives the clean target')

    picture_slide(d,'FlowSE: published architecture','original_flowse',
                  'Wang et al. [4], Figure 1; cropped original artwork',
                  'Published speech pipeline includes optional transcripts and a vocoder.')
    picture_slide(d,'Adapted FlowSE: conditional Mel-to-Mel denoising','adapted_flowse',
                  'Our FlowSE adaptation, based on [4]',
                  '128 bands • Null text token • Random initialization • No vocoder in the classification pipeline')

    d.slide('FlowSE: a different flow starting point')
    d.text(.72,1.95,11.9,.60,'Z(t) = (1 − t)ε + tX;   target velocity = X − ε',27,bold=True)
    d.bullets(['ε is Gaussian noise; X is the paired clean Mel target.',
               'The observed noisy Mel Y is a separate condition throughout the flow.',
               'Train from scratch: AdamW, learning rate 7.5 × 10⁻⁵; effective batch size 3.',
               'Validation selects the checkpoint; inference uses 24 uniform Euler steps.'],y=2.95,size=22,gap=.85)
    d.note('The 100-band speech checkpoint was not used after adapting to 128 bands. Null text token does not remove the retained text embedding module. Microbatch 1, accumulation 3, BF16 training, 50-epoch maximum, patience 10, weight decay 0.01, clipping 1. Seed 42 completed 21 epochs; other runs used the same validation selection protocol. No classifier-free guidance.')
    d.finish('PF and FlowSE differ in architecture, parameter count, initialization, and training budget')

    picture_slide(d,'CNN–TCN: published classifier architecture','original_cnn_tcn',
                  'Liu et al. [1], Figure 4; cropped original artwork',
                  'Source dimensions belong to the published model, not our implementation.')
    picture_slide(d,'Adapted CNN–TCN: three operating states','adapted_cnn_tcn',
                  'Our implementation based on [1]; CEEMDAN is not used',
                  '128 Mel input channels • Three CNN blocks • Two temporal blocks • Three class logits')

    d.slide('Three classifier training protocols')
    rows=[['Protocol','Training','Validation','Test input'],
          ['Clean-trained','248 distinct clean clips','54 clean clips','Clean / noisy / denoised'],
          ['Noisy-trained','711 fixed noisy mixtures','158 noisy mixtures','Clean / noisy / denoised'],
          ['Denoised-trained','711 denoiser outputs','158 denoiser outputs','Matching denoiser outputs']]
    d.table(rows,y=2.03,h=2.55,size=20,widths=[1.35,1.8,1.6,2.1])
    d.text(.70,4.98,11.9,1.08,'Same architecture and optimization settings. Classifier seeds: 7, 42, 123.\nTest set is fixed at 159 mixture IDs; test inputs never retrain the classifier.',23)
    d.note('Adam 3e-4, batch 32, maximum 500 epochs, patience 10; validation macro-F1 selects checkpoint, loss breaks ties. Classifier parameters 187,619. The matched-pipeline comparison uses equal training/validation mixture IDs and counts. Clean-trained classifiers use fewer examples and are a reference setting, not a sample-count-matched control.')
    d.finish('Primary comparisons fix seed-42 denoisers and repeat classifier training')

    d.slide('Evaluation: quality, diagnosis, and robustness')
    d.bullets(['Reconstruction: normalized log-Mel MSE and count improved relative to noisy input.',
               'Classification: accuracy, macro-F1, and per-class recall.',
               'Repeat denoiser and classifier seeds separately; report mean and sample SD.',
               'Stress tests: stronger synthetic noise and 2,021 separately recorded IDMT clips.',
               'Resources: 30 clips after three warm-up clips on an A100 80-GB GPU.'],size=22,gap=.86)
    d.note('Training-seed SD is not a confidence interval over independent motors. Repeated PF runs preserve training RNG through validation; historical seed 42 reset global state during validation, so PF repetitions are not strictly seed-only changes. No MSE/SNR is calculated on recorded-noise clips without clean targets.')
    d.finish('Lower Mel MSE does not by itself establish better waveform reconstruction or diagnosis')

    table_slide(d,'Reconstruction: FlowSE has the lowest test MSE','tab:denoise',
                'Same 159 mixtures; original model checkpoints; flow models use seed 42',
                'PF and FlowSE improve all 159 test mixtures on normalized log-Mel MSE.',
                'Signal-processing baselines use library settings; the waveform autoencoder is paper-inspired.',18,[2.5,1,1.3,1.2])
    table_slide(d,'Reconstruction is consistent across training runs','tab:denoiser_seeds',
                'Denoiser seeds 7, 42, 123; same fixed test pairs',
                'Mean MSE: PF 0.454; FlowSE 0.113. Both improve every mixture in every run.',
                'PF repetitions include the documented validation random-state implementation difference.',21)

    d.slide('Clean-trained classifiers benefit from denoising',subtitle='Accuracy (%) on 159 mixtures; mean over three classifier seeds; fixed seed-42 denoisers')
    d.chart(['Noisy','CNN','PF','FlowSE'],[('Accuracy',[59.33,85.74,97.48,100.0])],.7,2.15,8.3,4.20)
    d.text(9.35,2.55,3.25,2.40,'+40.67\npercentage points\nwith FlowSE',29,bold=True)
    d.text(9.35,5.18,3.25,.96,'Clean reference:\n100% accuracy',20)
    d.note('The classifier is trained on clean clips and frozen. It is not retrained for denoised outputs. The complete denoising pipeline still had access to representative noise through paired denoiser training. Accuracy SD and macro-F1 appear on the following slide.')
    d.finish('This is a clean-training / noisy-test mismatch experiment, not a noise-unseen pipeline')
    table_slide(d,'Clean-trained CNN–TCN: accuracy and macro-F1','tab:clean_cnn',
                'Mean ± sample SD across classifier seeds 7, 42, 123',
                'PF: 97.48%; FlowSE: 100%; noisy input: 59.33% mean accuracy.',
                'The same three frozen classifiers evaluate every input type.',20,[1.7,1.5,1.5])
    table_slide(d,'Noisy-trained CNN–TCN is already at ceiling','tab:noisy_cnn',
                '711 fixed noisy training pairs; same classifier architecture',
                'Noisy input and FlowSE both reach 100% accuracy; denoising adds no gain here.',
                'PF introduces one error for one classifier seed; two seeds remain at 100%.',20,[1.7,1.5,1.5])
    table_slide(d,'Matched pipelines confirm the strong noisy baseline','tab:matched_pipelines',
                'Classifier training and test inputs use the same representation',
                'Direct noisy classification matches the FlowSE pipeline on this test set.',
                'Every pipeline uses the same 711/158 training/validation mixture IDs.',20,[1.7,1.5,1.5])

    d.slide('Stronger noise: the benefit depends on classifier training',subtitle='55 sources per SNR; same frozen models; mean accuracy across three classifier seeds')
    d.text(.73,2.04,5.8,.4,'Clean-trained CNN–TCN',22,bold=True)
    d.text(7.0,2.04,5.8,.4,'Noisy-trained CNN–TCN',22,bold=True)
    cats=['−18','−12','−6','0','+6']
    rows=TABLES['tab:severity'][1:]
    def means(rows,col):return [float(row[col].split('±')[0]) for row in rows]
    names=['Noisy','CNN','PF','FlowSE']
    d.chart(cats,[(name,means(rows[:5],i+2)) for i,name in enumerate(names)],.65,2.53,5.85,3.72,line=True)
    d.chart(cats,[(name,means(rows[5:],i+2)) for i,name in enumerate(names)],6.92,2.53,5.85,3.72,line=True)
    d.note('Separate 275-pair grid. Clean amplitude fixed; noise scaled; float tensors without clipping or per-mixture gain. This differs from the historical peak-controlled 159-pair set. −18 and −12 dB lie outside denoiser training SNR range. At −18 dB, raw-noisy and FlowSE are tied at 81.82% mean accuracy for noisy-trained models. X axis: input SNR in dB.')
    d.finish('Separate mixing protocol: no clipping or level-dependent gain • SNR axis in dB')

    table_slide(d,'Recorded IDMT noise: FlowSE is more consistent','tab:recorded_noise',
                '2,021 clips from 27 recordings; frozen denoisers; three classifier seeds',
                'Clean-trained: 97.64% noisy → 99.49% FlowSE; PF decreases mean accuracy to 85.37%.',
                'Same engine/state groups; no paired clean targets; clips within recordings are correlated.',17,[1.3,1.4,1.5,1.5])
    table_slide(d,'Classification across denoiser checkpoints','tab:denoiser_seed_classification',
                'Each accuracy cell summarizes three classifier seeds for one denoiser checkpoint',
                'FlowSE reaches 100% across these combinations; lower PF MSE does not always mean higher accuracy.',
                'Denoiser seeds and classifier seeds are separate factors on the same test set.',16,[1.0,1.0,.7,1.7,1.7])
    table_slide(d,'Computation: small CNN is a strong low-cost control','tab:flow_resources',
                'A100 80 GB; 30 clips after three warm-up clips',
                'CNN: 0.33 ms/clip and 99.79% matched-pipeline accuracy; FlowSE: 398.36 ms and 100%.',
                'GPU-resident inference only. PF BF16; others FP32. PF memory includes its frozen text encoder.',17,[.9,1.1,1.2,1.2,1.25,1.5])

    d.slide('What do these results establish?')
    d.bullets(['FlowSE gives the lowest reconstruction error among the tested configurations.',
               'Denoising is useful when a clean-trained classifier must handle noisy input.',
               'Representative noisy training can already solve this selected test set.',
               'The reconstruction, classification, and computation trade-offs must be considered together.'],gap=1.04,size=23)
    d.note('FlowSE and PF differ in architecture, size, initialization and training duration. This is not an architecture-only comparison or a general superiority claim. FlowSE is not a newly invented model in this study.')
    d.finish('Contribution: adapted machinery pipeline and controlled evaluation, including negative findings')

    d.slide('Limitations that matter for interpretation')
    d.bullets(['Condition and engine identity are associated; classifiers may learn engine or recording cues.',
               'Train, validation, and test clips share three parent clean recordings.',
               '159 mixtures represent 55 clean sources; 2,021 recorded clips are also correlated.',
               'The recorded-noise evaluation uses the same engine groups, including replayed noise.',
               'Repeated test inspection makes the overall study exploratory.'],gap=.87,size=22)
    d.note('IDMT states are dataset operating conditions, simulated via voltage/loading changes; these are not independently verified fault diagnoses on unseen motors. The additional seeds do not remove engine-state confounding.')
    d.finish('Independent motors and sessions are needed before broader fault-diagnosis claims')

    d.slide('Conclusion')
    d.bullets(['Both PF and FlowSE reduce Mel reconstruction error on the synthetic IDMT–DataSEC mixtures.',
               'Adapted FlowSE is stronger and more consistent than PF in the tested clean-trained pipeline.',
               'Denoising is not always needed: noisy-trained CNN–TCN already reaches 100% on the primary test set.',
               'The next validation target is independent machinery, recording sessions, and noise conditions.'],gap=1.04,size=23)
    d.note('Main presentation ends here. The following slides preserve all supporting experiments and result tables from the supplied manuscript. They should not be pooled into one architecture-only comparison.')
    d.finish('Supporting experiments and detailed results follow')

    d.slide('Supporting experiments: scope and protocols',section='SUPPORTING EXPERIMENTS')
    d.bullets(['ASDKit: fixed spectrogram frontend + cosine 1-nearest-neighbor scoring; no neural training.',
               'Good and heavy load are normal; broken is anomalous.',
               'Normal reference: 453 training mixtures; cutoff: 95th percentile of 101 normal validation scores.',
               'Additional tests: local-density normalization, frozen FISHER embeddings, adapted AEGAN–AD.',
               'These anomaly tests use PF outputs, not FlowSE outputs.'],gap=.87,size=22)
    d.note('Reference contains 161 distinct clean normal training sources. Each clean/noisy/PF input type has its own reference and cutoff calibration. Test: 102 normal and 57 broken mixtures. Thresholds never use broken/test labels. AEGAN-AD trained 60 epochs on 161 distinct clean normal sources with local IDMT choices.')
    d.finish('ASDKit [8] • Local density [9] • FISHER [10] • AEGAN–AD [11]')

    table_slide(d,'ASDKit: PF improves mixture-level anomaly detection','tab:asdkit',
                '159 mixtures: 102 normal and 57 broken; normal-validation cutoffs',
                'Mixture AUROC: 0.953 → 1.000. Noisy and PF source-level AUROC are both 1.000.',
                'Adapted spectrogram 1-NN protocol [8]; threshold accuracy is distinct from AUROC.',20,[1,1,1.2,1.3,1.3])

    d.slide('Additional anomaly analyses: outcomes depend on the detector',section='SUPPORTING EXPERIMENTS',
            subtitle='Meanings differ: score normalization, pretrained embeddings, and a trained GAN')
    extra=TABLES['tab:extra_asd']
    d.table(extra,y=2.14,h=4.20,size=14,widths=[2.2,.65,.75,.9,1.1,1.1])
    d.note('All rows are manuscript values. FISHER mixture AUROC drops 0.828→0.355 after PF, while adapted AEGAN scores improve. Local density K=1 modifies ASDKit scores. Different reference/training protocols make cross-family performance descriptive. Source AUROC: local density noisy/PF 1/1; FISHER .844/.352; AEGAN generator .500/1; discriminator .882/.975.')
    d.finish('Supporting analyses [9–11]; lower reconstruction error need not help every representation')

    table_slide(d,'Exploratory waveform comparison on IDMT','tab:idmt_imcra',
                'Same 159 paired mixtures; local signal-processing reproductions',
                'PF waveform SNR: 5.263 dB. Waveform-derived Mel MSE is 0.519, not direct-output 0.472.',
                'PF waveform uses inverse Mel + noisy phase. Evaluation segment length: 1,024 samples.',17,[2.8,1.25,1.25,1.1])

    d.slide('Bearing Data A: a separate exploratory protocol',section='SUPPORTING EXPERIMENTS')
    d.bullets(['Five 60-second bearing recordings; resample 51.2 → 44.1 kHz; split into 3-second clips.',
               'Temporal split with guard clips: 65 training, 15 validation, and 10 test clean clips.',
               'White Gaussian noise at nine SNRs from −20 to +20 dB: 585 / 135 / 90 pairs.',
               'Separate PF fine-tuning from pretrained weights; no IDMT checkpoint reuse.',
               'IMCRA–ISSA variants include documented assumed settings and later sensitivity checks.'],gap=.86,size=22)
    d.note('Clips 0–12 train, 13 guard, 14–16 validation, 17 guard, 18–19 test in each recording. Later source-informed settings: Hann STFT 2048/hop512, alpha0=5 beta=.0001, assumed slope s=5 and local frame SNR; fixed alpha sensitivity also tested. This is not the published 18.75-second protocol; sensitivity settings were explored after earlier test results were known.')
    d.finish('Dataset [12] • Machinery paper [1] • IMCRA reference [13]')
    table_slide(d,'Bearing Data A: waveform reconstruction results','tab:data_a',
                '90 three-second, 44.1-kHz white-noise test mixtures',
                'PF beats our adaptive reproduction on 90/90, but beats noisy waveform SNR on only 58/90.',
                'Direct PF Mel MSE: 0.233 (88/90 improve). These are not author-code or matched published results.',16,[3.1,1.25,1.25,1.1])
    table_slide(d,'Detailed reconstruction by test subgroup','tab:groups',
                'Fixed seed-42 PF and FlowSE; normalized log-Mel MSE',
                'FlowSE has lower mean MSE than PF in each listed subgroup.',
                'Subgroup sizes differ; reconstruction improvements do not prove fault preservation.',16,[1.8,.6,1,1,1])
    table_slide(d,'Detailed severity results: all methods and classifier seeds','tab:severity',
                'Accuracy (%), mean ± sample SD; 55 mixtures per SNR',
                'At −18 dB, noisy-trained classifiers have the same mean accuracy on noisy and FlowSE inputs.',
                'Separate unclipped floating-point mixing protocol; primary test results are reported separately.',14,[1.1,.65,1.15,1.15,1.15,1.15])

    # Include the manuscript's complete bibliography, not only citations on the main slides.
    bibs=[]
    for match in re.finditer(r'\\bibitem\{b(\d+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',SOURCE,re.S):
        bibs.append((int(match.group(1)),clean(match.group(2))))
    for start in range(0,len(bibs),5):
        group=bibs[start:start+5]
        d.slide('References'+(' (continued)' if start else ''),section='REFERENCES')
        y=1.85
        for num,text in group:
            d.text(.68,y,11.95,.84,f'[{num}] {text}',15)
            y+=.92
        d.note('Bibliographic entries are transferred from the supplied manuscript. No independent bibliographic verification was performed during conversion.')
        d.finish('Reference numbering follows the supplied manuscript (b1–b19)')

    # Finalize and perform structural checks.
    d.ppt.save(OUT)
    readback=Presentation(OUT)
    assert len(readback.slides)==len(d.items)
    for n,slide in enumerate(readback.slides,1):
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0, (n,shape.name)
            assert shape.left+shape.width<=readback.slide_width+1000,(n,shape.name,'right')
            assert shape.top+shape.height<=readback.slide_height+1000,(n,shape.name,'bottom')
    (ROOT/'slide_manifest.json').write_text(json.dumps(d.items,indent=2,ensure_ascii=False))
    (ROOT/'parsed_manuscript_tables.json').write_text(json.dumps(TABLES,indent=2,ensure_ascii=False))

    # Raster companion PDF generated from the same content/layout, not Office rendering.
    pdf=fitz.open()
    for item in d.items:
        page=pdf.new_page(width=960,height=540)
        page.insert_image(page.rect,filename=str(ROOT/item['preview']))
    pdf.save(ROOT/'presentation_preview.pdf',deflate=True);pdf.close()
    thumbs=[]
    for item in d.items:
        im=Image.open(ROOT/item['preview']).convert('RGB');im.thumbnail((400,225))
        tile=Image.new('RGB',(420,255),'#eeeeee');tile.paste(im,((420-im.width)//2,5))
        ImageDraw.Draw(tile).text((10,234),f"{item['number']:02}  {item['title'][:54]}",fill='black',font=ImageFont.truetype(str(FONT),11))
        thumbs.append(tile)
    columns=4;rows=math.ceil(len(thumbs)/columns)
    sheet=Image.new('RGB',(420*columns,255*rows),'white')
    for i,im in enumerate(thumbs):sheet.paste(im,((i%columns)*420,(i//columns)*255))
    sheet.save(ROOT/'slide_overview.png')
    print(json.dumps({'presentation':str(OUT),'slides':len(d.items),'tables':len(TABLES),
                      'preview':str(ROOT/'presentation_preview.pdf')},indent=2))


if __name__=='__main__':build()
