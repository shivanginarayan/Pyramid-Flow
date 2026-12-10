"""Defense-first presentation: 22 main slides and complete technical backup.

All numerical tables are inherited unchanged from the supplied manuscript.
Native PowerPoint shapes/charts/text are paired with a companion preview.
"""
from pathlib import Path
import io
import json
import math
import re
import shutil
import zipfile

import fitz
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.util import Inches, Pt

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import build_presentation as base

HERE=Path(__file__).resolve().parent
ROOT=HERE/'defense_version'
REPO=HERE.parents[1]
ROOT.mkdir(exist_ok=True)
(ROOT/'assets').mkdir(exist_ok=True)
S=base.SCALE

SPEAKER_NOTES = {
 1: 'My work looks at flow-based denoising of electric-motor recordings, followed by condition classification. I started with Pyramidal Flow and later added FlowSE as an audio-focused comparison. The main question is not just whether I can make a spectrogram closer to a clean target, but whether that helps the next classifier. Replace the author, supervisor, institution, and defense-date placeholders before presenting.',
 2: 'I will explain the problem and my contribution first, then the data and models. After that, I will show reconstruction, classification, noise-robustness, and computation results. I will finish with the main limitation: this dataset does not separate engine identity from operating condition. The main defense has 22 slides; detailed tables and earlier experiments are in backup.',
 3: 'I picked audio because a microphone can record a motor without a sensor attached to it. But it also picks up background sounds. These are actual clean and noisy Mel spectrograms from one held-out test pair, not generated illustrations. The example is the upper-median noisy-MSE pair among the 50 retained minus-6-dB mixtures. It is a good motor mixed with saw noise. Both panels use the same grayscale scale. This shows the problem, not the average result.',
 4: 'The papers I reviewed use several approaches. Some filter the waveform or use an autoencoder before diagnosis. FlowSE is a flow-matching speech model, and PF is a video-generation model. These papers motivate my choices, but their published scores are from different tasks and datasets. In my setup, I needed to check both reconstruction and classification, and compare clean training with direct noisy training. This is a representative literature summary, not a claim that no one has studied the wider problem.',
 5: 'My contribution is adapting these models to paired machinery data and evaluating the complete denoising-and-classification setup. I do not claim to have invented PF, FlowSE, or a new flow architecture. I used controls that ask when denoising adds value, and I included the cases where it did not help. That distinction matters because a lower MSE alone is not enough to justify a more expensive pipeline.',
 6: 'I needed a clean target for every noisy input. IDMT had pure motor recordings, but the separate supplied noisy recordings did not have matched clean targets. I therefore added DataSEC workshop noise. There were 357 selected clean clips and 1,028 retained pairs. The table separates clean clips before filtering from the final pair counts. The 159 test mixtures come from only 55 clean clips, and the longer parent recordings are shared across clip splits. The inferred filtering threshold and exact mixing details are in the backup/source manuscript.',
 7: 'The waveform is converted to a power Mel spectrogram, then log transformed and normalized using clean-training statistics. Either PF or FlowSE denoises that representation. CNN–TCN then predicts good, broken, or heavy load. I also send the noisy representation straight to the classifier. That direct path is important: without it, I cannot tell whether denoising was needed. The denoiser and classifier are trained separately; the pipeline is not jointly optimized end to end.',
 8: 'Flow matching learns a velocity field in representation space. Inference follows that field over several steps. PF was interesting because it uses lower resolution early to reduce video-generation computation. I wanted to see whether that coarse-to-fine idea transferred to motor Mel spectrograms. I added FlowSE because it was already designed for audio and had open-source code. Single-scale does not mean one network evaluation. The two configurations also differ in initialization and training budget, so this does not isolate stage structure alone.',
 9: 'I kept PF’s pretrained transformer and its three spatial stages. I did not use its video VAE. Instead, I converted the waveform to normalized log-Mel and used pixel unshuffle to pack the values into a compatible tensor. The stage sizes shown are packed spatial dimensions, not raw Mel dimensions. The same transformer is reused at each stage. Each stage uses eight Euler updates, for 24 evaluations in total. At inference the model uses noisy input and predictions, never the clean target. I fine-tuned it for ten epochs.',
 10: 'FlowSE has a different flow path. The initial state is Gaussian noise; the noisy motor spectrogram is a separate condition throughout the flow. I changed the model to 128 Mel bands and used a null text token because the recordings have no transcripts. The text-embedding module still exists. I trained this configuration from scratch and did not load the speech checkpoint. The output goes straight to CNN–TCN, so the classification pipeline does not need a vocoder. It uses 24 Euler updates.',
 11: 'The classifier is based on the CNN–TCN design from Liu and colleagues. I adapted it to 128 Mel input channels and three output states, instead of reproducing the published CEEMDAN-based pipeline. I kept its architecture and training hyperparameters fixed across experiments. What changes is the training representation: clean clips, noisy mixtures, or each denoiser’s outputs. The clean protocol has fewer examples; the matched noisy-versus-denoised comparison uses equal mixture IDs and counts. Testing never retrains the classifier.',
 12: 'I separated the evaluation into four questions. MSE measures reconstruction against a known clean target. Accuracy and macro-F1 measure classification. The severity grid and separately recorded noisy data test other noise conditions. Finally, inference time, memory, and parameter counts measure cost. I used validation-selected checkpoints and repeated classifier seeds. The seed-42 denoisers are fixed for the primary classifier comparisons; denoiser-training repetitions are reported separately. Seed variation is not uncertainty across independent motors.',
 13: 'On the primary test set, the noisy-input MSE was 2.762. The small CNN reduced it to 0.559, PF to 0.472, and FlowSE to 0.116. That is about a 95.8 percent reduction for this FlowSE run. Both flow models improved every test mixture on Mel MSE. These are normalized spectrogram errors, not waveform SNR or a perceptual audio-quality measure. The complete baseline table, including the poor Wiener-filter result, is in backup. The next question is whether these representations still support condition classification.',
 14: 'Here the classifier was trained only on distinct clean clips. Its mean noisy-input accuracy dropped to 59.33 percent. The CNN denoiser increased it to 85.74 percent, PF to 97.48 percent, and FlowSE to 100 percent. I did not retrain the classifiers for each test input type. The gain for FlowSE is 40.67 percentage points. These means are across three classifier seeds; full standard deviations are in backup. The denoiser itself was trained on representative noisy-clean pairs, so the full pipeline is not noise-unseen.',
 15: 'This is the strongest control on the previous result. I trained and tested CNN–TCN on matching representations, with the same mixture IDs and counts. Direct noisy training already reached 100 percent accuracy on this test set. The FlowSE pipeline matched that result but did not improve it. PF and the CNN pipelines were also near ceiling. I therefore cannot claim denoising is necessary whenever labelled representative noisy training data are available. These matched-pipeline numbers are different from feeding outputs to a noisy-trained classifier.',
 16: 'I then tested stronger noise without retraining the models. Each SNR uses the same 55 clean sources and assigned noise excerpts. FlowSE helps the clean-trained classifier substantially under strong interference. For the noisy-trained classifier, the gain is smaller: at minus 12 dB it increases the mean from 96.97 to 100 percent, while at minus 18 dB raw noisy and FlowSE both average 81.82 percent. This separate grid uses unclipped floating-point mixing with fixed clean amplitude, so it should not be treated as an identical extension of the original peak-controlled 159-mixture test.',
 17: 'The supplied IDMT noisy recordings are a different evaluation condition, but they still use the same engine groups. I split 27 recordings into 2,021 complete three-second clips. For clean-trained classifiers, FlowSE changes mean accuracy from 97.64 to 99.49 percent, while PF reduces it to 85.37 percent and has large classifier-seed variation. The noisy-trained results are all near ceiling. Some noise was replayed through speakers. There are no matched clean targets, so I report classification rather than MSE or waveform SNR. Clips within recordings are correlated.',
 18: 'The small CNN matters because it is much cheaper. It takes about 0.33 milliseconds per clip, compared with 398.36 for FlowSE and 485.90 for PF in the measured settings. Yet its matched-pipeline accuracy is already 99.79 percent. FlowSE gives better reconstruction, but that benefit has to be weighed against cost. These are resident-GPU denoiser timings on an A100, not complete pipeline runtimes. PF uses bfloat16; the others use float32. PF’s memory includes its frozen text encoder, while the transformer parameter count excludes that encoder.',
 19: 'I repeated denoiser training with seeds 7, 42, and 123. Mean test MSE was 0.454 for PF and 0.113 for FlowSE; every mixture improved in every run. This supports repeatability within this setup. It does not add independent machines or remove the confounding. There is also a documented PF implementation difference: the later runs preserve training random state through validation, while the historical seed-42 run reset it. They are therefore not strictly seed-only repetitions. The crossed denoiser/classifier results are in backup.',
 20: 'The main finding is conditional. Denoising helps the clean-trained classifier and some supporting PF anomaly detectors, but it does not always help. Direct noisy training reaches ceiling, PF can reduce recorded-noise classification, and the FISHER-based anomaly score worsens after PF. The supporting anomaly results use PF, not FlowSE, and their reference protocols differ. I would not combine all these rows into one architecture-only ranking. The useful lesson is that reconstruction quality and downstream usefulness must both be checked.',
 21: 'This is the largest limitation. Each selected operating condition is associated with a different engine group. A classifier could partly learn engine or recording characteristics instead of a fault-related pattern. The clip split also shares longer parent recordings. More random seeds do not fix either issue. The dataset states were created through operating changes and do not establish independently verified physical faults on unseen motors. The recorded-noise test still uses the same groups. Independent motors and sessions are needed for a stronger generalization claim.',
 22: 'My study adds a working adaptation of two flow models to machinery Mel denoising, a controlled comparison of classifier training conditions, and a quality-versus-cost evaluation. FlowSE performs strongly in the tested clean-trained pipeline, but direct noisy training is a strong alternative and the small CNN is much cheaper. I would extend the evaluation to independent motors and sessions before making a broader fault-diagnosis claim. Thank you. The remaining slides are backup tables, architecture figures, supporting protocols, and references for questions.',
}


class DefenseDeck(base.Deck):
    def slide(self,title,section='METHOD',subtitle=None):
        self.slide_obj=self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.canvas=Image.new('RGB',(round(base.W*S),round(base.H*S)),'white')
        self.draw=ImageDraw.Draw(self.canvas)
        self.entry={'title':title,'section':section,'notes':[]}
        self.text(.58,.29,11.8,.26,section,11,bold=True,color='666666')
        self.text(.58,.77,12.12,.86,title,29,bold=True)
        if subtitle:self.text(.62,1.64,12.0,.48,subtitle,17,color='555555')
        return self.slide_obj

    def panel(self,x,y,w,h,fill='F3F3F3',border=None):
        p=self.slide_obj.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
        p.fill.solid();p.fill.fore_color.rgb=RGBColor.from_string(fill)
        if border:p.line.color.rgb=RGBColor.from_string(border);p.line.width=Pt(.8)
        else:p.line.fill.background()
        self.draw.rectangle((x*S,y*S,(x+w)*S,(y+h)*S),fill='#'+fill,outline=('#'+border) if border else None,width=1)
        return p

    def card(self,x,y,w,h,kicker,body,size=22):
        self.panel(x,y,w,h)
        self.text(x+.23,y+.20,w-.46,.45,kicker,14,bold=True,color='555555')
        self.text(x+.23,y+.86,w-.46,h-1.04,body,size,bold=False)

    def node(self,x,y,w,h,label,size=20,fill='FFFFFF'):
        self.panel(x,y,w,h,fill,'333333')
        self.text(x+.12,y+.12,w-.24,h-.24,label,size,bold=True,align='center')

    def arrow(self,x1,y1,x2,y2):
        p=self.slide_obj.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
        p.line.color.rgb=RGBColor(30,30,30);p.line.width=Pt(1.3)
        from pptx.oxml.xmlchemy import OxmlElement
        tail=OxmlElement('a:tailEnd');tail.set('type','triangle');p.line._get_or_add_ln().append(tail)
        self.draw.line((x1*S,y1*S,x2*S,y2*S),fill='#222222',width=3)
        angle=math.atan2(y2-y1,x2-x1);length=.085
        points=[(x2*S,y2*S)]
        for sign in (-1,1):
            points.append(((x2-length*math.cos(angle)+sign*.045*math.sin(angle))*S,
                           (y2-length*math.sin(angle)-sign*.045*math.cos(angle))*S))
        self.draw.polygon(points,fill='#222222')

    def image_file(self,path,x,y,w,h):
        with Image.open(path) as im:
            ratio=min(w/im.width,h/im.height);iw=im.width*ratio;ih=im.height*ratio
            xx=x+(w-iw)/2;yy=y+(h-ih)/2
            self.slide_obj.shapes.add_picture(str(path),Inches(xx),Inches(yy),width=Inches(iw),height=Inches(ih))
            self.canvas.paste(im.convert('RGB').resize((round(iw*S),round(ih*S)),Image.Resampling.LANCZOS),(round(xx*S),round(yy*S)))

    def bars(self,cats,series,x,y,w,h,metric,maxval,label_format='0.00'):
        data=CategoryChartData();data.categories=cats
        for name,values in series:data.add_series(name,values)
        shape=self.slide_obj.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(x),Inches(y),Inches(w),Inches(h),data)
        chart=shape.chart;chart.has_legend=len(series)>1
        if chart.has_legend:
            chart.legend.position=XL_LEGEND_POSITION.BOTTOM;chart.legend.include_in_layout=False
            chart.legend.font.size=Pt(15)
        chart.value_axis.minimum_scale=0;chart.value_axis.maximum_scale=maxval
        chart.value_axis.tick_labels.font.size=Pt(14)
        chart.category_axis.tick_labels.font.size=Pt(16)
        chart.value_axis.has_major_gridlines=True
        chart.value_axis.tick_labels.number_format='0.0' if maxval<10 else '0'
        chart.value_axis.has_title=True;chart.value_axis.axis_title.text_frame.text=metric
        chart.plots[0].has_data_labels=True
        dl=chart.plots[0].data_labels;dl.position=XL_LABEL_POSITION.OUTSIDE_END
        dl.number_format=label_format;dl.font.size=Pt(14)
        shades=['111111','AAAAAA','666666','D0D0D0']
        for i,ser in enumerate(chart.series):
            if len(series)>1:
                ser.format.fill.solid();ser.format.fill.fore_color.rgb=RGBColor.from_string(shades[i])
            else:
                for j,p in enumerate(ser.points):
                    p.format.fill.solid();p.format.fill.fore_color.rgb=RGBColor.from_string(shades[j%4])
        fig,ax=plt.subplots(figsize=(w,h),dpi=S)
        xx=np.arange(len(cats));width=.68/len(series)
        for i,(name,values) in enumerate(series):
            colors=['#'+shades[i]]*len(cats) if len(series)>1 else ['#'+shades[j%4] for j in range(len(cats))]
            positions=xx+(i-(len(series)-1)/2)*width
            bars=ax.bar(positions,values,width=width,color=colors,label=name)
            for b,value in zip(bars,values):
                label=f'{value:.3f}' if maxval<10 else f'{value:.2f}'
                ax.text(b.get_x()+b.get_width()/2,value+maxval*.018,label,ha='center',va='bottom',fontsize=11)
        ax.set_xticks(xx,cats);ax.set_ylim(0,maxval);ax.set_ylabel(metric,fontsize=12)
        ax.tick_params(labelsize=12);ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='.88',linewidth=.5);ax.set_axisbelow(True)
        if len(series)>1:ax.legend(loc='lower center',bbox_to_anchor=(.5,-.24),ncol=len(series),frameon=False,fontsize=11)
        fig.subplots_adjust(left=.12,right=.99,top=.95,bottom=.26 if len(series)>1 else .15)
        buf=io.BytesIO();fig.savefig(buf,format='png');plt.close(fig);buf.seek(0)
        self.canvas.paste(Image.open(buf).convert('RGB'),(round(x*S),round(y*S)))

    def takeaway(self,text):
        self.panel(.58,6.02,12.12,.57,'EDEDED')
        self.text(.78,6.13,11.72,.35,text,18,bold=True)

    def finish(self,footer=''):
        n=len(self.items)+1
        if n in SPEAKER_NOTES:
            self.note(SPEAKER_NOTES[n])
        self.text(.60,7.00,11.55,.23,footer or 'Flow-based denoising of machinery audio | Defense draft',10,color='666666')
        self.text(12.05,7.00,.65,.23,str(n),10,color='666666',align='right')
        self.rule(.58,6.87,12.12)
        self.entry['number']=n
        path=ROOT/'previews'/f'slide_{n:02}.png';path.parent.mkdir(exist_ok=True)
        self.canvas.save(path);self.entry['preview']=str(path.relative_to(ROOT));self.items.append(self.entry)


def real_example():
    manifest=pd.read_csv(REPO/'finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv')
    subset=manifest[(manifest.split=='test')&(manifest.snr_db==-6)]
    measured=[]
    for row in subset.itertuples():
        pair=torch.load(row.tensor_path,map_location='cpu',weights_only=True)
        measured.append((float((pair['noisy']-pair['clean']).square().mean()),row.pair_id,row))
    measured.sort(key=lambda x:(x[0],x[1]))
    mse,pair_id,row=measured[len(measured)//2]
    pair=torch.load(row.tensor_path,map_location='cpu',weights_only=True)
    images=[pair['clean'].numpy(),pair['noisy'].numpy()]
    lo=min(float(np.percentile(a,1)) for a in images);hi=max(float(np.percentile(a,99)) for a in images)
    fig,axes=plt.subplots(1,2,figsize=(9.7,3.0),dpi=180,sharey=True)
    for ax,a,label in zip(axes,images,['Clean target','Noisy mixture: −6 dB']):
        ax.imshow(a,origin='lower',aspect='auto',extent=[0,3,0,128],cmap='gray',vmin=lo,vmax=hi)
        ax.set_title(label,fontsize=15,pad=10);ax.set_xlabel('Time (s)',fontsize=12)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mel band',fontsize=12)
    fig.tight_layout(pad=1.4)
    out=ROOT/'assets'/'real_clean_noisy_example.png';fig.savefig(out,facecolor='white');plt.close(fig)
    meta={'pair_id':int(pair_id),'state':row.state,'noise':row.noise_class,'input_snr_db':-6,
          'noisy_mse':mse,'selection':'Upper median noisy-MSE pair among the 50 retained −6 dB test mixtures',
          'source_tensor':str(row.tensor_path),'display':'Shared grayscale limits; 1st/99th-percentile range'}
    (ROOT/'assets'/'example_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    return out,meta


def main():
    example,meta=real_example()
    d=DefenseDeck()
    # 01. A genuine defense cover; do not invent a supervisor or university.
    d.slide('Flow-Based Denoising of Machinery Audio',section='MASTER’S THESIS DEFENSE | DRAFT')
    d.text(.65,1.82,11.5,.70,'For condition classification',34,bold=True)
    d.text(.68,3.02,8.7,.70,'Can denoising help a classifier recognize\na motor’s operating condition?',25)
    d.text(.68,4.45,8.5,1.14,'Author Name\nDepartment and Institution\nSupervisor: [Name]  |  Defense date: [Date]',18,color='555555')
    d.panel(10.12,2.12,2.53,3.45)
    d.text(10.35,2.41,2.04,.40,'STUDY',13,bold=True,color='555555')
    d.text(10.35,3.07,2.04,2.10,'PF\nFlowSE\nCNN–TCN',28,bold=True)
    d.note('Replace all personal and institutional placeholders. This is a defense-oriented account of the supplied manuscript, not a claim that a degree or thesis has already been approved.')
    d.finish('Paired IDMT–DataSEC recordings | Reproducible denoising and classification experiments')

    # 02. Roadmap anchors the argument, not a list of every experiment.
    d.slide('The question behind this work',section='01 | PROBLEM AND CONTRIBUTION')
    d.text(.75,1.98,11.8,1.16,'When does cleaning the audio help\nmachinery condition classification?',32,bold=True)
    for x,label,body in [( .65,'01  PROBLEM','Why motor audio\nand why noise matters'),(3.83,'02  METHOD','Two flow models\none classifier design'),(7.01,'03  EVIDENCE','Quality, classification\nand compute cost'),(10.19,'04  SCOPE','What the results\ndo and do not show')]:
        d.card(x,4.10,2.52,1.65,label,body,18)
    d.note('Suggested 20-minute route: problem and contribution ~4 minutes, method ~5 minutes, results ~8 minutes, interpretation and limitations ~3 minutes. Supporting tables and original diagrams are after the main deck.')
    d.finish()

    # 03. Real observations, not fabricated waveform/spectrogram art.
    d.slide('Motor sound is useful, but the microphone also records the workshop',section='01 | PROBLEM AND CONTRIBUTION')
    d.image_file(example,.65,2.10,8.70,3.5)
    d.card(9.55,2.12,3.12,3.5,'WHY I PICKED AUDIO','Non-contact recording\n\nUseful condition patterns\n\nBackground noise comes with it',20)
    d.takeaway('I need to remove interference without removing the useful motor information.')
    d.note('Actual held-out normalized Mel pair, not a schematic. '+json.dumps(meta)+'. Shared grayscale scale. This is an illustrative input example, not proof of average denoising or classification performance. Audio is one monitoring option, not a demonstrated replacement for other sensors.')
    d.finish(f"Actual test pair {meta['pair_id']} | {meta['state']} motor + {meta['noise']} | −6 dB | IDMT [6], DataSEC [7]")

    # 04. Representative work, scoped rather than asserting a universal gap.
    d.slide('Existing work does not answer my full evaluation question',section='01 | PROBLEM AND CONTRIBUTION')
    d.table([['Approach in reviewed work','What it provides','What I still need to test'],
             ['Spectral filtering / autoencoders [1–3]','Denoising before diagnosis','A controlled flow-model comparison'],
             ['FlowSE: speech enhancement [4]','Audio-focused flow matching','Transfer to motor sound and classification'],
             ['PF: video generation [5]','Shared coarse-to-fine flow','Whether a video-sized model helps this audio task']],
            x=.65,y=2.00,w=12.0,h=2.70,size=20,widths=[1.5,1.3,1.6])
    d.text(.78,5.08,11.8,.65,'My question is not only “which output has lower MSE?”\nIt is also “when does that output help the classifier?”',23,bold=True)
    d.note('Representative work from the manuscript, not an exhaustive current-state-of-the-art review. Anomaly detection and supervised condition classification are distinct. Published percentages from different datasets are not treated as direct baselines.')
    d.finish('Literature basis: Liu et al. [1], autoencoder studies [2, 3], FlowSE [4], PF [5]')

    # 05. Explicit contribution and boundaries are essential in a defense.
    d.slide('My contribution is the machinery adaptation and controlled study',section='01 | PROBLEM AND CONTRIBUTION')
    d.card(.65,2.12,3.82,3.45,'ADAPT','Apply PF and FlowSE to paired machinery log-Mel spectrograms.',24)
    d.card(4.76,2.12,3.82,3.45,'COMPARE','Separate clean-trained, noisy-trained, and denoised-trained classification.',23)
    d.card(8.87,2.12,3.82,3.45,'TEST THE LIMITS','Repeat seeds and check stronger noise, recorded noise, and GPU cost.',23)
    d.takeaway('I am evaluating existing flow models in a machinery pipeline, not claiming a new flow architecture.')
    d.note('Claim only the implemented adaptations and controlled empirical comparisons. Simply joining a denoiser and classifier is not presented as proof of algorithmic novelty. The existing noisy-training and CNN-denoiser controls are central, including negative findings.')
    d.finish()

    # 06. Numbers have a hierarchy; show independent clip count as well as mixtures.
    d.slide('Paired targets made IDMT a practical choice',section='02 | DATA AND METHOD')
    for x,number,label in [(.70,'357','selected clean clips'),(4.87,'1,028','retained noisy–clean pairs'),(9.04,'55','held-out clean test clips')]:
        d.text(x,2.07,3.55,.77,number,42,bold=True)
        d.text(x,2.94,3.55,.65,label,20)
    d.table([['Split','Clean clips, before filtering','Retained pairs'],['Train','248','711'],['Validation','54','158'],['Test','55','159']],
            x=.70,y=3.94,w=7.30,h=1.77,size=18,widths=[1,1.7,1.2])
    d.text(8.48,3.91,4.03,1.85,'Five workshop-noise categories\n\nSNRs: −6, 0, +6 dB\n\nThree-second clips at 44.1 kHz',19)
    d.takeaway('The supplied noisy IDMT recordings have no matched clean targets, so I created synthetic pairs.')
    d.note('Category assigned in a repeating sequence; seeded file/crop selection; the same crop reused at all three SNRs, not a full category cross product. Initial 1,071 pairs; 43 excluded, all common gain below .25. Filter script was not retained, so threshold is inferred. Clip splits share parent recordings and engine groups; noise files are split-disjoint.')
    d.finish('IDMT [6] + DataSEC [7] | Clean clips and noise files split before mixing')

    # 07. An editable method diagram, not a small paper screenshot.
    d.slide('One frontend, alternative denoisers, one classifier architecture',section='02 | DATA AND METHOD')
    d.node(.65,2.42,2.35,1.04,'Noisy waveform\n44.1 kHz')
    d.node(3.39,2.42,2.55,1.04,'Normalized log-Mel\n128 × 259')
    d.node(6.50,2.42,2.35,1.04,'PF or FlowSE\nseparate paths')
    d.node(9.42,2.42,3.22,1.04,'CNN–TCN\nGood / Broken / Heavy load')
    for a,b in [(3,3.39),(5.94,6.50),(8.85,9.42)]:d.arrow(a,2.94,b,2.94)
    d.arrow(4.66,3.46,4.66,4.36);d.arrow(4.66,4.36,11.03,4.36);d.arrow(11.03,4.36,11.03,3.46)
    d.text(5.40,4.48,5.80,.58,'Direct noisy-input comparison',20)
    d.text(.75,5.31,11.8,.45,'Mel extraction → log → fixed training normalization. No waveform inversion is needed for classification.',19)
    d.note('The classifier and denoiser are not trained end-to-end. Different training protocols produce separate classifiers with the same architecture. The direct noisy path compares performance without denoising. FFT2048/hop512/128 power Mel bands, log(Mel+1e-6), global training mean/std.')
    d.finish('Main evaluation operates in normalized log-Mel space')

    # 08. Model selection rationale precedes architecture details.
    d.slide('Why flow matching—and why these two models?',section='02 | DATA AND METHOD')
    d.text(.75,1.98,11.8,.66,'Flow matching learns a velocity field; inference follows it over several steps.',23,bold=True)
    d.card(.65,3.00,5.88,2.59,'PYRAMIDAL FLOW','Lower resolution early to save video-generation compute.\nI tested the coarse-to-fine idea on motor spectrograms.',23)
    d.card(6.80,3.00,5.88,2.59,'FLOWSE','An open-source speech model.\nI added an audio-focused, single-scale comparison.',24)
    d.takeaway('A flow model is not automatically faster or better; those are questions for the experiment.')
    d.note('PF was developed to reduce video-generation computation using lower resolutions early. FlowSE is Wang et al. Interspeech 2025, not another similarly named model. Both use multiple evaluations; single-scale does not mean one forward pass. Original weights/configs and objectives differ, preventing an architecture-only causal conclusion.')
    d.finish('PF [5] | FlowSE [4] | Both tested on the same stored machinery pairs')

    # 09. PF adaptation: retained versus modified is immediately visible.
    d.slide('PF keeps three stages but bypasses the video VAE',section='02 | DATA AND METHOD')
    d.text(.78,1.97,11.7,.45,'Waveform → log-Mel → pad → pixel-unshuffle packing',22,bold=True)
    d.node(1.20,2.82,2.10,.85,'Coarse\n8 × 18',22)
    d.node(5.04,2.66,2.10,1.17,'Middle\n16 × 36',22)
    d.node(9.00,2.49,2.10,1.50,'Fine\n32 × 72',22)
    d.arrow(3.30,3.25,5.04,3.25);d.arrow(7.14,3.25,9.0,3.25)
    d.text(1.16,4.28,9.98,.48,'One shared pretrained transformer • 8 Euler steps per stage',23,bold=True,align='center')
    d.text(.78,5.10,5.7,.65,'Retained: spatial pyramid + transformer\nChanged: direct Mel input + paired noisy start',18)
    d.text(7.18,5.10,5.1,.65,'10 epochs • AdamW • learning rate 10⁻⁵\n1.972B transformer parameters',18)
    d.note('Stage sizes are packed spatial dimensions, not raw Mel bands/time frames. Packed input16x1x32x72, one temporal slice. Earlier training endpoints partially clean; final endpointclean. Inference estimates clean components and mixes with observed noisy next scale. No video VAE encoder/decoder. Fixed frozen text encoder, machinery audio. BF16 batch3; validation uses156/158 due drop_last. Local adaptation, not an exact original probability-path reproduction.')
    d.finish('PF adaptation based on [5] | Detailed stages, objective, and original figure in backup')

    # 10. Distinguish observation conditioning from Gaussian integration state.
    d.slide('FlowSE conditions on noisy Mel while starting from Gaussian noise',section='02 | DATA AND METHOD')
    d.node(.72,2.26,2.75,.81,'Current flow state Z(t)',20)
    d.node(.72,3.36,2.75,.81,'Noisy motor Mel Y',20)
    d.node(.72,4.46,2.75,.81,'Null text token',20)
    d.node(4.36,3.02,3.12,1.52,'Conditional DiT\n22 blocks\n128 Mel bands',23)
    d.node(8.48,3.02,3.98,1.52,'Predicted velocity\n24 Euler updates\n→ denoised Mel',23)
    for yy in [2.665,3.765,4.865]:d.arrow(3.47,yy,4.36,3.77)
    d.arrow(7.48,3.77,8.48,3.77)
    d.text(4.38,5.12,8.03,.57,'Random initialization • No speech checkpoint • No vocoder',20,bold=True)
    d.takeaway('Gaussian noise is the starting state; the noisy recording stays available as a condition.')
    d.note('Gaussian state at t=0, interpolated with cleanX at training; targetX-epsilon. Null text embedding module remains; it is not deleted. Original24kHz100band speech model adapted to stored44.1kHz128bandnormalizedpairs. AdamW7.5e-5,effectivebatch3,validationearlystop max50patience10;seed42 completes21epochs. No classifier-freeguidance. One velocityevaluation perEulerupdate.')
    d.finish('FlowSE adaptation based on [4] | 335.88M parameters | Architecture and initialization differ from PF')

    # 11. A readable classifier schematic and training regimes on the same slide.
    d.slide('CNN–TCN tests whether condition information remains useful',section='02 | DATA AND METHOD')
    d.node(.70,2.30,3.34,1.05,'3 Conv1d blocks\n32 → 64 → 128 channels',21)
    d.node(4.57,2.30,3.34,1.05,'2 residual TCN blocks\n128 → 64; dilation 1, 2',21)
    d.node(8.44,2.30,4.10,1.05,'Average pooling + linear head\n3 operating states',21)
    d.arrow(4.04,2.825,4.57,2.825);d.arrow(7.91,2.825,8.44,2.825)
    for x,kicker,body in [(.70,'CLEAN-TRAINED','248 clean training clips'),(4.79,'NOISY-TRAINED','711 fixed noisy mixtures'),(8.88,'DENOISED-TRAINED','711 denoiser outputs')]:
        d.card(x,4.10,3.65,1.45,kicker,body,20)
    d.takeaway('The architecture stays fixed; I change what the classifier sees during training.')
    d.note('Paper-inspired architecture basedLiu[1] withMelinputs notCEEMDANIMFs,localresidualpadding/dropoutchoices. Kernel3,threeMaxPool2,weightnormcausalTCNdropout.5,globalavg64Linear3,187619parameters. Adam3e-4batch32max500patience10,validationmacroF1/lossselection,seeds7/42/123. Differenttraining counts forclean/noisy are disclosed; matchednoisy/denoisedcontrols useequalIDs/counts.')
    d.finish('Classifier adapted from Liu et al. [1] | Frozen during test evaluation')

    # 12. Defense committees need controls and units of repetition explicitly.
    d.slide('The evaluation separates four questions',section='03 | EXPERIMENTS AND RESULTS')
    for x,y,k,b in [(.65,2.06,'Q1  RECONSTRUCTION','Is denoised Mel closer to the clean target?'),(6.80,2.06,'Q2  CLASSIFICATION','Does CNN–TCN predict the condition correctly?'),(.65,4.12,'Q3  NOISE ROBUSTNESS','What changes under stronger or separately recorded noise?'),(6.80,4.12,'Q4  COMPUTE COST','How much time, GPU memory, and model size are needed?')]:
        d.card(x,y,5.88,1.65,k,b,22)
    d.note('MSEmeannormalizedMel;accuracy/macroF1/recall. Mainclassificationfixseed42denoisers,repeat3classifierseeds. Additional3denoiserseeds separate. 159mixtures55clipsnot159independentmotors. Severity275pairsfixedcleanamplitudeunclippedfloats differs originalpeakcontrolledmixtures. Recorded2021clips27filesno cleanmatches. ResourcesresidentGPU30clips3warmupsA10080GB,notfullpipelineruntime.')
    d.finish('Same held-out mixture IDs • Validation-based checkpoints • Classifier seeds 7, 42, 123')

    # 13. Quality result as evidence with a visible control.
    d.slide('FlowSE has the lowest reconstruction error in this comparison',section='03 | EXPERIMENTS AND RESULTS')
    d.bars(['Noisy','CNN','PF','FlowSE'],[('MSE',[2.762,.559,.472,.116])],.70,2.04,8.25,3.74,'Normalized log-Mel MSE',3.20,'0.000')
    d.text(9.25,2.66,3.30,.90,'95.8%',40,bold=True)
    d.text(9.25,3.66,3.30,1.28,'reduction in mean MSE\nfor seed-42 FlowSE',22)
    d.takeaway('Both flow models improve all 159 test mixtures on this metric; classification is a separate test.')
    d.note('Originalcheckpoints:Noisy2.761666,PF.4719995,FlowSE.1160732,CNN.559. Allbaselinesandexactmanuscriptvaluesbackup. ResultsnotwaveformSNRorperceptualquality. Architecture,initialization,trainingbudgetdiffer. AdditionalPFseedsreportedseparately;do not mixmeanseed0.454withoriginal0.472.')
    d.finish('Primary test set: 159 mixtures | Seed-42 denoisers | Lower MSE is better')

    # 14. Classifier benefit with the relevant baseline and honest uncertainty.
    d.slide('Denoising helps when the classifier was trained on clean audio',section='03 | EXPERIMENTS AND RESULTS')
    d.bars(['Noisy','CNN','PF','FlowSE'],[('Accuracy',[59.33,85.74,97.48,100])],.70,2.02,8.25,3.78,'Accuracy (%)',112)
    d.text(9.20,2.55,3.35,1.0,'+40.67',38,bold=True)
    d.text(9.20,3.60,3.35,1.37,'percentage points\nNoisy → FlowSE',23)
    d.takeaway('This tests a clean-trained classifier facing noisy input—not a pipeline that never saw training noise.')
    d.note('Mean±sampleSDacrossclassifierseeds:raw59.33±7.58,CNN85.74±4.76,PF97.48±.63,Flow100±0;cleanreference100. Denoiser learned frompairednoisycleantraining. Alltestinputs evaluatefrozenclassifiers. Errorbarsnotdrawn;completeSDandmacroF1tableinbackup. No independentmotorCI.')
    d.finish('Mean over three classifier seeds; full SD and macro-F1 in backup | Same seed-42 denoisers')

    # 15. Do not bury the result that constrains the proposed pipeline claim.
    d.slide('Direct noisy training is a strong alternative',section='03 | EXPERIMENTS AND RESULTS')
    d.text(.75,2.02,11.8,.58,'Matched training and test inputs',23,bold=True)
    d.bars(['Noisy','CNN output','PF output','FlowSE output'],[('Accuracy',[100,99.79,99.16,100])],.78,2.72,11.75,2.99,'Accuracy (%)',113)
    d.takeaway('FlowSE matches direct noisy training here; it does not improve the 100% baseline.')
    d.note('Eachclassifiertrainedandtestedonmatchingrepresentation711train158val159test,3classifierseeds,originalseed42denoisers. MatchedPF99.16±.36CNN99.79±.36notnoisytrainedcrossevalPF99.79CNN98.74. Keepseparate. Cleancount248fewertrainingexamples. Allmeansprimarysetnearceiling.')
    d.finish('Equal training/validation mixture IDs and counts | Mean across three classifier seeds')

    # 16. Stress condition is visual and has an explicit inference limitation.
    d.slide('Under stronger noise, classifier training still changes the answer',section='03 | EXPERIMENTS AND RESULTS')
    rows=base.TABLES['tab:severity'][1:];cats=['−18','−12','−6','0','+6']
    names=['Noisy','CNN','PF','FlowSE']
    means=lambda rs,c:[float(r[c].split('±')[0]) for r in rs]
    d.text(.83,2.04,5.60,.41,'Clean-trained classifier',22,bold=True)
    d.text(7.05,2.04,5.60,.41,'Noisy-trained classifier',22,bold=True)
    d.chart(cats,[(n,means(rows[:5],i+2)) for i,n in enumerate(names)],.70,2.62,5.75,3.22,line=True)
    d.chart(cats,[(n,means(rows[5:],i+2)) for i,n in enumerate(names)],6.90,2.62,5.75,3.22,line=True)
    d.takeaway('At −18 dB, noisy-trained models average 81.82% on both raw noisy and FlowSE inputs.')
    d.note('55samecleanclipsperSNR,275pairsunclippedfloatmixingconstantcleanamplitude.No newtrainingorsplitchange.Outsideoriginalrangeat-18/-12. Means3classifiers;fixedseed42denoisers. XaxisSNRdB. FullSDtablebackup. The benefitisnotuniversal,includingmatchedmeanatstrongestnoise.')
    d.finish('Separate severity grid | Same 55 sources at each SNR | SNR axis in dB')

    # 17. Keep the real-recording evaluation but do not claim independent motors.
    d.slide('Recorded IDMT noise gives a smaller gain—and a PF failure case',section='03 | EXPERIMENTS AND RESULTS')
    d.bars(['Noisy','PF','FlowSE'],[('Clean-trained',[97.64,85.37,99.49]),('Noisy-trained',[99.65,99.70,99.69])],.70,2.02,9.25,3.83,'Accuracy (%)',114)
    d.text(10.18,2.52,2.42,.78,'2,021',35,bold=True)
    d.text(10.18,3.46,2.42,1.58,'clips from\n27 recordings\n\nSame engine groups',18)
    d.takeaway('FlowSE is more consistent here, but these recordings do not test unseen motors.')
    d.note('CleancnnPFSD12.58 accuracyindividual77.09,99.85,79.17. Flowsclean99.49±.23fromraw97.64±2.69,improves2seedslightlyworse1. Noisetrainedallnearceilingdifferencesnoassertstatisticalbenefit. Recordednomatchedclean=>noMSE/SNR. Sameenginegroups,someambiencewhiteplayedonspeakers,talkingstress. Correlatedclips. FullSDmacrotablebackup.')
    d.finish('Existing frozen models | No paired clean targets | Means across three classifier seeds')

    # 18. Compute/quality tradeoff without making near-ceiling gains look large.
    d.slide('Better reconstruction comes with a large cost over the small CNN',section='03 | EXPERIMENTS AND RESULTS')
    cards=[(.65,'SMALL CNN','0.33 ms','0.028 GiB','0.0745M parameters','Matched accuracy: 99.79%'),
           (4.76,'FLOWSE','398.36 ms','1.286 GiB','335.88M parameters','Matched accuracy: 100%'),
           (8.87,'PF','485.90 ms','12.923 GiB','1,972.06M parameters','Matched accuracy: 99.16%')]
    for x,kicker,time,memory,params,accuracy in cards:
        d.panel(x,2.13,3.82,3.45)
        d.text(x+.23,2.37,3.35,.38,kicker,15,bold=True,color='555555')
        d.text(x+.23,3.02,3.35,.65,time,30,bold=True)
        d.text(x+.23,3.94,3.35,1.30,memory+'\n'+params+'\n'+accuracy,18)
    d.takeaway('The small CNN is a serious baseline, especially when classification is already near 100%.')
    d.note('SameA10080GB30orderedclips3warmupsresidentGPUinputtooutput,noI/O/loading/frontend/classifier. PFbf16FlowandCNNfp32. PFparametersexcludefrozentextencoderbutmemoryincludesit. Flow21completedepochsPF10CNN50. Comparetestedconfigurationsnotpurearchitecturecost. Resourcesseed42fixed.')
    d.finish('Denoiser inference only | Same 30 clips | Precision and resident text encoder disclosed')

    # 19. Repeated seeds in a readable form rather than a dense crossed table.
    d.slide('Repeated training supports the reconstruction result',section='03 | EXPERIMENTS AND RESULTS')
    d.card(.65,2.18,5.88,2.72,'PF: THREE DENOISER RUNS','Mean MSE\n0.454 ± 0.017\n\n159/159 improved in every run',27)
    d.card(6.80,2.18,5.88,2.72,'FLOWSE: THREE DENOISER RUNS','Mean MSE\n0.113 ± 0.003\n\n159/159 improved in every run',27)
    d.text(.78,5.14,11.8,.64,'Denoiser seeds and classifier seeds are separate factors. They do not create new independent test data.',20)
    d.takeaway('Three training runs help assess repeatability; they do not resolve the dataset’s engine confounding.')
    d.note('PFseeds7.4502129,42.4719995,123.4389451;Flow.1140813,.1160732,.1102507. SDsample. RepeatPFcodepreservesRNGduringvalidationwhilehistorical42resetsit,soPFnotstrictseed-onlyreplications. Fullcrosseddenoiser/classifiertablebackup;Flowall100,testsetfixed.')
    d.finish('Denoiser seeds 7, 42, 123 | Same 159 mixtures | Validation-RNG difference disclosed for PF')

    # 20. Synthesis, not another results table.
    d.slide('The useful result is conditional—not “denoising always wins”',section='04 | INTERPRETATION AND CONCLUSION')
    d.card(.65,2.14,5.88,3.43,'WHERE IT HELPED','Clean-trained classifier + noisy input\n\nFlowSE under strong added noise\n\nSome PF-based anomaly detectors',23)
    d.card(6.80,2.14,5.88,3.43,'WHERE IT DID NOT','Noisy-trained classifier at ceiling\n\nPF on some recorded-noise tests\n\nFrozen FISHER anomaly scores',23)
    d.takeaway('Reconstruction quality and condition information are related, but they are not interchangeable.')
    d.note('Anomalyresultsare supportingPFonlynotFlowSE. FISHERadapternegativeAUROC.828→.355,ASDKitimproves.953→1mixlevelbutbothsourceAUC1. No perdetectorarchitecture-onlyclaim. Cleannoisytrainingmismatchdoesnotmeandenoisersuntrainedonnoise. Thispointanswerscontributionwithoutoverclaimingstateoftheart.')
    d.finish('Positive and negative findings are both part of the contribution')

    # 21. Visually foreground the most important validity issue.
    d.slide('The main validity limit is engine–condition confounding',section='04 | INTERPRETATION AND CONCLUSION')
    for x,k,b in [(.65,'ENGINE GROUP 1','Good'),(4.76,'ENGINE GROUP 2','Broken'),(8.87,'ENGINE GROUP 3','Heavy load')]:
        d.card(x,2.11,3.82,1.70,k,b,27)
    d.text(.78,4.20,11.8,.87,'The classifier may recognize the engine or recording,\nnot only the operating condition.',27,bold=True)
    d.text(.78,5.23,11.8,.50,'The clip splits share parent recordings. Independent motors and sessions are the next validation target.',19)
    d.takeaway('Clip-level holdout is not the same as testing on unseen machinery.')
    d.note('Selectedpureclipsfromthreeparentrecordings;statesdifferentengines. MotorsBLDCconditionsprovokedvia voltage/loading changes,notverifiedphysicalfaults. Repeatedsourcevariantscorrelated.Recordednoiseuses samegroups,manyclipsnotindependentmotors. Testsetrepeatedlyexamined;studyexploratory. Do notclaimrandomizationfixesmissingindependentmotorreplicates.')
    d.finish('Scope: the selected IDMT setup | Not established: generalization to independent motors')

    # 22. End with defensible answers, not an unsupported novelty claim.
    d.slide('What this study adds',section='04 | INTERPRETATION AND CONCLUSION')
    for y,n,title,body in [(2.04,'01','A working machinery adaptation','PF and FlowSE can learn paired machinery Mel denoising.'),
                          (3.27,'02','Evidence about when it helps','FlowSE strongly helps clean-trained classification; noisy training can already be sufficient.'),
                          (4.50,'03','An honest quality–cost comparison','FlowSE has better reconstruction here, while the small CNN is much cheaper.')]:
        d.text(.77,y,.72,.53,n,25,bold=True,color='777777')
        d.text(1.75,y,10.70,.44,title,24,bold=True)
        d.text(1.75,y+.52,10.70,.55,body,20)
    d.takeaway('Next: validate across independent engines and sessions before making broader fault-diagnosis claims.')
    d.note('End of22main-slidedefense. Suggestedclosing: Mycontributionisadaptingandevaluatingflowdenoisersforconditionclassification,includingtheconditionswherethepipelinehelpsandwhereitdoesnot. Thankyou;happytoanswerquestions. Backupscontainall15tables,originalandfulladapteddiagrams,supportingprotocolsandcompletebibliography.')
    d.finish('Thank you | Questions')
    main_count=len(d.items)

    # Full technical backup: retain every manuscript table exactly.
    descriptions={
      'tab:dataset_split':('Dataset split','Clean clips before filtering; retained pair counts'),
      'tab:denoise':('All denoising baselines','Same 159 test mixtures; original checkpoints'),
      'tab:denoiser_seeds':('Denoiser training seeds','Mean and sample SD across denoiser seeds'),
      'tab:groups':('Reconstruction subgroups','Fixed seed-42 flow models; normalized Mel MSE'),
      'tab:clean_cnn':('Clean-trained CNN–TCN','Three classifier seeds; fixed seed-42 denoisers'),
      'tab:noisy_cnn':('Noisy-trained CNN–TCN','Same classifier architecture; 711 noisy training mixtures'),
      'tab:matched_pipelines':('Matched training and test representations','Equal mixture IDs and counts'),
      'tab:severity':('Full severity results','55 pairs per SNR; separate unclipped floating-point mixtures'),
      'tab:recorded_noise':('Recorded IDMT noise','No clean targets; same engine/state groups'),
      'tab:denoiser_seed_classification':('Denoiser × classifier seeds','Each accuracy cell summarizes three classifier seeds'),
      'tab:flow_resources':('Complete resource metadata','Different inference precisions retained; GPU-resident timings'),
      'tab:asdkit':('ASDKit broken versus normal','PF only; source-level noisy/PF AUROC both 1.000'),
      'tab:extra_asd':('Additional anomaly analyses','Local IDMT adapters; different reference/training protocols'),
      'tab:idmt_imcra':('Local waveform reproductions on IDMT','Inverse Mel + noisy phase for PF; not author-code results'),
      'tab:data_a':('Separate bearing Data A results','90 mixtures; not the published 18.75-second protocol'),
    }
    for label,rows in base.TABLES.items():
        title,sub=descriptions[label]
        d.slide(title,section='BACKUP | COMPLETE MANUSCRIPT TABLE',subtitle=sub)
        widths=[2.25]+[1]*(len(rows[0])-1)
        d.table(rows,x=.65,y=2.28,w=12.0,h=3.90,size=17 if len(rows)<9 else 14,widths=widths)
        d.note('Exact source table '+label+'. Values and labels preserved from source_manuscript.tex. '+sub)
        d.finish('Backup only | '+label)
    for name,title,source in [
      ('original_pyramidal_flow','PF: published spatial-pyramid figure','Jin et al. [5], Fig. 2'),
      ('adapted_pyramidal_flow','PF: full adapted implementation','Our implementation, based on [5]'),
      ('original_flowse','FlowSE: published architecture','Wang et al. [4], Fig. 1'),
      ('adapted_flowse','FlowSE: full adapted implementation','Our implementation, based on [4]'),
      ('original_cnn_tcn','CNN–TCN: published architecture','Liu et al. [1], Fig. 4'),
      ('adapted_cnn_tcn','CNN–TCN: full adapted implementation','Our implementation, based on [1]')]:
        d.slide(title,section='BACKUP | ARCHITECTURE')
        d.image(name,.65,1.98,12.0,4.50)
        d.note(source+'. Published figures retain original artwork. Our figures are schematics of local adaptations, not verified author-code reproductions. This is supporting detail; main slides use larger editable explanatory diagrams.')
        d.finish(source)

    d.slide('Supporting anomaly protocols',section='BACKUP | SUPPORTING EXPERIMENTS')
    d.bullets(['Good + heavy load are normal; broken is anomalous.',
               'ASDKit: fixed spectrogram features + cosine 1-NN; 453 normal training mixtures.',
               'Cutoff: 95th percentile of 101 normal validation scores, separately for each input type.',
               'Other analyses: local-density normalization, frozen FISHER + 1-NN, and adapted AEGAN–AD.',
               'These supporting experiments use PF outputs, not FlowSE outputs.'],y=2.05,size=22,gap=.86)
    d.note('161normaltrainingclean sources;AEGAN60epochson161distinctcleannormalclips;finalepochnetworkgeneratorreconstructionanddiscriminatorfeature1NNscores;thresholdnormalvalonly. SourcegroupedAUROCsreportednotesandmanuscript;crossfamilynotarchitecture-only.')
    d.finish('ASDKit [8] | Local density [9] | FISHER [10] | AEGAN–AD [11]')

    d.slide('Bearing data and IMCRA–ISSA assumptions',section='BACKUP | SUPPORTING EXPERIMENTS')
    d.bullets(['Five 60-second bearing recordings, resampled 51.2 → 44.1 kHz; non-overlapping 3-second clips.',
               '65/15/10 clean train/validation/test clips with guard intervals; 585/135/90 noisy pairs.',
               'White noise at nine SNRs, −20 to +20 dB; PF fine-tuned separately from pretrained weights.',
               'Source-informed variant: STFT 2,048 / hop 512; α₀ = 5, β = 0.0001; assumed slope s = 5.',
               'Some sensitivity variants were explored after earlier test results were known.'],y=2.05,size=21,gap=.86)
    d.note('Clips0-12train13guard14-16val17guard18-19test. Sameoriginalrecordingsacross temporal splitsnotindependentmachinery. Localframesnr adaptationnotverifiedauthors. Evaluationsegment1024samplesnotdenoiserframe. PFwaveforminverseMelnoisyphaseSNRhigherraw58/90vsadaptive90/90.')
    d.finish('Dataset [12] | Liu et al. [1] | Cohen IMCRA [13]')

    bibs=[]
    for match in re.finditer(r'\\bibitem\{b(\d+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',base.SOURCE,re.S):
        bibs.append((int(match.group(1)),base.clean(match.group(2))))
    for start in range(0,len(bibs),5):
        d.slide('References'+(' (continued)' if start else ''),section='BACKUP | REFERENCES')
        for j,(num,text) in enumerate(bibs[start:start+5]):d.text(.70,2.00+j*.88,11.95,.79,f'[{num}] {text}',15)
        d.note('Bibliographic entries from the supplied manuscript; not independently reverified for this slide redesign.')
        d.finish('Reference numbering follows the manuscript')

    # Save and validate independently of companion preview creation.
    path=ROOT/'machinery_audio_thesis_defense.pptx';d.ppt.save(path)
    ppt=Presentation(path)
    def norm(s):return re.sub(r'\s+',' ',s).strip()
    def canon(rows):return tuple(tuple(norm(c) for c in row) for row in rows)
    actual=[]
    for i,slide in enumerate(ppt.slides,1):
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0,(i,shape.name)
            assert shape.left+shape.width<=ppt.slide_width+1000,(i,shape.name,'right')
            assert shape.top+shape.height<=ppt.slide_height+1000,(i,shape.name,'bottom')
            if shape.has_table:actual.append(canon([[c.text for c in row.cells] for row in shape.table.rows]))
    assert all(canon(rows) in actual for rows in base.TABLES.values())
    with zipfile.ZipFile(path) as z:assert z.testzip() is None
    # A 22-slide main-only file is the default defense deliverable. Keep the
    # complete presentation separately so no supporting experiment is lost.
    short=Presentation(path)
    for slide_id in list(short.slides._sldIdLst)[main_count:]:
        short.part.drop_rel(slide_id.rId)
        short.slides._sldIdLst.remove(slide_id)
    short.save(ROOT/'machinery_audio_defense_main.pptx')
    assert len(Presentation(ROOT/'machinery_audio_defense_main.pptx').slides)==main_count
    (ROOT/'slide_manifest.json').write_text(json.dumps(d.items,indent=2,ensure_ascii=False))
    pdf=fitz.open()
    for item in d.items:
        page=pdf.new_page(width=960,height=540);page.insert_image(page.rect,filename=str(ROOT/item['preview']))
    pdf.save(ROOT/'defense_preview.pdf',deflate=True);pdf.close()
    pdf=fitz.open()
    for item in d.items[:main_count]:
        page=pdf.new_page(width=960,height=540);page.insert_image(page.rect,filename=str(ROOT/item['preview']))
    pdf.save(ROOT/'defense_main_preview.pdf',deflate=True);pdf.close()
    (ROOT/'presenter_notes.txt').write_text('\n\n'.join(
        f"SLIDE {item['number']}: {item['title']}\n\n{SPEAKER_NOTES[item['number']]}"
        for item in d.items[:main_count])+'\n')
    thumbs=[]
    for item in d.items[:main_count]:
        im=Image.open(ROOT/item['preview']);im.thumbnail((480,270))
        tile=Image.new('RGB',(500,300),'#ededed');tile.paste(im,((500-im.width)//2,5))
        ImageDraw.Draw(tile).text((10,280),f"{item['number']:02}  {item['title'][:60]}",font=ImageFont.truetype(str(base.FONT),12),fill='black')
        thumbs.append(tile)
    sheet=Image.new('RGB',(2000,300*math.ceil(len(thumbs)/4)),'white')
    for i,tile in enumerate(thumbs):sheet.paste(tile,((i%4)*500,(i//4)*300))
    sheet.save(ROOT/'main_slides_overview.png')
    report={'main_slides':main_count,'backup_slides':len(d.items)-main_count,'total_slides':len(d.items),
            'manuscript_tables_preserved':len(base.TABLES),'shape_bounds':'pass','pptx_package':'pass',
            'example':meta,'preview':'Companion renderer; not a Microsoft PowerPoint export'}
    (ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copy2(HERE/'source_manuscript.tex',ROOT/'source_manuscript.tex')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
