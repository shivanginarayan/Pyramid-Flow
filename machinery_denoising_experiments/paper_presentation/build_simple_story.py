"""A plain-language presentation following the user's requested story order.

Main slides explain one idea at a time. Full result tables and detailed figures
are retained in an optional backup deck, not added to the default opening file.
"""
from pathlib import Path
import json
import math
import re
import shutil
import zipfile

import fitz
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

import build_presentation as base
import build_defense_presentation as layout

HERE=Path(__file__).resolve().parent
ROOT=HERE/'simple_story_version'


class StoryDeck(layout.DefenseDeck):
    def slide(self,title,section='',subtitle=None):
        self.slide_obj=self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.canvas=Image.new('RGB',(round(base.W*base.SCALE),round(base.H*base.SCALE)),'white')
        self.draw=ImageDraw.Draw(self.canvas)
        self.entry={'title':title,'section':section,'notes':[]}
        self.text(.65,.54,12.0,1.02,title,31,bold=True)
        if subtitle:self.text(.70,1.60,11.9,.50,subtitle,19,color='555555')
        return self.slide_obj

    def takeaway(self,text):
        self.text(.76,6.12,11.80,.53,text,21,bold=True)

    def finish(self,footer=''):
        n=len(self.items)+1
        self.text(.70,7.02,11.15,.22,footer,10,color='777777')
        self.text(12.10,7.02,.55,.22,str(n),10,color='777777',align='right')
        self.entry['number']=n
        p=ROOT/'previews'/f'slide_{n:02}.png';p.parent.mkdir(exist_ok=True)
        self.canvas.save(p);self.entry['preview']=str(p.relative_to(ROOT));self.items.append(self.entry)

    def points(self,items,x=.82,y=2.15,w=11.65,gap=1.20,size=25):
        for i,item in enumerate(items):
            self.text(x,y+i*gap,w,gap-.16,'• '+item,size)


def build():
    ROOT.mkdir(exist_ok=True);(ROOT/'assets').mkdir(exist_ok=True)
    layout.ROOT=ROOT;layout.SPEAKER_NOTES={}
    old=HERE/'defense_version'/'assets'
    for file in ('real_clean_noisy_example.png','example_provenance.json'):
        shutil.copy2(old/file,ROOT/'assets'/file)
    example=ROOT/'assets'/'real_clean_noisy_example.png'
    d=StoryDeck()
    d.ppt.core_properties.title='Denoising Motor Audio with FlowSE'
    d.ppt.core_properties.subject='A simple story: noise, denoising methods, FlowSE, PF comparison, and condition classification'

    # 1. Simple opening; avoid a wall of acronyms and a formal roadmap.
    d.slide('Denoising Motor Audio with FlowSE')
    d.text(.80,2.40,11.4,1.25,'Can cleaner audio help us identify\nthe motor condition?',34)
    d.text(.83,4.60,11.2,.90,'Author Name\nDepartment and Institution',20,color='666666')
    d.note('I am looking at machinery audio denoising. I use an adapted FlowSE model, compare it with PF and simpler methods, and then check condition classification. I will explain the problem first, then the models, and then the results. Replace the presenter details before using the slides.')
    d.finish()

    # 2. The desired machine sound is explicitly not the unwanted noise.
    d.slide('What do I mean by machinery noise?')
    d.node(.85,2.50,3.15,1.20,'Motor sound\nI want to keep this',24)
    d.text(4.26,2.85,.60,.60,'+',34,bold=True,align='center')
    d.node(5.12,2.50,3.15,1.20,'Workshop noise\nI want to reduce this',24)
    d.text(8.52,2.85,.60,.60,'=',34,bold=True,align='center')
    d.node(9.38,2.50,3.10,1.20,'Noisy recording',25)
    d.text(.90,4.55,11.50,.88,'The background noise can come from a drill, grinder, saw,\nair compressor, or people nearby.',25)
    d.takeaway('Here, “noise” means unwanted background sound—not all sound made by the motor.')
    d.note('The motor produces the sound I want to analyze. The microphone also records background sounds. I call those unwanted sounds noise. This is important because machinery sound itself is not automatically noise. In the paired experiment, I added five DataSEC workshop categories. Talking is part of the separate supplied IDMT recorded-noise evaluation, not one of the five synthetic mixing categories.')
    d.finish('IDMT motor sound [6] + DataSEC workshop noise [7]')

    # 3. One concrete observation, with a simple explanation.
    d.slide('Why is it important to denoise?')
    d.image_file(example,.85,2.04,11.65,3.60)
    d.takeaway('Noise can hide motor patterns. But cleaning should not remove the motor information too.')
    d.note('These are real clean and noisy spectrograms from my held-out data. The motor clip is mixed with saw noise at minus 6 dB. Both pictures use the same grayscale limits. The noisy mixture changes the patterns that a condition classifier sees. Denoising tries to reduce this interference, but it can also change useful motor information. This one example is for explanation, not proof of average performance. The example was selected by upper-median noisy MSE among the 50 minus-6-dB test mixtures.')
    d.finish('Actual test pair 935: good motor + saw noise at −6 dB. More white/black contrast does not itself measure quality.')

    # 4. Explain methods before naming their limitations.
    d.slide('What methods are used to clean audio?')
    d.card(.80,2.12,5.70,3.42,'Signal-processing methods','Spectral subtraction\nEstimate noise and subtract it.\n\nWiener filtering\nUse signal and noise estimates.',23)
    d.card(6.82,2.12,5.70,3.42,'Models that learn from examples','CNN denoiser\nLearn a noisy-to-clean mapping.\n\nAutoencoder\nLearn to reconstruct a clean signal.',23)
    d.note('These are representative approaches in the papers I reviewed and the baselines I tested. Spectral subtraction and Wiener filtering use mathematical signal and noise models. CNNs and autoencoders learn model weights from data. This is not a complete list of industrial denoising systems or a claim about the latest state of the art. My conventional baselines use pyroomacoustics settings; they are not exact reproductions of every machinery-specific algorithm.')
    d.finish('Examples from reviewed work [1–3] and my implemented baselines')

    # 5. Avoid claiming all prior models have failed.
    d.slide('What are the limitations?')
    d.points(['Filters depend on how well the noise is estimated.',
              'Learned denoisers depend on the examples they were trained with.',
              'Any denoiser can change useful motor patterns, so I need to check classification too.'],gap=1.18,size=26)
    d.takeaway('I wanted to test another approach. I did not assume it would automatically be better.')
    d.note('A noise estimate can be inaccurate when the background changes. A learned model can also behave differently on sounds outside its training data. These are reasons to evaluate an alternative, not proof that all traditional or learned baselines are weak. In my study the small CNN is actually a strong and much cheaper baseline. I therefore check both clean-target error and downstream classification rather than only looking at a spectrogram.')
    d.finish()

    # 6. Give the concept before the architecture or equations.
    d.slide('Why did I try a flow-based model?')
    d.text(.85,2.03,11.6,.80,'It learns how a representation should move toward a clean estimate.',28)
    d.node(.98,3.40,3.10,1.10,'Starting\nrepresentation',25)
    d.node(5.10,3.40,3.10,1.10,'Learned\nupdates',25)
    d.node(9.22,3.40,3.10,1.10,'Clean\nestimate',25)
    d.arrow(4.08,3.95,5.10,3.95);d.arrow(8.20,3.95,9.22,3.95)
    d.text(.90,5.18,11.4,.65,'The technical term is flow matching: the model learns a velocity field.',23)
    d.note('A velocity field tells the model which way to move and how much to change the representation. At test time I follow those predictions over several steps. Flow matching had already been used for speech enhancement, so I wanted to test it on motor sound. The starting representation depends on the model: FlowSE starts from Gaussian noise and uses the noisy recording as a condition; my PF adaptation starts from the observed noisy representation. A flow model is not automatically faster or better than a CNN.')
    d.finish('Flow matching in audio: FlowSE [4]')

    # 7. Introduce paired data in plain language.
    d.slide('First, I needed noisy–clean pairs')
    d.text(.85,1.97,11.6,1.18,'I took clean IDMT motor clips and added DataSEC workshop noise.\nThis gave me a clean target for each noisy recording.',25)
    for x,kicker,body in [(.85,'Training','711 pairs'),(4.90,'Validation','158 pairs'),(8.95,'Testing','159 pairs')]:
        d.card(x,3.60,3.45,1.70,kicker,body,30)
    d.takeaway('Three-second clips • −6, 0, +6 dB • Test pairs come from 55 clean clips')
    d.note('The selected clean split has 248 training, 54 validation, and 55 test clips, totaling 357 clips before mixture filtering. The retained paired set has 711, 158, and 159 examples. IDMT’s supplied noisy recordings do not have matching clean targets, so I created synthetic pairs. A noise category is assigned in sequence and a crop selected with a fixed seed. The same crop is used at three SNRs. Parent clean recordings are shared across clip splits, so this does not test independent motors. Full filtering details and the split table are in backup.')
    d.finish('IDMT [6] and DataSEC [7]')

    # 8. Audio representation is explained before model dimensions.
    d.slide('I converted the audio into a log-Mel spectrogram')
    d.node(.90,2.39,3.12,1.14,'Waveform',27)
    d.node(5.07,2.39,3.12,1.14,'Mel spectrogram',26)
    d.node(9.24,2.39,3.12,1.14,'Log + normalization',25)
    d.arrow(4.02,2.96,5.07,2.96);d.arrow(8.19,2.96,9.24,2.96)
    d.text(.95,4.26,11.3,.75,'Each clip becomes 128 Mel bands × 259 time frames.',28,bold=True)
    d.text(.95,5.26,11.3,.67,'Audio: 44.1 kHz     FFT: 2,048 samples     Hop: 512 samples',23)
    d.note('A spectrogram shows how frequency content changes over time. The Mel filterbank combines frequency information into 128 bands. I take log(Mel + 1e-6) and normalize with one mean and standard deviation from the 248 distinct clean training clips. The result is 128 by 259. These fixed statistics are used for validation and all tests. The model learns on this representation; it is not trained directly on waveforms. The classifier also receives Mel representations, so I do not need to reconstruct audio for the main pipeline.')
    d.finish('Same frontend and normalization for the model comparisons')

    # 9. Name and define the selected model simply.
    d.slide('What is FlowSE?')
    d.points(['FlowSE was made for speech enhancement, and its code is open source.',
              'It uses a transformer called a DiT to predict a flow velocity.',
              'I adapted it to motor spectrograms and trained it from scratch.'],gap=1.17,size=26)
    d.takeaway('My version uses 128 Mel bands. I did not load the released 100-band speech checkpoint.')
    d.note('FlowSE means Wang et al., Efficient and High-Quality Speech Enhancement via Flow Matching, Interspeech 2025. A transformer combines information across the sequence, helping model relationships between time positions. DiT stands for diffusion transformer, which here predicts the velocity used by the flow model. The original speech setup is 24 kHz with 100 Mel bands. My stored machinery data are 44.1 kHz with 128 bands, so the adapted configuration is trained from random initialization. I do not claim to have invented FlowSE.')
    d.finish('FlowSE architecture and model classes from Wang et al. [4]')

    # 10. A small, readable architecture with the actual inputs.
    d.slide('What goes into my FlowSE model?')
    d.node(.83,2.25,3.00,.95,'Noisy motor Mel\n259 × 128',22)
    d.node(.83,3.68,3.00,.95,'Flow state Z(t)\nGaussian start',22)
    d.node(4.84,2.87,3.05,1.21,'Transformer (DiT)\nPredict a velocity',25)
    d.node(8.90,2.87,3.47,1.21,'Velocity\nfor the next update',24)
    d.arrow(3.83,2.725,4.84,3.475);d.arrow(3.83,4.155,4.84,3.475);d.arrow(7.89,3.475,8.90,3.475)
    d.text(.95,5.05,11.45,.80,'Model settings: 22 DiT blocks • Width 1,024 • 16 attention heads\nIt also receives the flow time and a null text token.',21)
    d.note('FlowSE receives both the noisy observation and the current flow state. The observation is not the starting Gaussian state; they are different inputs. The model concatenates audio and text embeddings, projects them, and processes them with 22 DiT blocks. It has width 1024 and 16 attention heads. Time embedding conditions the network. I supply a null text token because there are no transcripts; the text-embedding branch is retained, not removed. The output projection predicts a 128-band velocity. The full architecture diagram is in backup.')
    d.finish('Simplified diagram of the adapted implementation; source structure [4]')

    # 11. Explain the learning operation without a page of equations.
    d.slide('What does it learn during training?')
    d.points(['I mix Gaussian noise with the clean Mel to make an in-between training state.',
              'The transformer sees this state, the noisy motor Mel, and the flow time.',
              'I compare its predicted velocity with the target velocity and update the model weights.'],y=2.02,gap=1.18,size=25)
    d.takeaway('AdamW • Learning rate 7.5 × 10⁻⁵ • Effective batch size 3 • Validation selects the checkpoint')
    d.note('The training state is Z(t) = (1−t)epsilon + tX, where X is clean Mel and epsilon is Gaussian noise. The target velocity is X−epsilon. The model is conditioned on the paired noisy motor Mel Y and a null text token. An elementwise MSE loss trains this velocity prediction. This is how it learns to produce a clean representation in response to the noisy condition. Training uses AdamW, weight decay 0.01, effective batch 3 from microbatch1 and accumulation3, BF16 training, and gradient clipping1. Maximum50 epochs with patience10; the original seed42 run completed21 epochs. No test samples select the checkpoint.')
    d.finish('Conditional flow-matching training objective from the released FlowSE implementation [4]')

    # 12. Training targets disappear at test time.
    d.slide('How does it denoise a new recording?')
    d.node(.90,2.62,3.10,1.16,'Gaussian\nstarting state',25)
    d.node(5.04,2.62,3.10,1.16,'FlowSE\n24 Euler updates',25)
    d.node(9.18,2.62,3.10,1.16,'Denoised\nlog-Mel',25)
    d.arrow(4.00,3.20,5.04,3.20);d.arrow(8.14,3.20,9.18,3.20)
    d.text(4.62,4.54,4.10,.67,'Noisy motor Mel stays available\nas a condition at every step.',22,align='center')
    d.arrow(6.59,4.32,6.59,3.78)
    d.takeaway('The clean target is not given at test time. The output Mel goes directly to the classifier.')
    d.note('For an unseen noisy clip, I compute the same normalized Mel representation. FlowSE starts from Gaussian noise and follows its predicted velocity for 24 Euler updates, conditioned on that noisy Mel throughout. No clean target enters inference. I transpose the final representation back to frequency-by-time layout. I do not use a vocoder or predict waveform phase for the classification pipeline. Single-scale does not mean one network evaluation: this run uses 24 evaluations.')
    d.finish('No transcript content • No classifier-free guidance • No vocoder in the classification pipeline')

    # 13. Initial denoising results are introduced before PF, as requested.
    d.slide('Did FlowSE denoise better than the other baselines?')
    original=base.TABLES['tab:denoise']
    selected=[row for row in original[1:] if row[0]!='PF, seed 42']
    rows=[['Input / method','Mean Mel MSE']]+[[row[0],row[1]] for row in selected]
    d.table(rows,x=1.00,y=2.00,w=8.05,h=3.78,size=23,widths=[2,1])
    d.text(9.56,2.55,2.80,.87,'0.116',38,bold=True)
    d.text(9.56,3.65,2.80,1.24,'FlowSE\nLowest error here',24)
    d.takeaway('Lower MSE is better. FlowSE reduced the error for all 159 test mixtures.')
    d.note('MSE measures how close the predicted normalized Mel is to the paired clean target. These values are from the original checkpoint comparison: noisy2.762, spectral2.427, iterativeWiener12.448, CNN.559, waveformAE1.555, FlowSE.116. PF is introduced next and added to the flow-model comparison after that. Wiener filtering performed poorly with the tested library settings; this does not prove every Wiener implementation fails. All159 FlowSE mixtures improved on Mel MSE, but that does not yet tell us classification performance.')
    d.finish('159 paired test mixtures | Original checkpoints | Same normalized log-Mel targets')

    # 14. Only now introduce the alternative flow model.
    d.slide('Then I compared FlowSE with Pyramidal Flow')
    d.text(.85,2.02,11.6,.88,'PF was made for video generation. It uses coarse-to-fine stages.',28)
    d.node(1.04,3.39,3.10,1.11,'Coarse stage',26)
    d.node(5.13,3.39,3.10,1.11,'Middle stage',26)
    d.node(9.22,3.39,3.10,1.11,'Fine stage',26)
    d.arrow(4.14,3.945,5.13,3.945);d.arrow(8.23,3.945,9.22,3.945)
    d.text(.95,5.14,11.35,.65,'All three stages use the same transformer. They are not three separate models.',23)
    d.note('PF is an alternative flow-based model, not an extra step before or after FlowSE. It was developed to reduce video-generation computation by using lower resolution early. I wanted to compare an audio-focused flow model with this video-origin coarse-to-fine design. It uses one shared transformer across the three stages. The comparison is on the same machinery data, so PF is not independent evidence that FlowSE generalizes to other machines.')
    d.finish('Pyramidal Flow: Jin et al. [5]')

    # 15. Parallel explanation, but preserve the different initialization/path.
    d.slide('How did I use PF for motor audio?')
    d.points(['I converted the waveform to log-Mel and packed the values using pixel unshuffle.',
              'I skipped the video VAE and fine-tuned the pretrained PF transformer.',
              'The noisy input passes through three stages, with 8 Euler updates at each stage.'],y=2.03,gap=1.18,size=25)
    d.takeaway('PF: pretrained weights, 10 training epochs. FlowSE: random weights, 21 epochs in the first run.')
    d.note('The Mel is padded from128x259 to128x288 and pixel-unshuffled by4 into16x1x32x72. Packed spatial stage sizes are8x18,16x36,32x72. PF starts from observed noisy states; later stages mix the noisy representation with an upsampled estimated clean component. It does not start from an independent Gaussian state like FlowSE. Training uses paired clean targets to construct paths; inference uses predictions, never clean ground truth. Pretrained transformer fine-tuned10epochs with AdamW1e-5,batch3,BF16, frozen text encoder with machinery audio prompt. No video VAE or waveform decoder in the main classification pipeline. Different initialization and budgets prevent an architecture-only comparison.')
    d.finish('PF has 24 total velocity evaluations, but its computation per evaluation differs from FlowSE')

    # 16. A single plot answers the flow-model comparison before classification.
    d.slide('FlowSE also gave lower Mel error than PF')
    d.bars(['PF','FlowSE'],[('MSE',[.472,.116])],.95,2.10,7.50,3.75,'Normalized log-Mel MSE',.58,'0.000')
    d.text(9.00,2.43,3.30,1.52,'PF: 0.472\nFlowSE: 0.116',28,bold=True)
    d.text(9.00,4.39,3.30,1.00,'Both improved\nall 159 mixtures.',24)
    d.takeaway('This compares the tested models. It does not isolate one reason why FlowSE performed better.')
    d.note('Both models use the same test pairs and normalized clean targets. The original seed42 checkpoints give PF.472 and FlowSE.116. Additional denoiser runs also support this order: PF mean.454±.017, FlowSE.113±.003, all159 improve in each run. But they differ in architecture, parameter count, initialization, and training duration. PF repeats also include a validation-RNG difference from the historical42 run. GPU costs and full seed results are in backup. This result does not yet prove classification improves.')
    d.finish('Original seed-42 models | Detailed training-seed and resource results in backup')

    # 17. The narrative now moves from denoising to the actual condition task.
    d.slide('Can I still identify the condition after denoising?')
    d.text(.85,1.99,11.6,.75,'I used a CNN–TCN classifier based on a published machinery study.',26)
    d.node(.94,3.10,3.10,1.15,'Mel input',27)
    d.node(5.08,3.10,3.10,1.15,'CNN + TCN',27)
    d.node(9.22,3.10,3.10,1.15,'Good / Broken\nHeavy load',25)
    d.arrow(4.04,3.675,5.08,3.675);d.arrow(8.18,3.675,9.22,3.675)
    d.text(.95,4.95,11.35,.94,'CNN learns local patterns. TCN learns relationships over time.\nI keep the architecture the same for every comparison.',24)
    d.note('The classifier is adapted from Liu et al. It uses three Conv1d blocks with32/64/128 channels, two residual temporal blocks with128/64 channels and dilation1/2, average pooling, and a three-class head. My input is normalized Mel rather than the published CEEMDAN representation. Residual, causal-padding, and dropout placement include local choices, so this is not exact author-code reproduction. I train classifiers separately; no joint denoiser/classifier optimization. The categories are dataset operating states, not proof of independently verified physical faults. Heavy load is an operating class, not necessarily a fault.')
    d.finish('CNN–TCN design adapted from Liu et al. [1]')

    # 18. Explain the frozen classifier experiment in plain language.
    d.slide('First, I trained the classifier on clean audio')
    d.text(.85,1.76,11.55,.65,'Then I kept it fixed and tested noisy and denoised inputs.',23)
    d.bars(['Noisy','CNN denoiser','PF','FlowSE'],[('Accuracy',[59.33,85.74,97.48,100])],.85,2.65,11.60,3.12,'Accuracy (%)',112)
    d.takeaway('Mean accuracy went from 59.33% on noisy input to 100% with FlowSE.')
    d.note('This classifier was trained on248 distinct clean clips and54 validation clips. I repeated classifier training with seeds7,42,123. All test input types use the same159 test IDs and originalseed42 denoisers. The clean reference is100%. Mean noisy accuracy59.33±7.58; CNN85.74±4.76; PF97.48±.63; FlowSE100±0. Full SD and macro-F1 are in backup. The classifier is not retrained between noisy and denoised test inputs. The denoiser itself has seen representative noisy-clean training pairs, so the complete pipeline is not a noise-unseen system.')
    d.finish('Same classifier architecture | Mean of 3 classifier seeds | Fixed seed-42 denoisers')

    # 19. Keep the necessary negative control as part of the simple story.
    d.slide('What if I train the classifier on noisy audio?')
    d.text(.85,1.76,11.55,.65,'I trained the same CNN–TCN on the 711 noisy mixtures.',23)
    d.bars(['Noisy','CNN denoiser','PF','FlowSE'],[('Accuracy',[100,98.74,99.79,100])],.85,2.65,11.60,3.12,'Accuracy (%)',112)
    d.takeaway('It already got 100% on noisy inputs. FlowSE kept that result, but did not improve it.')
    d.note('This is noisy-trained cross-evaluation, not matched denoiser-output training. Same architecture/hyperparameters,711train158val and seeds7,42,123; the classifier remains frozen during tests. Mean raw100,CNN98.74±.63,PF99.79±.36,FlowSE100. The noisy-trained classifier learned representative categories and SNRs, though clip paths and noise files are separated. Matched training/testing on denoiser outputs is also in backup:raw100,CNN99.79,PF99.16,FlowSE100. These different numbers must not be mixed. The control shows denoising is not necessary in every selected training condition.')
    d.finish('Noisy-trained cross-evaluation | Same 159 test IDs | Mean of 3 classifier seeds')

    # 20. Show only the two story-relevant curves here, keeping PF in backup.
    d.slide('I also tested stronger noise')
    rows=base.TABLES['tab:severity'][1:];cats=['−18','−12','−6','0','+6']
    means=lambda rs,c:[float(r[c].split('±')[0]) for r in rs]
    d.text(.94,1.97,5.30,.49,'Classifier trained on clean audio',22,bold=True)
    d.text(7.03,1.97,5.30,.49,'Classifier trained on noisy audio',22,bold=True)
    for x,rs in [(.85,rows[:5]),(6.95,rows[5:])]:
        d.chart(cats,[('Noisy',means(rs,2)),('FlowSE',means(rs,5))],x,2.74,5.58,3.03,line=True)
    d.takeaway('FlowSE helped the clean-trained classifier more. With noisy training, the gain was smaller.')
    d.note('This simplified main-slide plot shows only noisy and FlowSE inputs. The full four-method severity table and PF/CNN results are retained in backup. Each SNR has the same55 clean sources and assigned noise excerpts. The275-pair grid uses unclipped float mixing with fixed clean amplitude, unlike the original peak-controlled mixtures. At−18dB, clean-trained raw36.97→FlowSE83.03; noisy-trained raw andFlowSEboth81.82. At−12dB, clean40.61→95.76 and noisy96.97→100. Frozen models; mean overthree classifier seeds. X axis is input SNR in dB.')
    d.finish('55 pairs at each SNR | Frozen models | Separate mixing protocol; complete comparison in backup')

    # 21. Keep recorded evidence with its key scope limit.
    d.slide('I tried the noisy recordings supplied with IDMT too')
    d.text(.85,1.78,11.55,.65,'Clean-trained CNN–TCN on 2,021 clips from 27 recordings.',23)
    d.bars(['Noisy','PF','FlowSE'],[('Accuracy',[97.64,85.37,99.49])],.85,2.65,11.60,3.12,'Accuracy (%)',112)
    d.takeaway('FlowSE gave a smaller gain here. These recordings still use the same engine groups.')
    d.note('No retraining or checkpoint selection uses these recordings. Clean-trained meanraw97.64±2.69,PF85.37±12.58,FlowSE99.49±.23 across3classifier seeds. FlowSE improves2 seeds and decreases slightly inone. Noisy-trained results, retained in backup, are already99.65/99.70/99.69 forraw/PF/FlowSE, so tiny differences do not show a substantial additional gain. No paired clean targets are available, so noMSE/SNR. Some noise was played through speakers; clips are correlated within recordings. Same selected engine groups, not unseen motors.')
    d.finish('No matching clean targets | Classification only | Mean of 3 classifier seeds')

    # 22. Simple limitations without a page of statistical language.
    d.slide('What are the limits of my results?')
    d.points(['The data use only three selected engine groups.',
              'Each condition is linked to an engine group, so the classifier may learn the engine sound too.',
              'The clips share longer recordings. I still need independent motors and recording sessions.'],gap=1.18,size=26)
    d.note('The main concern is engine–condition confounding. The good, broken, and heavy-load states correspond to different selected groups. Training and test clips also come from the same parent pure recordings. Different noise variants of one clip are not independent machinery. More random seeds do not fix these limits. Dataset states were created through voltage/loading changes rather than independently verified damage. The test set was inspected repeatedly during development, so the study is exploratory. These caveats remain even when reported classification reaches100%.')
    d.finish('The results describe this tested IDMT setup, not general fault detection on unseen machines')

    # 23. A short, conditional answer to the opening question.
    d.slide('What did I learn?')
    d.points(['FlowSE gave lower denoising error than PF and the baselines I tested.',
              'It helped condition classification when the classifier was trained on clean audio.',
              'When the classifier was trained on noisy audio, it already performed very well.'],gap=1.18,size=26)
    d.takeaway('FlowSE is useful in this setup, but denoising is not always needed. Thank you.')
    d.note('My contribution is adapting FlowSE to paired motor spectrograms and checking its denoising and classification behavior. PF is a supporting flow-model comparison, not independent validation. Reconstruction is strong, including three denoiser runs, but classification benefit depends on training data and noise conditions. The small CNN is also much cheaper:0.33ms compared withFlowSE398.36ms andPF485.90ms in our configurations, while matched accuracy is99.79% forCNN and100% forFlowSE. These details and all earlier experiments are in backup. The next validation target is independent motors and recording sessions.')
    d.finish('Questions')
    main_count=len(d.items)

    # Detailed material remains available but never opens in the default deck.
    labels={
      'tab:dataset_split':'Dataset split', 'tab:denoise':'Complete denoising results',
      'tab:denoiser_seeds':'Denoiser training seeds', 'tab:groups':'Reconstruction by test group',
      'tab:clean_cnn':'Clean-trained CNN–TCN results', 'tab:noisy_cnn':'Noisy-trained CNN–TCN results',
      'tab:matched_pipelines':'Matched classifier training and test inputs', 'tab:severity':'Complete stronger-noise results',
      'tab:recorded_noise':'Recorded IDMT noisy-audio results',
      'tab:denoiser_seed_classification':'Classifier results across denoiser seeds',
      'tab:flow_resources':'Model size, time, and GPU memory', 'tab:asdkit':'Earlier PF-only ASDKit experiment',
      'tab:extra_asd':'Earlier PF-only anomaly analyses', 'tab:idmt_imcra':'Earlier PF / IMCRA–ISSA comparison',
      'tab:data_a':'Separate PF bearing-data results',
    }
    for label,rows in base.TABLES.items():
        d.slide(labels[label],section='Backup',subtitle='Backup: values copied unchanged from the manuscript.')
        d.table(rows,x=.80,y=2.24,w=11.73,h=3.85,size=17 if len(rows)<9 else 14,widths=[2.25]+[1]*(len(rows[0])-1))
        d.note('Complete source manuscript table '+label+'. Values unchanged. PF-only anomaly and bearing experiments are supporting earlier work and must not be credited to FlowSE. See the source manuscript for this protocol and its assumptions.')
        d.finish('Backup | '+label)

    for name,title,source in [
      ('original_flowse','FlowSE architecture from the paper','Wang et al. [4], Fig. 1'),
      ('adapted_flowse','Full adapted FlowSE architecture','Our implementation based on [4]'),
      ('original_pyramidal_flow','PF structure from the paper','Jin et al. [5], Fig. 2'),
      ('adapted_pyramidal_flow','Full adapted PF architecture','Our implementation based on [5]'),
      ('original_cnn_tcn','CNN–TCN architecture from the paper','Liu et al. [1], Fig. 4'),
      ('adapted_cnn_tcn','Full adapted CNN–TCN architecture','Our implementation based on [1]')]:
        d.slide(title,section='Backup');d.image(name,.80,1.91,11.73,4.70)
        d.note(source+'. Published artwork is unchanged apart from cropping. Adapted diagrams show our documented implementation choices, not an exact author-code reproduction.')
        d.finish('Backup | '+source)

    d.slide('How the earlier PF anomaly experiments were done',section='Backup')
    d.points(['Good and heavy load were normal; broken was anomalous.',
              'ASDKit used fixed spectrogram features and cosine 1-NN, with normal training and validation references.',
              'Other tests used local-density normalization, frozen FISHER embeddings, and adapted AEGAN–AD.'],gap=1.18,size=24)
    d.note('These are earlier PF-only studies, not FlowSE anomaly-detection results. ASDKit reference453 normal mixtures from161 distinct clean sources; cutoff95th percentile of101 normal validation scores, separately forclean/noisy/PF. Test102 normal57broken. Source-level noisy/PF AUROC both1.000. AEGAN trained60epochs on161distinct normalcleanclips withlocal choices. Different family protocols make comparison descriptive.')
    d.finish('Backup | ASDKit [8], local density [9], FISHER [10], AEGAN–AD [11]')

    d.slide('How the earlier bearing and IMCRA–ISSA tests were done',section='Backup')
    d.points(['Five 60-second bearing recordings were split into three-second clips, with temporal guard clips.',
              'White noise was added from −20 to +20 dB. PF was trained separately from its pretrained weights.',
              'IMCRA–ISSA used documented assumptions. These were not exact copies of the published experiment.'],gap=1.18,size=24)
    d.note('SeparatePFexperimentnotFlowSEvalidation. Original51.2kHzresampled44.1. Clipseachcondition0-12train13guard14-16validation17guard18-19test;65/15/10 cleanclips;585/135/90pairs. Source-informedSTFT2048hop512alpha0=5beta.0001assumedslopes5andframesnr.1024sampleevaluationsegmentnotdenoiserframe. Some sensitivity variants explored after test results. PF reconstructed waveform inverseMelnoisyphasebeatsrawSNR58/90andadaptive90/90. Notpublished18.75secondprotocol.')
    d.finish('Backup | Dataset [12], machinery method [1], IMCRA [13]')

    refs=[]
    for m in re.finditer(r'\\bibitem\{b(\d+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',base.SOURCE,re.S):
        refs.append((int(m.group(1)),base.clean(m.group(2))))
    for start in range(0,len(refs),5):
        d.slide('References'+(' (continued)' if start else ''),section='Backup')
        for j,(num,text) in enumerate(refs[start:start+5]):d.text(.80,2.00+j*.88,11.73,.79,f'[{num}] {text}',15)
        d.note('References copied from the supplied manuscript. They were not independently reverified for this presentation rewrite.')
        d.finish('Backup | Reference numbering follows the manuscript')

    full=ROOT/'machinery_audio_story_with_backup.pptx';d.ppt.save(full)
    short=Presentation(full)
    for sid in list(short.slides._sldIdLst)[main_count:]:
        short.part.drop_rel(sid.rId);short.slides._sldIdLst.remove(sid)
    short.save(ROOT/'machinery_audio_story.pptx')

    def norm(s):return re.sub(r'\s+',' ',s).strip()
    def canon(rows):return tuple(tuple(norm(c) for c in row) for row in rows)
    readback=Presentation(full);actual=[]
    for n,slide in enumerate(readback.slides,1):
        assert slide.notes_slide.notes_text_frame.text.strip()
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0,(n,shape.name)
            assert shape.left+shape.width<=readback.slide_width+1000,(n,shape.name,'right')
            assert shape.top+shape.height<=readback.slide_height+1000,(n,shape.name,'bottom')
            if shape.has_table:actual.append(canon([[c.text for c in row.cells] for row in shape.table.rows]))
    assert all(canon(rows) in actual for rows in base.TABLES.values())
    for p in [full,ROOT/'machinery_audio_story.pptx']:
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    assert len(Presentation(ROOT/'machinery_audio_story.pptx').slides)==main_count

    for count,name in [(main_count,'story_preview.pdf'),(len(d.items),'story_with_backup_preview.pdf')]:
        pdf=fitz.open()
        for item in d.items[:count]:
            p=pdf.new_page(width=960,height=540);p.insert_image(p.rect,filename=str(ROOT/item['preview']))
        pdf.save(ROOT/name,deflate=True);pdf.close()
    thumbs=[]
    for item in d.items[:main_count]:
        im=Image.open(ROOT/item['preview']);im.thumbnail((480,270))
        tile=Image.new('RGB',(500,300),'#ededed');tile.paste(im,((500-im.width)//2,5))
        ImageDraw.Draw(tile).text((10,280),f"{item['number']:02}  {item['title'][:60]}",font=ImageFont.truetype(str(base.FONT),12),fill='black')
        thumbs.append(tile)
    sheet=Image.new('RGB',(2000,300*math.ceil(main_count/4)),'white')
    for i,im in enumerate(thumbs):sheet.paste(im,((i%4)*500,(i//4)*300))
    sheet.save(ROOT/'story_overview.png')
    (ROOT/'slide_manifest.json').write_text(json.dumps(d.items,indent=2,ensure_ascii=False))
    (ROOT/'speaker_notes.txt').write_text('\n\n'.join(f"SLIDE {i['number']}: {i['title']}\n\n{i['speaker_notes']}" for i in d.items[:main_count])+'\n')
    shutil.copy2(HERE/'source_manuscript.tex',ROOT/'source_manuscript.tex')
    report={'main_slides':main_count,'backup_slides':len(d.items)-main_count,'all_source_tables_preserved':len(base.TABLES),
            'story_order':[i['title'] for i in d.items[:main_count]],'shape_bounds':'pass','pptx_package':'pass',
            'quantitative_changes':'None; primary noisy-trained cross-evaluation distinguished from matched training',
            'original_versions_retained':True,'preview':'Companion renderer, not Microsoft PowerPoint export'}
    (ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':build()
