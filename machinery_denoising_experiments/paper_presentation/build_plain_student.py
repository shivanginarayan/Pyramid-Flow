"""Plain student presentation based on the user's progress-PPT style."""
from pathlib import Path
import json
import math
import zipfile

import fitz
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

import build_presentation as base
import build_defense_presentation as layout
import build_simple_story as story

ROOT = Path(__file__).resolve().parent / 'plain_student_version'


def build():
    ROOT.mkdir(exist_ok=True)
    (ROOT / 'previews').mkdir(exist_ok=True)
    story.ROOT = ROOT
    layout.ROOT = ROOT
    layout.SPEAKER_NOTES = {}
    d = story.StoryDeck()
    d.ppt.core_properties.title = 'Machinery Audio Denoising Using FlowSE'
    d.ppt.core_properties.subject = 'Simple student presentation: FlowSE, PF, and condition classification'

    def page(title, lines, note='', footer=''):
        d.slide(title)
        for j, line in enumerate(lines):
            d.text(.80,1.95+j*1.00,11.75,.88,line,25)
        d.note(note or 'Explain the points in order. These describe the implemented experiment, not all machinery systems.')
        d.finish(footer)

    def table(title, intro, rows, conclusion, note='', footer='', size=21):
        d.slide(title)
        d.text(.80,1.76,11.75,.78,intro,23)
        d.table(rows,x=.80,y=2.75,w=11.75,h=2.95,size=size,
                widths=[2.0]+[1.0]*(len(rows[0])-1))
        d.text(.80,6.04,11.75,.72,conclusion,23)
        d.note(note or 'Read the comparison in the table. Values are from the latest manuscript. The same test examples were used for each row.')
        d.finish(footer)

    d.slide('Machinery Audio Denoising Using FlowSE')
    d.text(.82,2.35,11.5,1.30,'Removing workshop noise and checking\nthe motor condition',32)
    d.text(.85,4.70,11.2,.90,'Name: [Your name]\nMaster’s thesis presentation',22)
    d.note('Replace the name before presenting. I use FlowSE for machinery denoising. I compare it with PF and simpler methods. Then I check whether the denoised sound helps condition classification.')
    d.finish()

    page('What is machinery noise?',[
        'A microphone records the motor and the sounds around it.',
        'These extra sounds can come from drills, grinders, saws, or other machines.',
        'I want to remove the background noise and keep the motor sound.'
    ])
    page('Why did I choose machinery audio?',[
        'Motor sounds can help us check the operating condition.',
        'A microphone can record sound without touching the motor.',
        'But workshop noise can hide useful motor patterns.',
        'So I wanted to check if denoising helps condition classification.'
    ])
    table('What methods are used for denoising?',
          'I tested these methods as baselines.',[
        ['Method','What it does'],
        ['Spectral subtraction','Estimates noise and subtracts it'],
        ['Wiener filtering','Uses signal and noise estimates'],
        ['CNN denoiser','Learns a noisy-to-clean mapping'],
        ['Autoencoder','Learns to reconstruct a clean signal']],
        'Filters need a good noise estimate. Learned models need suitable training data.',
        footer='Related work: Liu et al.; Kim and Kim; Tran et al. [1–3]',size=20)
    page('Why did I try a flow-based model?',[
        'Flow matching had already been used for speech enhancement.',
        'It learns how to update a representation over several steps.',
        'I wanted to test this approach on motor recordings.',
        'I checked both denoising error and condition classification.'
    ],note='Flow matching learns a velocity field. FlowSE starts from Gaussian noise and uses the noisy motor spectrogram as a condition. It is not automatically faster or better than other models.',footer='FlowSE: Wang et al., Interspeech 2025 [4]')
    table('Dataset used',
          'I used clean IDMT motor clips and added DataSEC workshop noise.',[
        ['Split','Clean clips','Stored noisy–clean pairs'],
        ['Training','248','711'],['Validation','54','158'],['Testing','55','159'],
        ['Total','357','1,028']],
        'Each clip is 3 seconds. The labels are good, broken, and heavy load.',
        note='Counts of clean clips are before mixture filtering. Initially there were 1,071 pairs. The final stored set has 1,028. All 43 excluded rows had common gain below 0.25, but the filter script was not retained. Clips were split before mixing. Parent clean recordings and engine groups are shared across splits.',
        footer='IDMT-ISA Electric Engine [6]; DataSEC [7]',size=20)
    page('How did I add noise?',[
        'Noise types: air compressor, drill, grinder, jackhammer, and saw.',
        'Each clean clip was assigned one noise type in a repeating order.',
        'A noise file and crop were selected using a fixed random seed.',
        'The same crop was mixed at −6, 0, and +6 dB.'
    ],note='Each source was not mixed with every noise category. At minus 6 dB noise power is greater than motor power; at zero they are equal; at plus 6 dB motor power is greater. Clean source clips and noise recording files were separated across splits. A shared gain prevented clipping when needed.')
    page('What did I give the models?',[
        'I converted the waveform into a log-Mel spectrogram using TorchAudio.',
        'Sample rate: 44.1 kHz. FFT size: 2,048. Hop size: 512.',
        'Each clip had 128 Mel bands and 259 time frames.',
        'I used fixed normalization values from the clean training clips.'
    ],note='Power Mel spectrograms were transformed with log(Mel + 1e-6). One global mean and standard deviation came from the 248 distinct clean training clips. The same values were used for all input types. Both denoisers and the classifier work directly on normalized log-Mel values; waveform reconstruction is not needed for the main classification pipeline.')
    page('What is FlowSE?',[
        'FlowSE is a transformer model made for speech enhancement.',
        'I used its open-source DiT and flow-matching model.',
        'I changed the input and output from 100 to 128 Mel bands.',
        'I trained it from scratch using the machinery pairs.'
    ],note='The speech setup uses 24-kHz audio and 100 Mel bands. Our stored frontend uses 44.1 kHz and 128 bands. The released speech weights were not used. A null text token replaced transcripts. The original waveform frontend and vocoder were not used.',footer='FlowSE: Wang et al. [4]')
    d.slide('How does FlowSE work?')
    d.image('original_flowse',.80,1.70,11.75,3.55)
    d.text(.82,5.58,11.6,1.05,'The noisy spectrogram guides a transformer.\nThe transformer predicts updates to produce a clean spectrogram.',24)
    d.note('The figure is from Wang et al., Figure 1. It shows the published speech model. My version uses 128 Mel bands, a null text token, and no vocoder. The flow state begins as Gaussian noise. The observed noisy recording is a separate condition and is not the initial flow state. The adapted full diagram is in the existing technical backup deck.')
    d.finish('FlowSE architecture: Wang et al. [4], Fig. 1. The figure shows the published speech setup.')
    page('Training and testing FlowSE',[
        'Training used 711 noisy–clean pairs and 158 validation pairs.',
        'The model learned updates that move Gaussian noise toward the clean target.',
        'AdamW learning rate: 0.000075. Effective batch size: 3.',
        'The first run completed 21 epochs. Testing used 24 Euler steps.'
    ],note='The noisy spectrogram remains a condition during both training and inference. Maximum 50 epochs, patience 10, validation flow-loss checkpoint selection. Each Euler step calls the velocity model once. No clean target is given during inference. Additional training seeds are reported later. Training used bfloat16 autocast; the measured inference configuration used float32.')
    table('Experiment 1: Compare denoising results',
          'I tested all methods on the same 159 noisy–clean pairs.',[
        ['Method','Mean log-Mel MSE'],['Noisy input','2.762'],
        ['Spectral subtraction','2.427'],['Iterative Wiener','12.448'],
        ['CNN denoiser','0.559'],['Waveform autoencoder','1.555'],
        ['FlowSE','0.116']],
        'FlowSE had the lowest error. All 159 mixtures improved.',
        note='These are original seed-42 denoiser results. Lower normalized log-Mel MSE is better. It measures spectrogram error against the clean target, not waveform quality or fault accuracy. The library Wiener configuration performed poorly; this does not prove all Wiener methods are poor.',size=19)
    page('Why did I also test Pyramidal Flow?',[
        'PF is another flow-based model. It was made for video generation.',
        'It uses coarse, middle, and fine stages with one shared transformer.',
        'I wanted to check how this pyramid worked on motor spectrograms.',
        'I fine-tuned the pretrained PF weights instead of training from scratch.'
    ],note='PF is a three-stage spatial pyramid, not a three-dimensional audio model. The video paper motivates computation savings relative to video configurations; it does not imply PF must be cheaper than FlowSE for audio. Architecture, size, initialization and training budget differ.',footer='Pyramidal Flow: Jin et al., ICLR 2025 [5]')
    page('How did I use PF?',[
        'I padded and packed the log-Mel spectrogram using pixel unshuffle.',
        'The same transformer processed three resolutions, from coarse to fine.',
        'I used 10 training epochs and 8 Euler steps per stage.',
        'I did not use a video VAE or an audio VAE.'
    ],note='128×259 is padded to 128×288, then factor-four pixel unshuffle gives 16 channels of 32×72. Packed stage sizes are 8×18, 16×36, and 32×72. PF starts from observed noisy representations; FlowSE starts from Gaussian noise conditioned on the noisy representation. PF used AdamW 1e-5 batch3 bfloat16 and validation-selected weights. Only156/158 validation examples contributed due to dropped incomplete batches.')
    table('FlowSE and PF denoising results',
          'Both models used the same stored pairs and clean targets.',[
        ['Model','Mean log-Mel MSE','Mixtures improved'],
        ['Noisy input','2.762','—'],['Three-stage PF','0.472','159/159'],
        ['FlowSE','0.116','159/159']],
        'FlowSE gave lower error in this experiment.',
        note='These are the original seed-42 checkpoints. They differ in architecture, parameter count, pretraining and completed epochs. This is not an isolated test of the pyramid design. All improved refers only to normalized log-Mel MSE.')
    page('Next: Check the motor condition',[
        'Lower denoising error does not always mean better classification.',
        'I used a CNN–TCN based on Liu et al.’s published classifier.',
        'The CNN extracts local features. The TCN models patterns over time.',
        'Its output labels are good, broken, and heavy load.'
    ],note='Our adaptation uses log-Mel inputs, not the paper’s CEEMDAN inputs. CNN channels32/64/128, temporal blocks128/64, dropout0.5. Adam3e-4 batch32 max500 epochs patience10; best validation macro-F1 with loss tie-break. Classifier seeds7,42,123. Heavy load is an operating state, not independently verified physical damage.',footer='CNN–TCN adapted from Liu et al., Measurement 2025 [1]')
    table('Experiment 2: Train the classifier on clean data',
          'I trained on 248 clean clips and validated on 54 clean clips.',[
        ['Test input','Mean accuracy'],['Clean reference','100.00%'],
        ['Noisy input','59.33%'],['CNN-denoised','85.74%'],
        ['PF-denoised','97.48%'],['FlowSE-denoised','100.00%']],
        'Denoising helped the clean-trained classifier.',
        note='Means across classifier seeds7,42,123 on159 test mixture IDs. The original seed-42 denoisers stay fixed. Accuracy sampleSD noisy7.58,CNN4.76,PF0.63,Flow0 percentage points. Each classifier is frozen and receives each test input type without retraining. Clean references repeat across noise variants.',footer='Same 159 test IDs. Mean over 3 classifier seeds.',size=20)
    table('Experiment 3: Train the classifier on noisy data',
          'I trained on 711 noisy mixtures and validated on 158 noisy mixtures.',[
        ['Test input','Mean accuracy'],['Noisy input','100.00%'],
        ['CNN-denoised','98.74%'],['PF-denoised','99.79%'],
        ['FlowSE-denoised','100.00%']],
        'Noisy training already worked well. Denoising added no accuracy gain here.',
        note='Means across3 classifier seeds with original seed42 denoisers frozen. This is cross-evaluation of noisy-trained classifiers, not classifiers trained on denoiser outputs. SD noisy0,CNN0.63,PF0.36,Flow0. All test sources and noise files are separate from training but parent recordings/engine groups overlap.',footer='Same architecture and test IDs. Mean over 3 classifier seeds.')
    table('Experiment 4: Test with stronger noise',
          'I kept the clean-trained classifiers fixed and tested a separate SNR grid.',[
        ['Input SNR','Noisy accuracy','FlowSE accuracy'],
        ['−18 dB','36.97%','83.03%'],['−12 dB','40.61%','95.76%'],
        ['−6 dB','46.06%','100.00%'],['0 dB','55.15%','100.00%'],
        ['+6 dB','67.88%','100.00%']],
        'FlowSE helped, but accuracy still dropped at very strong noise.',
        note='55 pairs at each SNR,275 total. Clean amplitude and noise crops fixed, float mixtures without peak-control; this differs from original gain-controlled159 set. These are3-seed clean-trained means. Noisy-trained raw/FlowSE means at−18 are81.82/81.82, at−12 96.97/100. The full table includesPF/CNN in technical backup.',footer='55 clips per noise level. Mean over 3 classifier seeds.',size=20)
    table('Experiment 5: Test recorded IDMT noise',
          'I also used 2,021 clips from IDMT’s separate noisy recordings.',[
        ['Test input','Clean-trained accuracy','Noisy-trained accuracy'],
        ['Noisy input','97.64%','99.65%'],['PF-denoised','85.37%','99.70%'],
        ['FlowSE-denoised','99.49%','99.69%']],
        'FlowSE helped the clean-trained classifier on average. PF reduced its accuracy.',
        note='Means across3 classifier seeds, denoisers fixed. No paired clean recordings exist here, so no reconstruction error is measured.27 recordings,9 conditions,same engine/state groups. Clean-trained SD2.69/12.58/0.23. Noisy-trained SD0.10/0.09/0.03. Improvements for noisy-trained classifiers are tiny and not evidence of a substantial gain.',footer='Frozen models. Mean over 3 classifier seeds.',size=18)
    table('Did the result repeat with different seeds?',
          'I repeated PF and FlowSE training using seeds 7, 42, and 123.',[
        ['Model','Mean log-Mel MSE','Sample SD','Improved per run'],
        ['PF','0.454','0.017','159/159'],
        ['FlowSE','0.113','0.003','159/159']],
        'FlowSE gave lower error in all three runs.',
        note='All runs use the same fixed test set, not independent machines. Later PF runs preserve training RNG through validation whereas historical seed42 resets global RNG, so PF repeats are not strictly seed-only reproductions. Each FlowSE checkpoint also reached100% with all tested clean/noisy-trained classifiers on the original159 pairs. This is separate from classifier-seed averaging.')
    table('How much computation did the models need?',
          'I measured inference on an NVIDIA A100 80-GB GPU.',[
        ['Model','Parameters','Time per clip','Peak GPU memory'],
        ['CNN denoiser','0.0745 million','0.33 ms','0.028 GiB'],
        ['PF','1,972.06 million','485.90 ms','12.923 GiB'],
        ['FlowSE','335.88 million','398.36 ms','1.286 GiB']],
        'FlowSE was cheaper than PF. The small CNN was much cheaper than both.',
        note='30 timed clips after3 warmups, inputs already onGPU. Excludes loading, preprocessing, transfers, files,classifier. PFbf16 vsFlow/CNNfp32. PFparams exclude frozen textencoder but memory includes it. Bothflowmodels24 velocity evaluations, CNNonepass. MatchedCNN pipeline99.79% vsFlow100% onoriginalset, so cheaperbaseline is competitive.',size=17)
    page('What are the limits of this work?',[
        'The test mixtures came from only 55 clean clips.',
        'Training and testing shared the same longer clean recordings.',
        'Each condition came from a different engine group.',
        'So I cannot claim that the classifier will work on unseen motors.'
    ],note='The model may use engine or recording patterns in addition to condition information. More seeds do not remove this issue. Recorded-noise recordings use the same engine/state groups. The study is exploratory and test results were examined repeatedly. FlowSE andPF configurations also have different training histories.')
    page('What did I find?',[
        'FlowSE gave the lowest denoising error among the tested models.',
        'It helped when the classifier was trained on clean clips.',
        'Training directly on noisy clips was already a strong alternative.',
        'The next step is to test independent motors and recording sessions.'
    ],note='The contribution is adapting and evaluating existing flow models for this machinery task, not inventingFlowSE orPF. The main pipeline is denoising followed by condition classification. EarlierPF-only anomaly andbearing studies remain in the separate full technical backup deck.')

    main_count=len(d.items)
    d.slide('Main references')
    refs=[
        '[1] Liu et al. Acoustic fault diagnosis using improved spectral subtraction and CNN–TCN. Measurement, 2025.',
        '[2] Kim and Kim. Enhancing Sound-Based Anomaly Detection Using Deep Denoising Autoencoder. IEEE Access, 2024.',
        '[3] Tran et al. Denoising Induction Motor Sounds Using an Autoencoder. IEEE SAS, 2023.',
        '[4] Wang et al. FlowSE: Efficient and High-Quality Speech Enhancement via Flow Matching. Interspeech, 2025.',
        '[5] Jin et al. Pyramidal Flow Matching for Efficient Video Generative Modeling. ICLR, 2025.',
        '[6] IDMT-ISA Electric Engine dataset. Zenodo. DOI: 10.5281/zenodo.7551261.',
        '[7] Fredianelli et al. Environmental Noise Dataset for Sound Event Classification and Detection. Scientific Data, 2025.'
    ]
    for j,t in enumerate(refs):d.text(.80,1.85+j*.66,11.75,.59,t,17)
    d.note('Reference numbering follows the manuscript. Full bibliographic details and additional supporting experiments are in the manuscript and existing technical backup deck.')
    d.finish()
    out=ROOT/'machinery_denoising_simple.pptx'
    d.ppt.save(out)
    p=Presentation(out)
    for n,s in enumerate(p.slides,1):
        assert s.notes_slide.notes_text_frame.text.strip()
        for sh in s.shapes:
            assert sh.left>=0 and sh.top>=0
            assert sh.left+sh.width<=p.slide_width+1000,(n,sh.name)
            assert sh.top+sh.height<=p.slide_height+1000,(n,sh.name)
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    pdf=fitz.open()
    for item in d.items:
        page_=pdf.new_page(width=960,height=540)
        page_.insert_image(page_.rect,filename=str(ROOT/item['preview']))
    pdf.save(ROOT/'machinery_denoising_simple_preview.pdf',deflate=True)
    pdf.close()
    sheet=Image.new('RGB',(1600,225*math.ceil(len(d.items)/4)),'#dddddd')
    for j,item in enumerate(d.items):
        im=Image.open(ROOT/item['preview']);im.thumbnail((400,225))
        sheet.paste(im,((j%4)*400,(j//4)*225))
    sheet.save(ROOT/'overview.png')
    (ROOT/'speaker_notes.txt').write_text('\n\n'.join(f"Slide {i['number']}: {i['title']}\n{i['speaker_notes']}" for i in d.items))
    (ROOT/'slide_manifest.json').write_text(json.dumps(d.items,indent=2,ensure_ascii=False))
    (ROOT/'validation.json').write_text(json.dumps({'slides':len(p.slides),'story_slides':main_count,'package':'pass','shape_bounds':'pass','preview':'Companion renderer; not a PowerPoint export','reference_style':'Plain headings, short sentences, experiment tables','older_versions_retained':True},indent=2))
    print(out)
    print('Slides:',len(p.slides))


if __name__=='__main__':build()
