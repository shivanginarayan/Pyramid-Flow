"""A simpler, first-person presentation, with the research choices explained first.

Reuse the verified manuscript tables and layout. Keep the earlier presentation
unchanged and save this version in student_version/.
"""
from pathlib import Path
import json
import shutil

import build_presentation as base

HERE = Path(__file__).resolve().parent
DEST = HERE / "student_version"

TITLES = {
    'Does denoising improve condition classification?': 'What I wanted to check',
    'The end-to-end pipeline': 'This is the pipeline I used',
    'Dataset: 357 clean clips, 1,028 retained pairs': 'The dataset I used',
    'Noise mixing and the shared representation': 'How I added noise and prepared the audio',
    'Pyramidal Flow: published spatial-pyramid structure': 'Pyramidal Flow: the paper’s model',
    'Adapted PF: direct Mel input, three shared stages': 'What I changed in PF for motor audio',
    'PF: training and inference': 'How I trained and tested PF',
    'FlowSE: published architecture': 'FlowSE: the paper’s model',
    'Adapted FlowSE: conditional Mel-to-Mel denoising': 'What I changed in FlowSE for motor audio',
    'FlowSE: a different flow starting point': 'How FlowSE learns to denoise',
    'CNN–TCN: published classifier architecture': 'CNN–TCN: the classifier from the paper',
    'Adapted CNN–TCN: three operating states': 'My adapted CNN–TCN classifier',
    'Three classifier training protocols': 'I trained the classifier in three ways',
    'Evaluation: quality, diagnosis, and robustness': 'How I checked the results',
    'Reconstruction: FlowSE has the lowest test MSE': 'FlowSE gave the lowest reconstruction error',
    'Reconstruction is consistent across training runs': 'I repeated denoiser training with three seeds',
    'Clean-trained classifiers benefit from denoising': 'Denoising helped the clean-trained classifier',
    'Clean-trained CNN–TCN: accuracy and macro-F1': 'Results when I trained CNN–TCN on clean audio',
    'Noisy-trained CNN–TCN is already at ceiling': 'What happened when I trained CNN–TCN on noisy audio?',
    'Matched pipelines confirm the strong noisy baseline': 'What if I train and test on denoised audio?',
    'Stronger noise: the benefit depends on classifier training': 'What happened when I added stronger noise?',
    'Recorded IDMT noise: FlowSE is more consistent': 'I also tested the noisy recordings supplied by IDMT',
    'Classification across denoiser checkpoints': 'Did the result change with the denoiser seed?',
    'Computation: small CNN is a strong low-cost control': 'How much time and GPU memory did the models use?',
    'What do these results establish?': 'What I learned from these results',
    'Limitations that matter for interpretation': 'What I cannot claim from this dataset',
    'Conclusion': 'My conclusion',
    'Supporting experiments: scope and protocols': 'Other experiments I tried',
    'ASDKit: PF improves mixture-level anomaly detection': 'ASDKit: PF helped with anomaly detection',
    'Additional anomaly analyses: outcomes depend on the detector': 'PF did not help every anomaly detector',
    'Exploratory waveform comparison on IDMT': 'My IMCRA–ISSA comparison on IDMT',
    'Bearing Data A: a separate exploratory protocol': 'The separate bearing-data experiment',
    'Bearing Data A: waveform reconstruction results': 'Bearing-data results',
    'Detailed reconstruction by test subgroup': 'Reconstruction results for each test group',
    'Detailed severity results: all methods and classifier seeds': 'Full results at each noise level',
}

WORDING = {
    'For condition classification': 'Denoise the audio, then classify the motor condition',
    'Pyramidal Flow and adapted FlowSE\nIDMT–DataSEC paired recordings • CNN–TCN condition classifier':
        'My experiments with Pyramidal Flow and FlowSE\nIDMT motor recordings + DataSEC workshop noise',
    'Workshop noise can hide machinery sound patterns.': 'Can I remove workshop noise without losing the motor sound patterns?',
    'We compare PF and FlowSE on the same paired noisy–clean recordings.': 'How do PF and FlowSE compare on the same noisy–clean pairs?',
    'We test classifiers trained on clean, noisy, and denoised inputs.': 'Does the answer change if I train the classifier on clean, noisy, or denoised audio?',
    'We measure reconstruction, classification, robustness, and computation cost.': 'I checked MSE, classification accuracy, stronger noise, and GPU cost.',
    'Shared normalized log-Mel frontend.': 'I convert the waveform to a normalized log-Mel spectrogram.',
    'PF or FlowSE denoising; separate alternative paths.': 'I denoise it with either PF or FlowSE. They are separate experiments.',
    'CNN–TCN predicts good, broken, or heavy load.': 'CNN–TCN predicts good, broken, or heavy load.',
    'Direct noisy-input classification provides the control.': 'I also give the noisy input directly to CNN–TCN and compare.',
    'Paired data construction': 'How I made the pairs',
    'Shared frontend': 'How I represent the audio',
    'One assigned category and selected crop per clean clip; reuse at −6, 0, +6 dB.': 'For each clean clip, I picked one assigned noise category and crop. I reused it at −6, 0, and +6 dB.',
    'Split noise recording files before mixing; preserve SNR with a common gain.': 'Noise files were split before mixing. I used the same gain on the clean target and mixture to keep the SNR.',
    'log(Mel + 10⁻⁶); global clean-training normalization.': 'I apply log(Mel + 10⁻⁶), then normalize using clean training data.',
    'The published video method; our changes are shown on the next slide.': 'This is the video method from the PF paper. The next slide shows my changes.',
    'Observed noisy start • No video VAE • One temporal slice • 24 velocity evaluations': 'I start from the noisy input, skip the video VAE, and use 8 steps in each of 3 stages.',
    'Pad 128 × 259 to 128 × 288; pixel-unshuffle into 16 × 1 × 32 × 72.': 'I pad the Mel from 128 × 259 to 128 × 288 and pack it using pixel unshuffle.',
    'Predict a stage velocity: Vₛ = Aₛ − Bₛ; mask padded positions in the MSE loss.': 'PF learns a velocity for each stage: Vₛ = Aₛ − Bₛ. Padded values are masked in the loss.',
    'Fine-tune pretrained weights: 10 epochs, AdamW, learning rate 10⁻⁵, batch size 3.': 'I fine-tuned pretrained PF for 10 epochs: AdamW, learning rate 10⁻⁵, batch size 3.',
    'Eight Euler steps per stage; upsample estimated clean structure and mix with the noisy next scale.': 'At test time, I use 8 Euler steps per stage. I upsample the estimate and mix it with the next noisy scale.',
    'Published speech pipeline includes optional transcripts and a vocoder.': 'The speech version can use transcripts and a vocoder to get a waveform.',
    '128 bands • Null text token • Random initialization • No vocoder in the classification pipeline': 'I use 128 Mel bands, no transcript content, random initialization, and no vocoder.',
    'ε is Gaussian noise; X is the paired clean Mel target.': 'Here, ε is Gaussian noise and X is the clean Mel target.',
    'The observed noisy Mel Y is a separate condition throughout the flow.': 'The noisy motor Mel Y is a separate condition. It stays available during the flow.',
    'Train from scratch: AdamW, learning rate 7.5 × 10⁻⁵; effective batch size 3.': 'I trained it from scratch: AdamW, learning rate 7.5 × 10⁻⁵, effective batch size 3.',
    'Validation selects the checkpoint; inference uses 24 uniform Euler steps.': 'I picked the checkpoint using validation loss. At test time, I use 24 Euler steps.',
    'Source dimensions belong to the published model, not our implementation.': 'The sizes in this picture are from the paper. My input and output sizes are different.',
    '128 Mel input channels • Three CNN blocks • Two temporal blocks • Three class logits': 'My input has 128 Mel channels. The output is good, broken, or heavy load.',
    'Same architecture and optimization settings. Classifier seeds: 7, 42, 123.\nTest set is fixed at 159 mixture IDs; test inputs never retrain the classifier.': 'I kept the architecture and training settings the same, with seeds 7, 42, and 123.\nEach trained classifier stays fixed while I test the same 159 mixture IDs.',
    'Reconstruction: normalized log-Mel MSE and count improved relative to noisy input.': 'MSE: how close is the denoised Mel to the clean target? I also count how many clips improved.',
    'Classification: accuracy, macro-F1, and per-class recall.': 'Classification: does CNN–TCN still get the condition right? I use accuracy, macro-F1, and recall.',
    'Repeat denoiser and classifier seeds separately; report mean and sample SD.': 'I repeat denoiser and classifier training separately and report mean and sample SD.',
    'Stress tests: stronger synthetic noise and 2,021 separately recorded IDMT clips.': 'I also test stronger added noise and 2,021 noisy clips supplied with IDMT.',
    'Resources: 30 clips after three warm-up clips on an A100 80-GB GPU.': 'For GPU cost, I measure 30 clips after 3 warm-up clips on an A100 80-GB GPU.',
    'PF and FlowSE improve all 159 test mixtures on normalized log-Mel MSE.': 'Both PF and FlowSE reduced Mel MSE for all 159 test mixtures.',
    'Mean MSE: PF 0.454; FlowSE 0.113. Both improve every mixture in every run.': 'Across the runs, mean MSE was 0.454 for PF and 0.113 for FlowSE. Every mixture improved.',
    'PF: 97.48%; FlowSE: 100%; noisy input: 59.33% mean accuracy.': 'Mean accuracy went from 59.33% on noisy input to 97.48% with PF and 100% with FlowSE.',
    'Noisy input and FlowSE both reach 100% accuracy; denoising adds no gain here.': 'The noisy-trained classifier already got 100%. FlowSE kept that result but did not improve it.',
    'Direct noisy classification matches the FlowSE pipeline on this test set.': 'Training directly on noisy audio gave the same accuracy as the FlowSE pipeline here.',
    'FlowSE reaches 100% across these combinations; lower PF MSE does not always mean higher accuracy.': 'FlowSE gave 100% in these combinations. For PF, lower MSE did not always give better accuracy.',
    'CNN: 0.33 ms/clip and 99.79% matched-pipeline accuracy; FlowSE: 398.36 ms and 100%.': 'The small CNN took 0.33 ms/clip with 99.79% accuracy. FlowSE took 398.36 ms with 100%.',
    'FlowSE gives the lowest reconstruction error among the tested configurations.': 'FlowSE gave the lowest reconstruction error in my experiments.',
    'Denoising is useful when a clean-trained classifier must handle noisy input.': 'Denoising helped a lot when the classifier was trained on clean audio.',
    'Representative noisy training can already solve this selected test set.': 'When I trained on the added-noise mixtures, the classifier already got 100% on the main test set.',
    'The reconstruction, classification, and computation trade-offs must be considered together.': 'So I cannot pick a model using only MSE. I also need to look at classification and compute cost.',
    'Condition and engine identity are associated; classifiers may learn engine or recording cues.': 'Each condition comes from a different engine group. The classifier may learn the engine sound, not only the condition.',
    'Train, validation, and test clips share three parent clean recordings.': 'The clips are split, but they still come from the same three longer clean recordings.',
    '159 mixtures represent 55 clean sources; 2,021 recorded clips are also correlated.': 'The 159 mixtures come from only 55 clean clips. Clips from one long recording are also related.',
    'The recorded-noise evaluation uses the same engine groups, including replayed noise.': 'The supplied noisy recordings use the same engine groups. Some noise was played through speakers.',
    'Repeated test inspection makes the overall study exploratory.': 'I checked this test set many times during the work. I should treat the results as exploratory.',
    'Both PF and FlowSE reduce Mel reconstruction error on the synthetic IDMT–DataSEC mixtures.': 'Both PF and FlowSE reduced Mel error on the IDMT–DataSEC mixtures.',
    'Adapted FlowSE is stronger and more consistent than PF in the tested clean-trained pipeline.': 'FlowSE worked better than PF in my tested clean-trained pipeline.',
    'Denoising is not always needed: noisy-trained CNN–TCN already reaches 100% on the primary test set.': 'But denoising did not always help. Noisy-trained CNN–TCN already got 100% on the main test set.',
    'The next validation target is independent machinery, recording sessions, and noise conditions.': 'I still need independent motors and recording sessions before making a broader fault-detection claim.',
    'ASDKit: fixed spectrogram frontend + cosine 1-nearest-neighbor scoring; no neural training.': 'I tried ASDKit: spectrogram features + cosine 1-nearest-neighbor. This version has no trained neural weights.',
    'Good and heavy load are normal; broken is anomalous.': 'For anomaly detection, I treated good and heavy load as normal, and broken as anomalous.',
    'Normal reference: 453 training mixtures; cutoff: 95th percentile of 101 normal validation scores.': 'I built the normal reference from 453 training mixtures. I set the cutoff using 101 normal validation scores.',
    'Additional tests: local-density normalization, frozen FISHER embeddings, adapted AEGAN–AD.': 'I also tried local-density normalization, frozen FISHER embeddings, and an adapted AEGAN–AD.',
    'These anomaly tests use PF outputs, not FlowSE outputs.': 'These anomaly tests used PF outputs. I did not run the same tests with FlowSE.',
    'PF beats our adaptive reproduction on 90/90, but beats noisy waveform SNR on only 58/90.': 'PF had higher waveform SNR than my adaptive reproduction on 90/90 clips, but beat the noisy input on only 58/90.',
    'FlowSE has lower mean MSE than PF in each listed subgroup.': 'FlowSE gave lower mean MSE than PF in each group shown here.',
}


class StudentDeck(base.Deck):
    def __init__(self):
        super().__init__()
        self.added_intro=False
        self.ppt.core_properties.subject='Student presentation: motivation, model choices, methods, results, limitations'

    def slide(self,title,section='MAIN STUDY',subtitle=None):
        return super().slide(TITLES.get(title,title),section,subtitle)

    def text(self,x,y,w,h,text,size=22,bold=False,color='111111',align='left'):
        return super().text(x,y,w,h,WORDING.get(text,text),size,bold,color,align)

    def bullets(self,items,**kwargs):
        return super().bullets([WORDING.get(item,item) for item in items],**kwargs)

    def finish(self,footer=''):
        super().finish(footer)
        if len(self.items)==1 and not self.added_intro:
            self.added_intro=True
            self.introduction()

    def intro_slide(self,title,bullets,note,footer):
        self.slide(title,section='WHY I STARTED THIS PROJECT')
        self.bullets(bullets,size=24,gap=1.07)
        self.note(note)
        self.finish(footer)

    def introduction(self):
        self.intro_slide('Why I picked machinery audio',[
            'I wanted to check if a machine’s sound can help us tell its operating condition.',
            'A microphone can record the sound without attaching a sensor to the motor.',
            'In a workshop, the microphone also picks up tools, other machines, and people.',
            'So my question was: can I clean the audio first and then classify the condition?'],
            'This explains the purpose of the study. Do not claim that audio replaces vibration/current sensors or that our dataset proves detection of early physical faults.',
            'Acoustic condition monitoring • Motivation from the papers discussed in the manuscript [1–3]')

        self.intro_slide('How this is usually done in the papers I reviewed',[
            'Record the machine sound and extract features, such as a spectrogram.',
            'Give those features to a classifier, or compare them with normal recordings.',
            'Some methods clean the sound first using spectral subtraction, Wiener filtering, or an autoencoder.',
            'For example, Liu et al. used IMCRA–ISSA, CEEMDAN, and CNN–TCN.'],
            'This is a summary of representative papers, not a complete claim about current industrial practice. Classification uses labelled conditions. Anomaly detection learns a reference from normal sounds. These are different tasks.',
            'Examples from reviewed work [1–3]; these methods are not all the same pipeline')

        self.intro_slide('Why noise became the main problem',[
            'The recording contains both the motor sound and the background noise.',
            'Noise can hide useful patterns, but a denoiser can also remove useful motor information.',
            'A lower reconstruction error does not automatically mean better classification.',
            'That is why I checked both denoising quality and the condition predicted after denoising.'],
            'The fault-preservation concern is a motivation and evaluation question. Disagreement or classifier changes alone do not prove that a specific fault feature was removed.',
            'My evaluation has two parts: reconstruction first, then condition classification')

        self.intro_slide('Why I used IDMT and added workshop noise',[
            'To train and evaluate denoising, I needed a noisy clip and its matching clean target.',
            'IDMT had clean motor recordings, but its supplied noisy recordings did not have matching clean targets.',
            'So I added DataSEC workshop noise to the clean IDMT clips and saved the pairs.',
            'This gave me known targets at −6, 0, and +6 dB without trying to match separate recordings.'],
            'IDMT was a practical choice because clean recordings and condition labels were available in our setup. It is not claimed to be the only dataset with clean audio. IDMT pure recordings have no additional background noise; they are not guaranteed noiseless or anechoic.',
            'IDMT [6] + DataSEC [7] • Synthetic paired data, not naturally paired workshop recordings')

        self.intro_slide('Why I tried flow-based models',[
            'Flow matching trains a model to predict a velocity: which direction the representation should move.',
            'At test time, I follow that learned velocity over a number of steps to get a clean estimate.',
            'Flow matching had already been used for speech enhancement, so I wanted to try it on motor sound.',
            'I still needed to compare it with simpler denoisers. A flow model is not automatically better or faster.'],
            'The learned path is in a representation space, not physical airflow. Our PF starts from the observed noisy representation; FlowSE starts from Gaussian noise and conditions on the noisy representation. Both use multiple velocity evaluations, not a single forward pass.',
            'Flow matching = learn a velocity field, then integrate it • Audio example: FlowSE [4]')

        self.intro_slide('What PF is and why I started with it',[
            'Pyramidal Flow was made for video generation. It uses coarse, middle, and fine spatial stages.',
            'It uses smaller resolutions first to reduce video-generation cost, with one shared transformer across stages.',
            'I wanted to check if this coarse-to-fine idea could also work on machinery spectrograms.',
            'Pretrained weights were available, so I fine-tuned PF and replaced the video VAE path with direct Mel packing.'],
            'The original PF motivation was reducing video generation computation by using lower resolutions early. This motivated exploration; it did not establish that the video-sized model would be efficient for small audio spectrograms. Three stages does not mean three dimensions or three separate models.',
            'Pyramidal Flow [5] • My starting question: does the video pyramid idea help machinery audio?')

        self.intro_slide('What FlowSE is and why I added it',[
            'FlowSE is a flow-matching model made for speech enhancement, with open-source code.',
            'It uses noisy Mel spectrograms as a condition and predicts a clean Mel representation.',
            'I added it as an audio-focused comparison to PF, without the three-stage spatial pyramid.',
            'I changed it to 128 Mel bands for our data and trained it from scratch. I did not use its speech checkpoint.'],
            'This refers to Wang et al., FlowSE: Efficient and High-Quality Speech Enhancement via Flow Matching, Interspeech 2025, not a similarly named flow model. Our configuration keeps the noisy condition and null text embedding, starts from Gaussian noise, and uses 24 Euler updates. It is single-scale, not a one-evaluation model. Different initialization and training duration prevent an architecture-only comparison.',
            'FlowSE [4] • Single-scale comparison, not a single-step forward pass')


def main():
    DEST.mkdir(exist_ok=True)
    shutil.copy2(HERE/'source_manuscript.tex',DEST/'source_manuscript.tex')
    base.ROOT=DEST
    base.OUT=DEST/'flow_based_machinery_denoising_student.pptx'
    base.Deck=StudentDeck
    base.build()
    manifest=json.loads((DEST/'slide_manifest.json').read_text())
    report={
        'slides':len(manifest),
        'main_slides':next(item['number'] for item in manifest if item['title']=='My conclusion'),
        'opening_slides':[item['title'] for item in manifest[:10]],
        'previous_version_retained':True,
        'style':'Simple first-person wording; technical terms, all tables and results retained',
    }
    (DEST/'revision_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
