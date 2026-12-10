"""FlowSE-centered defense; PF is a comparison, not the main contribution.

Preserve the source manuscript's full numerical tables in technical backup.
Reuse the defense layout; do not modify existing PPT versions or experiments.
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

import build_presentation as base
import build_defense_presentation as layout

HERE=Path(__file__).resolve().parent
ROOT=HERE/'flowse_focused_version'


class FlowSEDeck(layout.DefenseDeck):
    def finish(self,footer=''):
        return super().finish(footer or 'Adapting FlowSE for machinery denoising and condition classification | Defense draft')


def build():
    ROOT.mkdir(exist_ok=True);(ROOT/'assets').mkdir(exist_ok=True)
    # Redirect the reused layout's outputs, retaining the earlier deck.
    layout.ROOT=ROOT
    layout.SPEAKER_NOTES={}
    old=HERE/'defense_version'/'assets'
    for file in ('real_clean_noisy_example.png','example_provenance.json'):
        shutil.copy2(old/file,ROOT/'assets'/file)
    example=ROOT/'assets'/'real_clean_noisy_example.png'
    meta=json.loads((ROOT/'assets'/'example_provenance.json').read_text())
    d=FlowSEDeck()
    d.ppt.core_properties.title='Adapting FlowSE for Machinery Sound Denoising and Condition Classification'
    d.ppt.core_properties.subject='FlowSE-centered thesis-defense presentation; PF is an alternative flow-model comparison'

    # 01 — Title states the specific method and the adaptation.
    d.slide('Adapting FlowSE for Machinery Sound Denoising',section='MASTER’S THESIS DEFENSE | DRAFT')
    d.text(.65,1.85,11.8,.75,'And condition classification',34,bold=True)
    d.text(.68,3.04,8.58,.90,'Can an audio enhancement model help us\nrecognize a motor’s operating condition?',26)
    d.text(.68,4.58,8.60,1.15,'Author Name\nDepartment and Institution\nSupervisor: [Name]  |  Defense date: [Date]',18,color='555555')
    d.panel(10.12,2.12,2.53,3.45)
    d.text(10.35,2.44,2.04,.45,'MAIN METHOD',13,bold=True,color='555555')
    d.text(10.35,3.20,2.04,.65,'FlowSE',29,bold=True)
    d.text(10.35,4.20,2.04,.90,'PF: comparison\nCNN–TCN: evaluation',17)
    d.note('My work adapts FlowSE, a speech-enhancement flow model, to machinery sound denoising and evaluates its outputs using condition classification. PF is an alternative flow-based comparison. I am not claiming a new FlowSE architecture. Replace the author, supervisor, institution, and date placeholders before presenting.')
    d.finish('FlowSE: main machinery denoiser | PF: alternative flow design | CNN–TCN: condition classifier')

    # 02 — One clear question and the argument to be defended.
    d.slide('The question behind this work',section='01 | MOTIVATION AND CONTRIBUTION')
    d.text(.75,1.98,11.80,1.15,'Can adapted FlowSE denoise motor sound\nand help condition classification?',32,bold=True)
    for x,kicker,body in [(.65,'01  MOTIVATION','Why motor audio\nand why FlowSE'),(3.83,'02  ADAPTATION','What I changed\nfor machinery data'),(7.01,'03  EVALUATION','Quality, classification\nand PF comparison'),(10.19,'04  LIMITS','When it helps\nand when it does not')]:
        d.card(x,4.10,2.52,1.65,kicker,body,18)
    d.note('The main question concerns one adapted FlowSE configuration and one selected machinery setup. I will first explain the motivation, then the adaptation, then the controls and evidence. The main presentation has 22 slides for roughly 20 minutes. Detailed experiments and tables remain in backup. PF provides a comparator, not independent evidence of FlowSE generalization.')
    d.finish()

    # 03 — Actual motor example makes the problem concrete.
    d.slide('I picked machinery audio because noise can hide useful motor patterns',section='01 | MOTIVATION AND CONTRIBUTION')
    d.image_file(example,.65,2.10,8.70,3.5)
    d.card(9.55,2.12,3.12,3.50,'WHY THIS PROBLEM','A non-contact way\nto record a motor\n\nBut nearby tools and\npeople are recorded too',21)
    d.takeaway('The aim is to remove interference while keeping the information needed for classification.')
    d.note('Audio offers non-contact monitoring, but the microphone captures both the target machine and the workshop. This is a real held-out good-motor plus saw-noise pair at minus 6 dB. It is the upper-median noisy-MSE example among the 50 retained minus-6-dB test mixtures, with shared grayscale limits. It illustrates the input problem, not average denoising performance. I do not claim audio replaces vibration or current sensing.')
    d.finish(f"Actual held-out pair {meta['pair_id']} | {meta['state']} motor + {meta['noise']} | −6 dB | IDMT [6], DataSEC [7]")

    # 04 — Literature motivates FlowSE, not a universal novelty claim.
    d.slide('The next question is what denoising adds before classification',section='01 | MOTIVATION AND CONTRIBUTION')
    d.table([['In the papers I reviewed','What it provides','What I test here'],
             ['Filtering / autoencoders [1–3]','Clean the signal before diagnosis','Compare with a learned flow denoiser'],
             ['FlowSE: speech enhancement [4]','An audio-focused flow model','Adapt it to motor Mel spectrograms'],
             ['PF: video generation [5]','A coarse-to-fine flow design','Use it as an alternative flow comparison']],
             x=.65,y=2.03,w=12.0,h=2.68,size=20,widths=[1.4,1.35,1.6])
    d.text(.78,5.07,11.8,.75,'My evaluation asks both: “Is the output closer to clean?”\nand “Does that output help the condition classifier?”',24,bold=True)
    d.note('Liu et al. combine IMCRA–ISSA, CEEMDAN, and CNN–TCN. Other reviewed papers use autoencoders. FlowSE was developed for speech; PF was developed for video. Their publications motivate my experiment but do not provide directly comparable machinery scores. This is a representative review and a study-specific evaluation question, not a claim that nobody has examined denoising and diagnosis before.')
    d.finish('Representative literature [1–5] | Published scores from different datasets are not direct baselines')

    # 05 — A method-specific and honest contribution.
    d.slide('My contribution: a FlowSE adaptation with downstream evaluation',section='01 | MOTIVATION AND CONTRIBUTION')
    d.card(.65,2.12,3.82,3.45,'ADAPT FLOWSE','Use the open-source model with paired machinery log-Mel data.',24)
    d.card(4.76,2.12,3.82,3.45,'TEST ITS USEFULNESS','Check clean-trained, noisy-trained, and denoised-trained CNN–TCN classifiers.',23)
    d.card(8.87,2.12,3.82,3.45,'COMPARE AND CHECK LIMITS','Compare with PF and simpler denoisers, then test noise levels, seeds, and cost.',23)
    d.takeaway('The contribution is the machinery adaptation and evaluation—not a newly invented FlowSE model.')
    d.note('I position adapted FlowSE as the main method. The contribution is its implementation for paired machinery representations and a controlled evaluation of when it supports classification. PF and conventional or small learned baselines help assess the result. The negative noisy-training and compute results are part of the evidence, not results to remove. Joining existing blocks alone is not proof of algorithmic novelty.')
    d.finish()

    # 06 — Retain data provenance and independent-source limits.
    d.slide('IDMT gave me clean targets for training the denoiser',section='02 | FLOWSE MACHINERY PIPELINE')
    for x,number,label in [(.70,'357','selected clean clips'),(4.87,'1,028','retained noisy–clean pairs'),(9.04,'55','clean sources in the test set')]:
        d.text(x,2.07,3.55,.77,number,42,bold=True)
        d.text(x,2.94,3.55,.65,label,20)
    d.table([['Split','Selected clean clips','Retained pairs'],['Train','248','711'],['Validation','54','158'],['Test','55','159']],
            x=.70,y=3.94,w=7.30,h=1.77,size=18,widths=[1,1.7,1.2])
    d.text(8.48,3.91,4.03,1.85,'DataSEC: 5 workshop-noise types\n\nSNRs: −6, 0, +6 dB\n\n3-second clips at 44.1 kHz',19)
    d.takeaway('I added workshop noise because the supplied noisy recordings do not have matching clean targets.')
    d.note('IDMT was a practical dataset choice, not a claim that it is the only dataset with clean audio. Clip counts precede pair filtering. Mixing initially produced 1,071 pairs; 43 exclusions had common gain below 0.25, but the filtering script is missing, so the threshold is inferred from manifests. Each clip receives one assigned noise category and seeded crop, reused across three SNRs. Parent clean recordings and engine groups are shared across clip splits. Noise files are split-disjoint.')
    d.finish('IDMT [6] + DataSEC [7] | Source clips split before mixing | Test mixtures are correlated by source')

    # 07 — The active pipeline has FlowSE only; PF is explicitly outside it.
    d.slide('The main pipeline is FlowSE followed by CNN–TCN',section='02 | FLOWSE MACHINERY PIPELINE')
    d.node(.65,2.42,2.35,1.04,'Noisy waveform\n44.1 kHz')
    d.node(3.39,2.42,2.55,1.04,'Normalized log-Mel\n128 × 259')
    d.node(6.50,2.42,2.35,1.04,'Adapted FlowSE\nDenoised Mel',fill='EEEEEE')
    d.node(9.42,2.42,3.22,1.04,'CNN–TCN\nGood / Broken / Heavy load')
    for a,b in [(3,3.39),(5.94,6.50),(8.85,9.42)]:d.arrow(a,2.94,b,2.94)
    d.arrow(4.66,3.46,4.66,4.36);d.arrow(4.66,4.36,11.03,4.36);d.arrow(11.03,4.36,11.03,3.46)
    d.text(5.40,4.48,5.80,.58,'Direct noisy-input comparison',20)
    d.text(.78,5.30,11.75,.52,'PF and the other denoisers are tested in separate comparison runs.',20)
    d.note('The central pipeline is the adapted FlowSE model and a separate CNN–TCN classifier. It is not a PF-to-FlowSE cascade or joint end-to-end training. The noisy bypass asks whether denoising adds value. PF and other denoisers replace the FlowSE block only in comparison experiments. The shared frontend uses FFT 2048, hop 512, 128 power Mel bands, log(Mel + 1e-6), and clean-training global normalization. Classifiers consume Mel directly.')
    d.finish('FlowSE is the main denoiser | No waveform reconstruction is needed for classification')

    # 08 — Why this particular model, with simple technical explanation.
    d.slide('Why I chose FlowSE as the main model',section='02 | FLOWSE MACHINERY PIPELINE')
    d.card(.65,2.12,3.82,3.45,'ALREADY AUDIO-FOCUSED','It was made for speech enhancement and already works with Mel spectrograms.',23)
    d.card(4.76,2.12,3.82,3.45,'OPEN-SOURCE IMPLEMENTATION','I could use its conditional DiT and flow-matching code as the starting point.',23)
    d.card(8.87,2.12,3.82,3.45,'TESTABLE ON MOTOR SOUND','I could train on noisy–clean motor pairs and check reconstruction and classification.',23)
    d.takeaway('This makes FlowSE a sensible model to adapt; its suitability still needs experimental evidence.')
    d.note('FlowSE refers to Wang et al., Efficient and High-Quality Speech Enhancement via Flow Matching, Interspeech 2025. Its speech origin and Mel representation make it an appropriate adaptation candidate. This is not a claim that speech and motor sound are identical. The final model is single-scale and uses 24 velocity evaluations, not one forward pass. Available speech weights were not used after changing the Mel dimensions.')
    d.finish('FlowSE [4] | Conditional flow matching + diffusion transformer (DiT)')

    # 09 — Concrete differences from the authors' speech implementation.
    d.slide('What I changed from speech FlowSE to machinery FlowSE',section='02 | FLOWSE MACHINERY PIPELINE')
    d.table([['Component','Released speech setup','My machinery setup'],
             ['Audio representation','24 kHz / 100 Mel bands','Stored 44.1 kHz / 128-band log-Mel'],
             ['Text input','Optional speech transcript','Null token; embedding branch retained'],
             ['Initialization','Released speech checkpoint available','Random initialization; no speech weights'],
             ['Output use','Vocoder can generate a waveform','Denoised Mel → CNN–TCN directly']],
            x=.65,y=2.03,w=12.0,h=3.25,size=20,widths=[1,1.65,1.8])
    d.takeaway('I reused the model structure, but trained this adapted configuration from scratch.')
    d.note('The stored Mel pairs are used directly; I did not run the original speech frontend and then pretend it matched our data. Input is transposed to 259 frames by 128 bands and transposed back for classification. The released 100-band checkpoint is not loaded. AdamW learning rate 7.5e-5, effective batch 3, BF16 training, validation early stopping with maximum 50 epochs and patience 10. Seed 42 completed 21 epochs. The null-token text module remains; a null input is not the same as removing all text layers. No vocoder in the main pipeline.')
    d.finish('Same machinery split and normalization as the comparison models | 335.88M parameters')

    # 10 — Preserve the crucial starting-state / observation distinction.
    d.slide('FlowSE learns a clean representation while using noisy Mel as context',section='02 | FLOWSE MACHINERY PIPELINE')
    d.text(.75,1.96,11.8,.62,'Training: Z(t) = (1 − t)ε + tX; target velocity = X − ε',25,bold=True)
    d.node(.72,3.00,2.75,.79,'Current flow state Z(t)',20)
    d.node(.72,4.10,2.75,.79,'Noisy motor Mel Y',20)
    d.node(4.34,3.27,3.18,1.29,'Conditional DiT\nPredict velocity',24)
    d.node(8.48,3.27,3.98,1.29,'24 Euler updates\n→ denoised Mel',23)
    d.arrow(3.47,3.395,4.34,3.915);d.arrow(3.47,4.495,4.34,3.915);d.arrow(7.52,3.915,8.48,3.915)
    d.text(.78,5.21,11.7,.46,'X = clean target; ε = Gaussian noise. The null text token and time embedding also condition the network.',18)
    d.takeaway('Inference starts from Gaussian noise; the observed noisy recording is a separate, fixed condition.')
    d.note('At training, sample Gaussian epsilon and a random interpolation time t. Fit the predicted velocity to X minus epsilon with elementwise MSE. At inference, integrate from Gaussian noise to a clean estimate, with the noisy motor Mel supplied throughout. No clean target is used at inference. The retained text branch receives a null token, timestep embedding conditions the network, and classifier-free guidance is disabled. This is learned multi-step generation, not deterministic direct noisy-to-clean interpolation as in our PF adaptation.')
    d.finish('FlowSE conditional flow objective [4] | Validation-selected checkpoint | 24 model evaluations')

    # 11 — Downstream classifier is the measurement tool, not the novelty claim.
    d.slide('CNN–TCN checks whether the condition can still be recognized',section='02 | FLOWSE MACHINERY PIPELINE')
    d.node(.70,2.30,3.34,1.05,'3 Conv1d blocks\n32 → 64 → 128 channels',21)
    d.node(4.57,2.30,3.34,1.05,'2 residual TCN blocks\n128 → 64; dilation 1, 2',21)
    d.node(8.44,2.30,4.10,1.05,'Average pooling + linear head\n3 operating states',21)
    d.arrow(4.04,2.825,4.57,2.825);d.arrow(7.91,2.825,8.44,2.825)
    for x,kicker,body in [(.70,'CLEAN-TRAINED','248 clean training clips'),(4.79,'NOISY-TRAINED','711 fixed noisy mixtures'),(8.88,'FLOWSE-TRAINED','711 FlowSE outputs')]:
        d.card(x,4.10,3.65,1.45,kicker,body,20)
    d.takeaway('I keep the classifier architecture fixed and change its training inputs.')
    d.note('CNN–TCN is adapted from Liu et al. with log-Mel inputs and three states, without the paper’s CEEMDAN decomposition. Residual, padding, and dropout details include documented local choices. The classifier is trained separately and is frozen during testing. Adam3e-4, batch32, up to500 epochs, patience10, validation macro-F1 and loss select checkpoints. Repeat seeds7,42,123. Other denoiser-specific classifiers also exist for matched comparisons. Clean training uses fewer examples; matched noisy and denoised protocols have equal IDs and counts.')
    d.finish('Classifier based on [1] | Same architecture and hyperparameters across comparison protocols')

    # 12 — PF has a clear supporting role and its cost is not hidden.
    d.slide('PF is the alternative flow-model comparison',section='03 | COMPARISONS AND EVALUATION')
    d.table([['Role','Model','What the comparison asks'],
             ['Main denoiser','Adapted FlowSE','Does the audio-focused flow model help?'],
             ['Alternative flow design','Three-stage PF','Does another flow-based design behave similarly?'],
             ['Small learned baseline','Residual CNN denoiser','Is a much cheaper model already enough?'],
             ['Conventional baselines','Spectral subtraction / Wiener','How do standard signal-processing settings perform?']],
             x=.65,y=2.00,w=12.0,h=3.25,size=20,widths=[1.25,1.35,1.9])
    d.takeaway('PF tests a different flow design; it does not independently prove that FlowSE generalizes.')
    d.note('PF is a pretrained video transformer adapted using direct Mel packing, three spatial stages, and observed noisy starting states. I retain it as an informative comparison, not as validation of FlowSE on independent data. PF and FlowSE have different architectures, parameter counts, initialization, training durations, and paths. This cannot identify one isolated reason for the performance difference. Conventional baselines are library configurations, not exact reproductions of all published machinery algorithms. The waveform autoencoder remains in the full reconstruction table.')
    d.finish('Same stored test mixtures and clean targets | Comparison is between the tested configurations')

    # 13 — Controls and research questions precede the results.
    d.slide('I evaluate FlowSE using four questions',section='03 | COMPARISONS AND EVALUATION')
    for x,y,k,b in [(.65,2.06,'Q1  RECONSTRUCTION','Is the denoised Mel closer to the clean target?'),(6.80,2.06,'Q2  CLASSIFICATION','Does it help clean-trained or noise-trained CNN–TCN?'),(.65,4.12,'Q3  ROBUSTNESS','Does the result hold across noise levels and training seeds?'),(6.80,4.12,'Q4  COMPUTE COST','How expensive is FlowSE compared with PF and the CNN?')]:
        d.card(x,y,5.88,1.65,k,b,22)
    d.note('Primary test:159 mixtures from55 clips. Classification accuracy, macro-F1, recall, and normalized Mel MSE answer different questions. Seed42 denoisers are fixed for primary classifier repetitions; classifier seeds7,42,123. Additional denoiser runs are a separate axis. Severity grid:275 mixtures, same55 sources, unclipped floating-point mixing with fixed clean amplitude. Recorded-noise test:2021 clips from27 files, no clean targets. A10080GB resource timings use30 resident-GPU inputs after3 warm-ups. No test labels select checkpoints.')
    d.finish('Validation-selected checkpoints | Same test IDs | Full tables and standard deviations in backup')

    # 14 — Primary FlowSE result, with the same supporting comparators.
    d.slide('FlowSE gives the lowest reconstruction error in this study',section='04 | FLOWSE RESULTS')
    d.bars(['Noisy','CNN','PF','FlowSE'],[('MSE',[2.762,.559,.472,.116])],.70,2.04,8.25,3.74,'Normalized log-Mel MSE',3.20,'0.000')
    d.text(9.25,2.57,3.30,.84,'0.116',40,bold=True)
    d.text(9.25,3.61,3.30,1.43,'FlowSE MSE\n95.8% below noisy input',23)
    d.takeaway('FlowSE improves all 159 test mixtures on normalized log-Mel MSE.')
    d.note('These are original checkpoint results on the primary159 mixtures. Noisy2.762,CNN.559,PF.472,FlowSE.116; FlowSE mean-error reduction95.80%. PF also improves all159 on this metric. The full table includes spectral subtraction, Wiener filtering, and waveform autoencoder. This is spectrogram reconstruction, not waveform SNR, perceived sound quality, or a direct proof of fault preservation. The three-seed average is0.113 and is reported separately, not substituted into this seed42 row.')
    d.finish('159 paired test mixtures | Original seed-42 flow models | Lower MSE is better')

    # 15 — Main downstream claim is conditional on clean training.
    d.slide('FlowSE restores clean-trained classification on the primary test set',section='04 | FLOWSE RESULTS')
    d.bars(['Noisy','CNN','PF','FlowSE'],[('Accuracy',[59.33,85.74,97.48,100])],.70,2.02,8.25,3.78,'Accuracy (%)',112)
    d.text(9.20,2.50,3.35,.98,'100%',40,bold=True)
    d.text(9.20,3.59,3.35,1.48,'With FlowSE\nvs 59.33% on noisy input',23)
    d.takeaway('The classifier stays fixed: the improvement comes from changing its test input.')
    d.note('Classifiers trained on248 distinct clean clips; validation54; three classifier seeds. Clean references classify at100%. Noisy-input accuracy59.33±7.58, CNN85.74±4.76,PF97.48±.63,FlowSE100±0. FlowSE increase40.67 percentage points. All frozen classifiers see the same159 mixture IDs and seed42 denoiser outputs. The full pipeline did see representative noise through denoiser training, so this is not a pipeline without noisy training data. It is a clean-trained downstream classifier setting.')
    d.finish('Mean across three classifier seeds | Same test IDs | SD and macro-F1 in backup')

    # 16 — Retain the strongest counterexample to a broad necessity claim.
    d.slide('FlowSE does not beat direct noisy training when accuracy is already 100%',section='04 | FLOWSE RESULTS')
    d.text(.75,2.00,11.8,.61,'Matched classifier training and test inputs',23,bold=True)
    d.bars(['Noisy','CNN output','PF output','FlowSE output'],[('Accuracy',[100,99.79,99.16,100])],.78,2.72,11.75,2.99,'Accuracy (%)',113)
    d.takeaway('FlowSE maintains the result, but denoising is not necessary for this selected matched-training test.')
    d.note('Each classifier trains and tests on the same input representation. All matched pipelines use711 training and158 validation examples with the same IDs; test159; classifier seeds7,42,123; originalseed42 denoisers. Noisy100,FlowSE100,CNN99.79,PF99.16. These are not the crossevaluation results of applying PF to an already noisy-trained classifier, which has99.79 rather than99.16. Strong noisy training is a control, not an unwanted result to suppress.')
    d.finish('Equal training/validation mixture counts | Same architecture | Mean over classifier seeds')

    # 17 — Full four-method severity evidence remains visible.
    d.slide('FlowSE helps more when the classifier has only seen clean audio',section='04 | FLOWSE RESULTS')
    rows=base.TABLES['tab:severity'][1:];cats=['−18','−12','−6','0','+6']
    names=['Noisy','CNN','PF','FlowSE'];means=lambda rs,c:[float(r[c].split('±')[0]) for r in rs]
    d.text(.83,2.04,5.60,.41,'Clean-trained classifier',22,bold=True)
    d.text(7.05,2.04,5.60,.41,'Noisy-trained classifier',22,bold=True)
    d.chart(cats,[(n,means(rows[:5],i+2)) for i,n in enumerate(names)],.70,2.62,5.75,3.22,line=True)
    d.chart(cats,[(n,means(rows[5:],i+2)) for i,n in enumerate(names)],6.90,2.62,5.75,3.22,line=True)
    d.takeaway('At −18 dB, noisy-trained models average 81.82% on both raw noisy and FlowSE inputs.')
    d.note('Separate275-pair grid;55 identical sources and assigned noise excerpts at each SNR; fixed clean amplitude with no clipping or level-dependent gain. It differs from original peak-controlled mixing. FlowSE improves clean-trained accuracy from36.97→83.03 at−18dB and40.61→95.76 at−12dB. Noisy-trained raw96.97→FlowSE100 at−12, but same81.82 mean at−18. Outside training SNR range at−18/−12. Frozen denoisers and classifiers; full sample SD table in backup.')
    d.finish('Separate severity grid | Same 55 sources per SNR | x-axis: input SNR in dB')

    # 18 — Recorded results are a scoped transfer check.
    d.slide('FlowSE gives a smaller gain on the supplied IDMT noisy recordings',section='04 | FLOWSE RESULTS')
    d.bars(['Noisy','PF','FlowSE'],[('Clean-trained',[97.64,85.37,99.49]),('Noisy-trained',[99.65,99.70,99.69])],.70,2.02,9.25,3.83,'Accuracy (%)',114)
    d.text(10.18,2.52,2.42,.78,'2,021',35,bold=True)
    d.text(10.18,3.46,2.42,1.58,'clips from\n27 recordings\n\nSame engine groups',18)
    d.takeaway('Clean-trained mean accuracy: 97.64% noisy → 99.49% FlowSE. This is not an unseen-motor test.')
    d.note('Existing frozen seed42 denoisers and three clean/noisy-trained classifier seeds. FlowSE improves clean-trained accuracy in two seeds and decreases it slightly in the third; mean99.49±.23 versus raw97.64±2.69. PF mean85.37±12.58 shows large variation. Noisy-trained inputs are all close to ceiling, and tiny differences are not strong evidence of additional benefit. Same engine groups, some replayed ambience/white noise, talking, and stress recordings. Correlated three-second clips. No paired clean targets, so no reconstruction MSE/SNR is calculated.')
    d.finish('Frozen pipeline | No matching clean targets | Not 2,021 independent machines')

    # 19 — Show individual FlowSE runs and keep PF context.
    d.slide('Three FlowSE training runs show a similar reconstruction result',section='04 | FLOWSE RESULTS')
    for x,seed,value in [(.65,'SEED 7','0.114'),(4.76,'SEED 42','0.116'),(8.87,'SEED 123','0.110')]:
        d.card(x,2.13,3.82,2.10,seed,'MSE\n'+value,30)
    d.text(.78,4.62,11.8,.58,'FlowSE: 0.113 ± 0.003 mean MSE; all 159 mixtures improve in every run.',24,bold=True)
    d.text(.78,5.32,11.8,.44,'PF comparison: 0.454 ± 0.017. All runs use the same fixed test set.',20)
    d.takeaway('Repeatability within this dataset does not establish generalization to new motors.')
    d.note('Denoiser seeds7,42,123. FlowSE unrounded MSE.1140813,.1160732,.1102507, sampleSD.0029592; mean.1134684. Separate classifier seeds and denoiser seeds are not independent datasets. All FlowSE checkpoints obtain100% with all tested clean/noisy-trained classifiers on the primary set, but do not generalize that claim beyond these combinations. PF repeats include the documented validation-RNG implementation difference from historicalseed42, so not strictly seed-only repetitions.')
    d.finish('Denoiser seeds and classifier seeds are separate factors | Same source recordings')

    # 20 — Put FlowSE first but keep the cheaper baseline and measurement limits.
    d.slide('FlowSE is cheaper than PF, but much more expensive than the small CNN',section='04 | FLOWSE RESULTS')
    cards=[(.65,'FLOWSE: MAIN MODEL','398.36 ms','1.286 GiB','335.88M parameters','Matched accuracy: 100%'),
           (4.76,'PF: FLOW COMPARISON','485.90 ms','12.923 GiB','1,972.06M parameters','Matched accuracy: 99.16%'),
           (8.87,'SMALL CNN: LOW-COST BASELINE','0.33 ms','0.028 GiB','0.0745M parameters','Matched accuracy: 99.79%')]
    for x,kicker,time,memory,params,accuracy in cards:
        d.panel(x,2.13,3.82,3.45)
        d.text(x+.23,2.37,3.35,.41,kicker,13,bold=True,color='555555')
        d.text(x+.23,3.02,3.35,.65,time,30,bold=True)
        d.text(x+.23,3.94,3.35,1.30,memory+'\n'+params+'\n'+accuracy,18)
    d.takeaway('FlowSE’s stronger reconstruction must be weighed against its additional inference cost.')
    d.note('A10080GB,30 same ordered clips after3 warm-ups. ResidentGPU denoiserinput→output; excludesfrontend/loading/I/O/transfers/classifier. PF BF16, FlowSE/CNN FP32. PF memory includes frozen text encoder; parameter count excludes it. Training differs:FlowSErandom21completedepochs,PFpretrained10,CNNrandom50. The comparison is between tested configurations, not a single isolated architecture factor. The CNN’s99.79 matched accuracy and0.33ms make it a serious alternative even though its reconstruction MSE is higher.')
    d.finish('Denoiser inference only | Same 30 clips | Precisions and text-encoder memory disclosed')

    # 21 — Keep the limits visible in the main story.
    d.slide('The main limit is that engine identity and condition are linked',section='05 | SCOPE AND CONCLUSION')
    for x,k,b in [(.65,'ENGINE GROUP 1','Good'),(4.76,'ENGINE GROUP 2','Broken'),(8.87,'ENGINE GROUP 3','Heavy load')]:
        d.card(x,2.11,3.82,1.70,k,b,27)
    d.text(.78,4.20,11.8,.87,'The classifier may learn engine or recording cues,\nnot only condition-related patterns.',27,bold=True)
    d.text(.78,5.23,11.8,.50,'Shared parent recordings, correlated noise variants, and repeated test inspection also limit the claim.',19)
    d.takeaway('The results support the tested IDMT setup; independent motors and sessions remain untested.')
    d.note('The clip-level split is not a physical-engine or recording-session split. Each selected state comes from one longer parent pure recording associated with a different engine group. Dataset operating states were simulated through voltage/loading changes, not independently confirmed physical damage. More training seeds do not fix this confounding. Recorded-noise data use the same groups. The study was repeatedly examined during development and should be viewed as exploratory. PF is a same-data comparator and does not supply external validation for FlowSE.')
    d.finish('No claim of independently verified fault diagnosis on unseen machinery')

    # 22 — Specific conclusion with a useful decision boundary.
    d.slide('Conclusion: adapted FlowSE is effective in this tested machinery setup',section='05 | SCOPE AND CONCLUSION')
    for y,n,title,body in [(2.04,'01','It learns machinery denoising','Low Mel MSE and improvement on every held-out mixture in all three runs.'),
                          (3.27,'02','It helps a clean-trained condition classifier','Mean primary-test accuracy rises from 59.33% to 100% with FlowSE.'),
                          (4.50,'03','Its value depends on the use case','No gain over the 100% noisy-trained baseline; the small CNN costs much less.')]:
        d.text(.77,y,.72,.53,n,25,bold=True,color='777777')
        d.text(1.75,y,10.70,.44,title,24,bold=True)
        d.text(1.75,y+.52,10.70,.55,body,20)
    d.takeaway('PF supports the model comparison. Independent engines are the next test of the FlowSE adaptation.')
    d.note('The central contribution is adapting and evaluating FlowSE for machinery sound denoising and condition classification, not inventing FlowSE or proving universal superiority. PF provides an alternative flow-based configuration and shows that flow-based approaches do not all behave identically. FlowSE is particularly useful for the tested clean-trained classifier, but representative noisy training can already be sufficient. Better reconstruction also has a cost. Close with independent motors and sessions as the next validation step. Thank you; detailed supporting material follows for questions.')
    d.finish('Thank you | Questions | Technical backup follows')
    main_count=len(d.items)

    # Preserve all source tables verbatim in the technical appendix.
    descriptions={
      'tab:dataset_split':('Dataset split','Selected clean clips before filtering and retained pairs'),
      'tab:denoise':('All denoising baselines','Same 159 mixtures; original checkpoints'),
      'tab:denoiser_seeds':('PF and FlowSE denoiser seeds','Same fixed test set; mean and sample SD'),
      'tab:groups':('Reconstruction by subgroup','Original seed-42 PF and FlowSE models'),
      'tab:clean_cnn':('Clean-trained CNN–TCN','Three classifier seeds; original seed-42 denoisers'),
      'tab:noisy_cnn':('Noisy-trained CNN–TCN','Cross-evaluation, not the matched-pipeline table'),
      'tab:matched_pipelines':('Matched training and testing','Equal mixture IDs and counts'),
      'tab:severity':('Complete noise-severity results','Separate 275-pair mixing protocol; three classifier seeds'),
      'tab:recorded_noise':('Recorded IDMT noise','Same engine groups; no matching clean targets'),
      'tab:denoiser_seed_classification':('Denoiser × classifier seeds','Each accuracy cell summarizes three classifier seeds'),
      'tab:flow_resources':('Full resource metadata','GPU-resident inference; different precisions retained'),
      'tab:asdkit':('Earlier PF-only ASDKit experiment','Supporting work; these are not FlowSE anomaly results'),
      'tab:extra_asd':('Earlier PF-only anomaly analyses','Supporting work; different adapters/reference protocols'),
      'tab:idmt_imcra':('Earlier PF / IMCRA–ISSA waveform study','Local reproductions; inverse Mel + noisy phase for PF'),
      'tab:data_a':('Separate PF bearing-data study','90 mixtures; not FlowSE evidence on a second dataset'),
    }
    for label,rows in base.TABLES.items():
        title,sub=descriptions[label]
        d.slide(title,section='BACKUP | COMPLETE MANUSCRIPT TABLE',subtitle=sub)
        d.table(rows,x=.65,y=2.28,w=12.0,h=3.90,size=17 if len(rows)<9 else 14,widths=[2.25]+[1]*(len(rows[0])-1))
        d.note('Exact manuscript table '+label+'. '+sub+'. All source values are preserved. Earlier PF-only results are retained for completeness and must not be attributed to FlowSE.')
        d.finish('Backup only | '+label)

    for name,title,source in [
      ('original_flowse','FlowSE: published architecture','Wang et al. [4], Figure 1'),
      ('adapted_flowse','FlowSE: full adapted architecture','Our machinery adaptation, based on [4]'),
      ('original_pyramidal_flow','PF: published spatial-pyramid structure','Jin et al. [5], Figure 2'),
      ('adapted_pyramidal_flow','PF: full comparison-model adaptation','Our alternative flow comparison, based on [5]'),
      ('original_cnn_tcn','CNN–TCN: published architecture','Liu et al. [1], Figure 4'),
      ('adapted_cnn_tcn','CNN–TCN: full adapted classifier','Our implementation based on [1]')]:
        d.slide(title,section='BACKUP | ARCHITECTURE')
        d.image(name,.65,1.98,12.0,4.50)
        d.note(source+'. Published artwork retains its colors; adapted figures document our local implementations, not an exact author-code reproduction.')
        d.finish(source)

    d.slide('Earlier PF anomaly studies: separate supporting work',section='BACKUP | PF-ONLY EXPERIMENTS')
    d.bullets(['Good and heavy load are normal; broken is anomalous.',
               'ASDKit uses fixed spectrogram features and cosine 1-NN; 453 normal training mixtures.',
               'Cutoffs use the 95th percentile of 101 normal validation scores for each input type.',
               'Other tests use local-density normalization, frozen FISHER + 1-NN, and adapted AEGAN–AD.',
               'These experiments used PF outputs. They are not anomaly-detection results for FlowSE.'],y=2.05,size=22,gap=.86)
    d.note('Supporting experiments from the earlier research. Reference contains161 distinct clean normal sources. AEGAN-AD trained60 epochs on161 clean normal clips. Different scoring/reference/training protocols mean cross-family comparisons are descriptive. ASDKit source-level noisy/PF AUROC both1.000; mixture-level gain is not a source-level ranking gain. Do not reframe these as validation of the FlowSE pipeline.')
    d.finish('ASDKit [8] | Local density [9] | FISHER [10] | AEGAN–AD [11]')

    d.slide('Earlier PF bearing study and IMCRA–ISSA assumptions',section='BACKUP | PF-ONLY EXPERIMENTS')
    d.bullets(['Five 60-second bearing recordings, resampled 51.2 → 44.1 kHz; 3-second clips.',
               '65/15/10 clean train/validation/test clips with guards; 585/135/90 noisy pairs.',
               'Nine white-noise SNRs from −20 to +20 dB; PF fine-tuned separately from pretrained weights.',
               'IMCRA–ISSA variant: STFT 2,048 / hop 512; α₀ = 5, β = 0.0001; assumed slope s = 5.',
               'These local reproductions do not match the paper’s 18.75-second protocol.'],y=2.05,size=21,gap=.86)
    d.note('This is a separate PF experiment, not a second-dataset result for FlowSE. Clips0-12 train,13guard,14-16val,17guard,18-19test within the same recordings. Later sensitivity settings were explored after earlier test results were known. PF inverse-Mel/noisy-phase waveform output beats raw noisy SNR on58/90 and the adaptive reproduction on90/90. No original-author implementation superiority claim.')
    d.finish('Dataset [12] | Liu et al. [1] | Cohen IMCRA [13]')

    refs=[]
    for m in re.finditer(r'\\bibitem\{b(\d+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',base.SOURCE,re.S):
        refs.append((int(m.group(1)),base.clean(m.group(2))))
    for start in range(0,len(refs),5):
        d.slide('References'+(' (continued)' if start else ''),section='BACKUP | REFERENCES')
        for j,(num,text) in enumerate(refs[start:start+5]):d.text(.70,2.00+j*.88,11.95,.79,f'[{num}] {text}',15)
        d.note('Bibliography transferred from the supplied manuscript; numbering matches b1–b19. No independent citation verification was performed for this reframing.')
        d.finish('Source citations follow the manuscript')

    # Complete deck first, with every earlier experiment retained as backup.
    full=ROOT/'flowse_machinery_defense_complete.pptx';d.ppt.save(full)
    main_ppt=Presentation(full)
    for slide_id in list(main_ppt.slides._sldIdLst)[main_count:]:
        main_ppt.part.drop_rel(slide_id.rId);main_ppt.slides._sldIdLst.remove(slide_id)
    short=ROOT/'flowse_machinery_defense_main.pptx';main_ppt.save(short)

    def norm(text):return re.sub(r'\s+',' ',text).strip()
    def canon(rows):return tuple(tuple(norm(c) for c in row) for row in rows)
    ppt=Presentation(full);actual=[]
    for i,slide in enumerate(ppt.slides,1):
        assert slide.notes_slide.notes_text_frame.text.strip()
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0,(i,shape.name)
            assert shape.left+shape.width<=ppt.slide_width+1000,(i,shape.name,'right')
            assert shape.top+shape.height<=ppt.slide_height+1000,(i,shape.name,'bottom')
            if shape.has_table:actual.append(canon([[c.text for c in row.cells] for row in shape.table.rows]))
    assert all(canon(rows) in actual for rows in base.TABLES.values())
    for file in (full,short):
        with zipfile.ZipFile(file) as z:assert z.testzip() is None
    assert len(Presentation(short).slides)==22

    for count,name in [(main_count,'flowse_defense_main_preview.pdf'),(len(d.items),'flowse_defense_complete_preview.pdf')]:
        pdf=fitz.open()
        for item in d.items[:count]:
            page=pdf.new_page(width=960,height=540)
            page.insert_image(page.rect,filename=str(ROOT/item['preview']))
        pdf.save(ROOT/name,deflate=True);pdf.close()
    thumbs=[]
    for item in d.items[:main_count]:
        im=Image.open(ROOT/item['preview']);im.thumbnail((480,270))
        tile=Image.new('RGB',(500,300),'#ededed');tile.paste(im,((500-im.width)//2,5))
        ImageDraw.Draw(tile).text((10,280),f"{item['number']:02}  {item['title'][:60]}",font=ImageFont.truetype(str(base.FONT),12),fill='black')
        thumbs.append(tile)
    sheet=Image.new('RGB',(2000,300*math.ceil(len(thumbs)/4)),'white')
    for i,tile in enumerate(thumbs):sheet.paste(tile,((i%4)*500,(i//4)*300))
    sheet.save(ROOT/'main_slides_overview.png')
    (ROOT/'slide_manifest.json').write_text(json.dumps(d.items,indent=2,ensure_ascii=False))
    (ROOT/'presenter_notes.txt').write_text('\n\n'.join(f"SLIDE {item['number']}: {item['title']}\n\n{item['speaker_notes']}" for item in d.items[:main_count])+'\n')
    shutil.copy2(HERE/'source_manuscript.tex',ROOT/'source_manuscript.tex')
    report={'main_slides':main_count,'backup_slides':len(d.items)-main_count,'total_slides':len(d.items),
            'focus':'Adapted FlowSE for machinery denoising and condition classification',
            'pf_role':'Alternative flow-model comparison; PF-only supporting studies explicitly separate',
            'all_15_manuscript_tables_preserved':True,'notes_present_on_all_slides':True,
            'shape_bounds':'pass','pptx_integrity':'pass','preview':'Companion renderer, not PowerPoint export',
            'older_presentations_preserved':True}
    (ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':build()
