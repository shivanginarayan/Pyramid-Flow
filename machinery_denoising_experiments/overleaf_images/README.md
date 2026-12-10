# Overleaf figures

## Original and adapted pictures together

The `all_figures` folder now contains the three original paper figures and our
four adapted diagrams together, with `original_` / `adapted_` filename prefixes.
Use `all_figures.zip` to download that set. The original figures are cropped from
the source PDFs without redrawing or recoloring. See `all_figures/README.md`,
`original_sources.json`, and `figure_includes.tex` for attribution and LaTeX.
The earlier subfolders below are retained for compatibility with existing links.

All diagrams are generated in code, in black and white. PDF and SVG files are
vector graphics; PNG files are 400-dpi previews. Architecture figures are designed
for two-column width (`figure*`); the compact pipeline fits one column (`figure`).

These are newly drawn schematics of the **implemented adaptations**, not copies
of the authors' published artwork or exact reproductions of their experiments.
Solid boxes indicate retained structures; dashed boxes mark adapted inputs,
outputs, or interfaces. A dashed outline does not mean a module is frozen.
Unused modules are described in the notes, rather than connected to active paths.

## Files

| Subfolder | Figure | Purpose |
| --- | --- | --- |
| `01_end_to_end` | `denoising_classification_pipeline` | Shared frontend, alternative denoisers, classifier, and direct noisy-input comparison |
| `02_pyramidal_flow` | `adapted_pyramidal_flow` | Retained connected spatial pyramid and shared transformer; direct-Mel/noisy-start adaptation |
| `03_flowse` | `adapted_flowse` | Conditional DiT, null text branch, Gaussian start, and Mel output without a vocoder |
| `04_cnn_tcn` | `adapted_cnn_tcn` | Conv1d frontend, residual temporal blocks, and three-class head |

Each figure has `.pdf`, `.svg`, and `.png` exports. `overleaf_figures.tex` contains
ready-to-paste LaTeX blocks and recommended locations. Upload this entire folder
to the root of the Overleaf project, keeping its subfolder structure.

## Reference structure and our changes

### Pyramidal Flow

Reference: Jin et al., *Pyramidal Flow Matching for Efficient Video Generative
Modeling*, ICLR 2025. Spatial pyramid and connected stage trajectories are
illustrated in their Figure 2; temporal history is a separate video component.

- Paper: https://arxiv.org/abs/2410.05954
- Official code: https://github.com/jy0205/Pyramid-Flow
- Local source: `pyramid_dit/pyramid_dit_for_audio_gen_pipeline.py`
  (paths here are relative to the repository root).
- Local inference: `machinery_denoising_experiments/2d_cnn_classifier/export_pf.py`.
- Config: `pyramid_flow_model/diffusion_transformer_768p/config.json`.

Retained: one shared pretrained transformer; 8 joint-attention and 16 single-stream
blocks; three spatial resolutions; stage scheduler and Euler integration structure.
The 8/16 block counts describe our loaded checkpoint configuration, not every PF
variant. The stage sizes shown are **packed tensor spatial dimensions**, not Mel
frequency/time dimensions. Each tensor has 16 channels and one temporal slice.
The backbone additionally packs 2-by-2 spatial patches into tokens internally.

Changed: normalized machinery log-Mel input, factor-four pixel unshuffle, paired
noisy-to-clean stage endpoints, and observed-noisy mixing at stage transitions.
Video VAE encoding/decoding and multi-frame autoregressive history are not used.
The temporal-causal attention option remains enabled, but the temporal length is
one; the figure must not imply that this option was removed from the code.
Original stochastic jump-point renoising is replaced in this evaluator by
upsampling the estimated clean component and mixing it with the observed noisy
pyramid. Clean previous-scale targets are used to construct training paths;
inference uses predictions, not ground truth. Padding masks affect training loss.

### FlowSE

Reference: Wang et al., *FlowSE: Efficient and High-Quality Speech Enhancement via
Flow Matching*, Interspeech 2025. Their Figure 1 shows noisy Mel conditioning,
flow state, optional text, DiT, ODE integration, and vocoder output.

- Paper: https://www.isca-archive.org/interspeech_2025/wang25s_interspeech.pdf
- Official code: https://github.com/Honee-W/FlowSE
- Adapter: `machinery_denoising_experiments/single_scale_flow_comparison/flowse/flowse_idmt.py`.
- Vendored implementation: the adjacent `official/model/backbones/dit.py` and
  `official/model/cfm.py`.

Retained: input concatenation/projection, convolutional position embedding,
22 DiT blocks (width 1024; 16 heads), timestep conditioning, adaptive output
normalization, and conditional Gaussian-to-clean flow. Rotary positional encoding
is also retained within attention. Timestep conditioning reaches both DiT blocks
and final adaptive normalization; arrows are simplified to show the shared source.
The text-embedding and four ConvNeXt V2 blocks still exist and are trainable;
their input is a null token, not a transcript.

Changed: official 24-kHz/100-band frontend becomes the shared stored
44.1-kHz/128-band normalized machinery frontend. Input is time-major (259 by 128).
Speech checkpoint weights are not loaded; this model is trained from scratch.
Inference starts from Gaussian noise and conditions on the noisy Mel throughout.
The vocoder is not used in the main classification pipeline; no waveform or phase
prediction is implied. Classifier-free guidance is disabled. Our implementation
uses 24 Euler steps; this is not a single network evaluation.

### CNN–TCN

Reference: Liu et al., *Acoustic fault diagnosis method for rotating machinery
based on improved spectral subtraction and CNN-TCN model*, Measurement 256,
118482 (2025), Figure 4 and Table 1.

- Paper DOI: https://doi.org/10.1016/j.measurement.2025.118482
- Local PDF: `Research papers/Acoustic fault diagnosis method.pdf`.
- Implemented model: `machinery_denoising_experiments/cnn_tcn_classifier/model.py`.

Retained design: serial CNN and TCN; three CNN channel sizes 32/64/128;
temporal blocks with 128/64 outputs and dilations 1/2.
Changes: 128 Mel input channels instead of CEEMDAN-derived input and a three-class
head. This is a paper-inspired implementation, not verified author code. Causal
left padding, weight normalization, residual projections, dropout placement,
and final pooling are documented local implementation details.
The figure shows tensor sizes without a batch dimension. All CNN pooling uses
kernel and stride 2. TCN convolutions use kernel 3 and preserve 32 time positions.
The figure shows one classifier architecture; clean/noisy/denoised training
protocols produce separate classifiers, not a single jointly trained network.

## Regenerate

From the repository root:

```bash
MPLCONFIGDIR=/tmp/machinery-paper-matplotlib \
/Users/920002990/miniconda3/envs/pyramid/bin/python \
machinery_denoising_experiments/overleaf_images/generate_architectures.py
```

The original small pipeline generator and its outputs were moved from
`paper_draft/figures` into `01_end_to_end`. No experiment, model, or training file
was changed.
