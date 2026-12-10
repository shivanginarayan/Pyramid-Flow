# Data and model provenance

DAVIS 2017 semi-supervised train/validation archive:
- Dataset homepage: https://davischallenge.org/
- Paper: https://arxiv.org/abs/1704.00675
- Downloaded mirror pinned at revision `f9b404d`: https://huggingface.co/datasets/xing0047/davis/resolve/f9b404d/DAVIS-2017-trainval-480p.zip
- Local archive SHA-256: `e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492`.
- Archive integrity verified through ZIP extraction CRC; this hash identifies the mirrored download and is not an official author-provided checksum.
- Official train and validation sequence lists are retained under `DAVIS/ImageSets/2017/`. This pilot uses eight deterministic sources from each, not the entire benchmark. Masks provide real-sequence evaluation boxes; generated clips have only pseudo-labels.

The dataset authors' homepage metadata identifies CC BY-NC 4.0, while later challenge pages separately discuss annotation licensing. Use original source terms, cite the dataset, and do not infer a right to redistribute videos or derivatives from the mirror's availability. This pilot is local noncommercial research; it does not publish source media.

PF checkpoints are the pre-existing miniFLUX 384p video DiT and causal VAE under `pyramid_flow_model/`, loaded strictly through the original video pipeline. The audio-fine-tuned machinery checkpoints are not used. Original project: https://github.com/jy0205/Pyramid-Flow and paper https://arxiv.org/abs/2410.05954. No PF fine-tuning is performed in this pilot. Checkpoint weights, source-code modifications and general video pretraining are shared across both generation budgets.
