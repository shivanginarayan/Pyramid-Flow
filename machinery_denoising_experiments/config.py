from pathlib import Path

PROJECT_ROOT = Path('~/Pyramid-Flow').expanduser()
PAIR_MANIFEST = PROJECT_ROOT / 'finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv'
MEL_MANIFEST = PROJECT_ROOT / 'finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv'
NORM_STATS = PROJECT_ROOT / 'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json'
PF_CHECKPOINT = PROJECT_ROOT / 'audio_checkpoints_idmt_directmel_full/best.pt'
PF_TEST_RESULTS = PROJECT_ROOT / 'eval_idmt_directmel/test_results.csv'
PF_PREDICTION_DIR = PROJECT_ROOT / 'eval_idmt_directmel'

OUTPUT_ROOT = PROJECT_ROOT / 'machinery_denoising_experiments'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 44100
CLIP_SECONDS = 3.0
NUM_SAMPLES = 132300
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
LOG_EPS = 1e-6
GLOBAL_LOGMEL_MEAN = 0.894142
GLOBAL_LOGMEL_STD = 2.091026

# Standard spectral-subtraction baseline.
SPECTRAL_SUB_NFFT = 2048
SPECTRAL_SUB_DB_REDUC = 25
SPECTRAL_SUB_LOOKBACK = 12
SPECTRAL_SUB_BETA = 30
SPECTRAL_SUB_ALPHA = 1

# Published iterative-Wiener library baseline.
# Note: pyroomacoustics' implementation uses LPC/speech assumptions.
WIENER_FRAME_LEN = 2048
WIENER_LPC_ORDER = 20
WIENER_ITERATIONS = 2
WIENER_ALPHA = 0.8
WIENER_THRESH = 0.01

AE_BATCH_SIZE = 16
AE_EPOCHS = 50
AE_LR = 1e-3
AE_PATIENCE = 8
SEED = 42
