"""Sanity-check the exact manifests before running baselines."""
from common import (
    load_pairs, find_col, resolve_path,
    CLEAN_COLS, NOISY_COLS, SNR_COLS, STATE_COLS, NOISE_CLASS_COLS
)

for split in ['train','validation','test']:
    df = load_pairs(split)
    print(f'\n=== {split.upper()} ===')
    print('pairs:', len(df))
    for label,cands in [('SNR',SNR_COLS),('motor state',STATE_COLS),('noise class',NOISE_CLASS_COLS)]:
        col = find_col(df,cands,required=False)
        if col is not None:
            print(f'{label}:')
            print(df[col].value_counts(dropna=False).sort_index())
    clean_col = find_col(df,CLEAN_COLS)
    noisy_col = find_col(df,NOISY_COLS)
    print('missing clean files:', sum(not resolve_path(x).exists() for x in df[clean_col]))
    print('missing noisy files:', sum(not resolve_path(x).exists() for x in df[noisy_col]))

print('\nExpected current split: train=711, validation=158, test=159')
