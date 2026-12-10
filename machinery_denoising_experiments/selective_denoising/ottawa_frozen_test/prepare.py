"""Build preregistered 64-source/192-mixture frozen Ottawa test set."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchaudio
from scipy.io import loadmat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CONDS=('H_H','R_U','R_M','S_W','V_U','B_R','K_A','F_B')

def main():
    torch.set_num_threads(4)
    stats=json.loads((ROOT/'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json').read_text())
    mf=pd.read_csv(ROOT/'finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv')
    noises=sorted(set(mf[mf['split']=='test'].noise_source_path))
    if len(noises)<8: raise ValueError('Expected at least eight test noise files')
    rng=np.random.RandomState(7742)
    choices=rng.choice(len(noises),8,replace=False)
    crops={}
    for j in range(8):
        path=noises[int(choices[j])]
        wav,sr=torchaudio.load(path); wav=wav.mean(0)
        if sr!=44100: wav=torchaudio.functional.resample(wav,sr,44100)
        if wav.numel()<132300: raise ValueError('Noise file shorter than clip')
        start=int(rng.randint(0,wav.numel()-132300+1))
        crops[j]=(path,start,wav[start:start+132300])
    mel=torchaudio.transforms.MelSpectrogram(sample_rate=44100,n_fft=2048,hop_length=512,n_mels=128,power=2)
    def transform(x): return ((torch.log(mel(x)+1e-6)-stats['global_mean'])/stats['global_std']).float()
    out=HERE/'pairs';out.mkdir(exist_ok=True)
    rows=[]; pair_id=0
    for ci, condition in enumerate(CONDS):
        for load in (0,1):
            for speed in range(1,5):
                path=HERE/'recordings'/f'{condition}_{speed}_{load}.mat'
                matrix=loadmat(path)['data']
                if matrix.shape!=(420000,5): raise ValueError(f'Unexpected matrix {path} {matrix.shape}')
                ref=torch.from_numpy(matrix[:126000,1].astype(np.float32))
                ref=torchaudio.functional.resample(ref,42000,44100)
                if ref.numel()!=132300 or not torch.isfinite(ref).all(): raise ValueError('Invalid microphone signal')
                peak=float(ref.abs().max());
                if peak<=1e-12: raise ValueError('Silent reference')
                input_gain=.5/peak; ref=ref*input_gain
                npath,nstart,noise=crops[load*4+speed-1]
                ref_rms=ref.square().mean().sqrt(); nrms=noise.square().mean().sqrt()
                if nrms<=1e-12: raise ValueError('Silent noise')
                for snr in (-6,0,6):
                    noise_scale=ref_rms/(nrms*10**(snr/20)); mixed=ref+noise_scale*noise
                    common=min(1.0,.99/float(mixed.abs().max()))
                    mixed=mixed*common; target=ref*common
                    item={'noisy':transform(mixed),'clean':transform(target)}
                    if item['noisy'].shape!=(128,259): raise ValueError('Unexpected mel shape')
                    target_path=out/f'{pair_id:04d}.pt'; torch.save(item,target_path)
                    rows.append(dict(pair_id=pair_id,source_id=ci*8+load*4+speed-1,source_path=str(path),
                       condition=condition,fault=int(condition!='H_H'),load=load,speed_code=speed,snr_db=snr,
                       noise_source_path=npath,noise_crop_start=nstart,source_gain=input_gain,
                       noise_scale=float(noise_scale),common_gain=common,tensor_path=str(target_path)))
                    pair_id+=1
    frame=pd.DataFrame(rows)
    if len(frame)!=192 or frame.source_id.nunique()!=64: raise ValueError('Protocol sample counts differ')
    frame.to_csv(HERE/'manifest.csv',index=False)
    print('Prepared 192 mixtures from 64 source recordings',flush=True)

if __name__=='__main__': main()
