"""Verify and safely extract benchmark archives, then prepare fixed audio inputs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile
import pandas as pd
import torch
import torchaudio

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXPECTED = {'bearing':'b3a13693b69b477ce814db8b40783955', 'gearbox':'9542948d980fd575426f60f2a41060b8',
            'slider':'6c1f2d2ef0bc1a960db5938adb8425d1', 'ToyCar':'16bd2069065281ea7ac0e96894f8592c'}

def digest(path, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def main():
    torch.set_num_threads(4)
    archive_dir=HERE/'data/archives'; raw=HERE/'data/raw'; raw.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for machine, md5 in EXPECTED.items():
        archive=archive_dir/f'dev_{machine}.zip'
        if digest(archive,'md5') != md5: raise ValueError(f'Checksum mismatch: {archive}')
        output=raw/machine; output.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                path=(output/name).resolve()
                if path != output.resolve() and output.resolve() not in path.parents:
                    raise ValueError(f'Unsafe archive path: {name}')
            z.extractall(output)
        train=sorted(output.rglob('*_train_normal_*.wav'))
        test=sorted(output.rglob('*_test_*.wav'))
        source=[p for p in train if '_source_train_normal_' in p.name]
        target=[p for p in train if '_target_train_normal_' in p.name]
        source=sorted(source,key=lambda p:hashlib.sha256(p.name.encode()).hexdigest())[:90]
        if len(source)!=90 or len(target)!=10 or len(test)!=200: raise ValueError(f'Unexpected data counts {machine} source={len(source)} target={len(target)} test={len(test)}')
        for role,paths in [('reference',source+target),('test',test)]:
            for p in paths:
                parts=p.name.split('_')
                if parts[2] not in ('source','target') or (role=='test' and parts[4] not in ('normal','anomaly')):
                    raise ValueError(f'Unexpected filename {p.name}')
                manifest.append(dict(pair_id=len(manifest),machine=machine,role=role,domain=parts[2],
                                     condition=parts[4],wav_path=str(p),sha256=digest(p)))
    df=pd.DataFrame(manifest)
    if len(df)!=1200 or df.sha256.duplicated().any():
        raise ValueError('Unexpected count or duplicated audio content')
    stats_path=ROOT/'finetune_data/idmt_datasec_pairs/mel_normalization_stats.json'
    stats=json.loads(stats_path.read_text())
    mel=torchaudio.transforms.MelSpectrogram(sample_rate=44100,n_fft=2048,hop_length=512,n_mels=128,power=2.0)
    tensors=HERE/'data/mels'; tensors.mkdir(parents=True,exist_ok=True)
    for i,row in enumerate(manifest):
        x,sr=torchaudio.load(row['wav_path'])
        if x.shape[0]!=1 or sr!=16000 or x.shape[1]<3*sr: raise ValueError(f'Unexpected WAV format {row["wav_path"]}')
        x=torchaudio.functional.resample(x[0,:3*sr],sr,44100)
        z=(torch.log(mel(x)+1e-6)-stats['global_mean'])/stats['global_std']
        if tuple(z.shape)!=(128,259) or not torch.isfinite(z).all(): raise ValueError('Invalid Mel')
        dest=tensors/f'{row["pair_id"]:04d}.pt'
        torch.save({'noisy':z},dest); row['tensor_path']=str(dest)
        if (i+1)%100==0: print(f'Prepared {i+1}/{len(manifest)}',flush=True)
    path=HERE/'data/manifest.csv'; pd.DataFrame(manifest).to_csv(path,index=False)
    checks={'manifest_sha256':digest(path),'normalization_sha256':digest(stats_path),
       'archives':{m:{'md5':h,'sha256':digest(archive_dir/f'dev_{m}.zip')} for m,h in EXPECTED.items()}}
    (HERE/'data/integrity.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Prepared full manifest',flush=True)

if __name__=='__main__': main()
