"""
Experiment 5: fault/operating-state preservation.

Train a small classifier on CLEAN training motor signals only, then evaluate
clean, noisy, and denoised test representations. This tests whether denoising
preserves information needed to distinguish good/broken/heavyload.
"""
import json,random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader

from config import OUTPUT_ROOT,SEED
from common import (
    load_pairs,find_col,resolve_path,load_audio,waveform_to_norm_logmel,
    CLEAN_COLS,NOISY_COLS,STATE_COLS
)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
base=OUTPUT_ROOT/'05_fault_preservation'; base.mkdir(parents=True,exist_ok=True)

def canon(x):
    s=str(x).strip().lower().replace('_','').replace('-','').replace(' ','')
    if 'heavy' in s: return 'heavyload'
    if 'broken' in s or 'fault' in s: return 'broken'
    if 'good' in s or 'normal' in s: return 'good'
    return str(x).strip().lower()

def unique_clean(split):
    df=load_pairs(split); cc=find_col(df,CLEAN_COLS); sc=find_col(df,STATE_COLS)
    return pd.DataFrame({
        'clean_path':[str(resolve_path(v)) for v in df[cc]],
        'state':[canon(v) for v in df[sc]],
    }).drop_duplicates('clean_path').reset_index(drop=True)

train_df=unique_clean('train'); val_df=unique_clean('validation')
classes=sorted(train_df.state.unique()); c2i={c:i for i,c in enumerate(classes)}
(base/'classes.json').write_text(json.dumps(c2i,indent=2))

class CleanDS(Dataset):
    def __init__(self,df): self.df=df
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        x=waveform_to_norm_logmel(load_audio(r.clean_path))
        return torch.from_numpy(x).unsqueeze(0),c2i[r.state]

class StateCNN(nn.Module):
    def __init__(self,nc):
        super().__init__()
        self.f=nn.Sequential(
            nn.Conv2d(1,16,5,padding=2),nn.GELU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d((1,1))
        )
        self.h=nn.Linear(64,nc)
    def forward(self,x): return self.h(self.f(x).flatten(1))

tr=DataLoader(CleanDS(train_df),batch_size=16,shuffle=True)
va=DataLoader(CleanDS(val_df),batch_size=16,shuffle=False)
model=StateCNN(len(classes)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
crit=nn.CrossEntropyLoss(); best=-1; bad=0
for ep in range(1,51):
    model.train()
    for x,y in tr:
        x,y=x.to(device),torch.as_tensor(y,device=device)
        opt.zero_grad(set_to_none=True); loss=crit(model(x),y); loss.backward(); opt.step()
    model.eval(); correct=total=0
    with torch.no_grad():
        for x,y in va:
            x,y=x.to(device),torch.as_tensor(y,device=device); p=model(x).argmax(1)
            correct += int((p==y).sum()); total += len(y)
    acc=correct/max(total,1); print(f'epoch {ep:03d} val_acc={acc:.4f}')
    if acc>best:
        best=acc; bad=0; torch.save(model.state_dict(),base/'best_classifier.pt')
    else:
        bad += 1
        if bad>=8: break

model.load_state_dict(torch.load(base/'best_classifier.pt',map_location=device)); model.eval()
test=load_pairs('test'); cc=find_col(test,CLEAN_COLS); nc=find_col(test,NOISY_COLS); sc=find_col(test,STATE_COLS)
method_dirs={
    'clean':None,
    'noisy':None,
    'spectral_subtraction':OUTPUT_ROOT/'01_spectral_subtraction/norm_mel',
    'iterative_wiener':OUTPUT_ROOT/'02_iterative_wiener/norm_mel',
    'autoencoder':OUTPUT_ROOT/'04_denoising_autoencoder/norm_mel',
    'pf':OUTPUT_ROOT/'pf_export/norm_mel',
}

def predict(mel):
    x=torch.from_numpy(mel.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad(): return int(model(x).argmax(1).item())

rows=[]
for method,folder in method_dirs.items():
    if folder is not None and not folder.exists():
        print('Skipping',method,'because',folder,'does not exist'); continue
    correct=total=0
    for i,r in test.iterrows():
        truth=canon(r[sc])
        if truth not in c2i: continue
        if method=='clean': mel=waveform_to_norm_logmel(load_audio(resolve_path(r[cc])))
        elif method=='noisy': mel=waveform_to_norm_logmel(load_audio(resolve_path(r[nc])))
        else:
            p=folder/f'{i:04d}.npy'
            if not p.exists(): continue
            mel=np.load(p)
        pred=classes[predict(mel)]; correct += int(pred==truth); total += 1
    acc=correct/max(total,1); rows.append({'method':method,'n':total,'accuracy':acc})
    print(f'{method:24s} n={total:3d} accuracy={acc:.4f}')

pd.DataFrame(rows).to_csv(base/'fault_preservation_results.csv',index=False)
