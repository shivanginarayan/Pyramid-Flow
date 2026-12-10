"""
Experiment 4: simple denoising-autoencoder neural baseline.

Input  : normalized noisy log-mel [1,128,259]
Target : normalized clean log-mel [1,128,259]
Uses exactly the same pair splits and global normalization as PF.
"""
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader

from config import OUTPUT_ROOT,AE_BATCH_SIZE,AE_EPOCHS,AE_LR,AE_PATIENCE,SEED
from common import (
    load_pairs,find_col,resolve_path,load_audio,waveform_to_norm_logmel,
    CLEAN_COLS,NOISY_COLS,metadata_from_row,mse
)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
base=OUTPUT_ROOT/'04_denoising_autoencoder'
mel_dir=base/'norm_mel'
mel_dir.mkdir(parents=True,exist_ok=True)

class PairDataset(Dataset):
    def __init__(self,split):
        self.df=load_pairs(split)
        self.clean_col=find_col(self.df,CLEAN_COLS)
        self.noisy_col=find_col(self.df,NOISY_COLS)
    def __len__(self): return len(self.df)
    def __getitem__(self,idx):
        r=self.df.iloc[idx]
        clean=waveform_to_norm_logmel(load_audio(resolve_path(r[self.clean_col])))
        noisy=waveform_to_norm_logmel(load_audio(resolve_path(r[self.noisy_col])))
        return torch.from_numpy(noisy).unsqueeze(0),torch.from_numpy(clean).unsqueeze(0),idx

class DenoisingAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),nn.GELU(),
            nn.Conv2d(32,64,3,padding=1),nn.GELU(),
            nn.Conv2d(64,64,3,padding=1),nn.GELU(),
            nn.Conv2d(64,32,3,padding=1),nn.GELU(),
            nn.Conv2d(32,1,3,padding=1),
        )
    def forward(self,x): return x+self.net(x)

def epoch_loss(model,loader,opt=None):
    train=opt is not None
    model.train(train)
    total=count=0
    for noisy,clean,_ in loader:
        noisy,clean=noisy.to(device),clean.to(device)
        if train: opt.zero_grad(set_to_none=True)
        pred=model(noisy)
        loss=((pred-clean)**2).mean()
        if train:
            loss.backward(); opt.step()
        total += float(loss.item())*noisy.size(0); count += noisy.size(0)
    return total/max(count,1)

train_ds=PairDataset('train')
val_ds=PairDataset('validation')
test_ds=PairDataset('test')
train_loader=DataLoader(train_ds,batch_size=AE_BATCH_SIZE,shuffle=True,num_workers=0)
val_loader=DataLoader(val_ds,batch_size=AE_BATCH_SIZE,shuffle=False,num_workers=0)
test_loader=DataLoader(test_ds,batch_size=1,shuffle=False,num_workers=0)

model=DenoisingAE().to(device)
opt=torch.optim.Adam(model.parameters(),lr=AE_LR)
best=float('inf'); bad=0; history=[]

for ep in range(1,AE_EPOCHS+1):
    tr=epoch_loss(model,train_loader,opt)
    with torch.no_grad(): va=epoch_loss(model,val_loader)
    history.append({'epoch':ep,'train_loss':tr,'val_loss':va})
    print(f'epoch {ep:03d} train={tr:.6f} val={va:.6f}')
    if va<best:
        best=va; bad=0; torch.save(model.state_dict(),base/'best.pt')
    else:
        bad += 1
        if bad>=AE_PATIENCE:
            print('early stopping'); break

pd.DataFrame(history).to_csv(base/'training_history.csv',index=False)
model.load_state_dict(torch.load(base/'best.pt',map_location=device))
model.eval()

rows=[]; df=test_ds.df
with torch.no_grad():
    for noisy_t,clean_t,idx_t in test_loader:
        idx=int(idx_t.item()); r=df.iloc[idx]
        noisy_t,clean_t=noisy_t.to(device),clean_t.to(device)
        if device.type=='cuda': torch.cuda.synchronize()
        t0=time.perf_counter(); pred_t=model(noisy_t)
        if device.type=='cuda': torch.cuda.synchronize()
        dt=time.perf_counter()-t0
        noisy=noisy_t.squeeze().cpu().numpy(); clean=clean_t.squeeze().cpu().numpy()
        pred=pred_t.squeeze().cpu().numpy().astype(np.float32)
        outmel=mel_dir/f'{idx:04d}.npy'; np.save(outmel,pred)
        nm=mse(noisy,clean); dm=mse(pred,clean)
        rows.append({
            'sample_id':idx,**metadata_from_row(df,r),
            'noisy_mel_mse':nm,'denoised_mel_mse':dm,'mse_improvement':nm-dm,
            'runtime_sec':dt,'output_norm_mel':str(outmel)
        })

res=pd.DataFrame(rows); res.to_csv(base/'results.csv',index=False)
mn=res.noisy_mel_mse.mean(); md=res.denoised_mel_mse.mean()
print('\nTEST')
print('N:',len(res)); print(f'Noisy MSE: {mn:.6f}'); print(f'AE MSE: {md:.6f}')
print(f'Relative reduction: {(1-md/mn)*100:.2f}%')
print(f'Improved: {(res.denoised_mel_mse<res.noisy_mel_mse).sum()}/{len(res)}')
