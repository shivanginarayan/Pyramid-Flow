"""Train CNN–TCN on denoised training/validation pairs, not clean references."""
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from shared import HERE, EXP, classifier_model

sys.path.insert(0,str(EXP/'2d_cnn_classifier'))
from data import CLASSES, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['pf','flowse','cnn'], required=True)
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    out=HERE/'classifiers'/f'{args.kind}_seed{args.seed}'
    if (out/'best.pt').exists(): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(HERE/'existing_manifest.csv')
    def dataset(split):
        rows=manifest.loc[manifest.split==split]
        x=torch.stack([torch.from_numpy(np.load(HERE/'outputs/existing'/args.kind/f'{i:05d}.npy')).float() for i in rows.sample_id])[:,None]
        y=torch.tensor([CLASSES.index(s) for s in rows.state])
        return TensorDataset(x,y)
    tr,va=dataset('train'),dataset('validation')
    if (len(tr),len(va))!=(711,158): raise ValueError('Wrong training split')
    train=DataLoader(tr,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
    val=DataLoader(va,batch_size=32)
    model=classifier_model().cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=0.0003)
    criterion=torch.nn.CrossEntropyLoss()
    history=[]; best=(-1.,float('-inf')); stale=0
    config=dict(kind=args.kind,seed=args.seed,classes=list(CLASSES),train_count=len(tr),validation_count=len(va),
                lr=0.0003,batch_size=32,epochs=500,patience=10,selection='validation macro-F1 then lower cross-entropy')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    for epoch in range(1,501):
        model.train(); total=0.
        for x,y in train:
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x.cuda()),y.cuda())
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); optimizer.step(); total+=loss.item()*len(y)
        model.eval(); truth=[]; predictions=[]; val_loss=0.
        with torch.inference_mode():
            for x,y in val:
                logits=model(x.cuda()); loss=criterion(logits,y.cuda())
                if not torch.isfinite(loss): raise ValueError('Nonfinite validation loss')
                val_loss+=loss.item()*len(y)
                truth.extend(CLASSES[i] for i in y.tolist())
                predictions.extend(CLASSES[i] for i in logits.argmax(1).cpu().tolist())
        val_loss/=len(va)
        score,_=metrics(truth,predictions)
        history.append(dict(epoch=epoch,train_loss=total/len(tr),val_loss=val_loss,val_macro_f1=score['macro_f1']))
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        candidate=(score['macro_f1'],-val_loss)
        if candidate>best:
            best=candidate; stale=0
            torch.save(dict(model=model.state_dict(),config=config,epoch=epoch),out/'best.pt')
        else: stale+=1
        print(f'{args.kind} seed {args.seed}, epoch {epoch}: val F1={score["macro_f1"]:.4f}, loss={val_loss:.8f}',flush=True)
        if stale>=10: break


if __name__=='__main__': main()
