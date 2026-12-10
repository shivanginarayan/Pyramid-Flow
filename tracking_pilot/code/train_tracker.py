"""Small translation-only Siamese tracker, fixed-budget synthetic augmentation pilot.

A feasibility control trained from scratch, not a state-of-the-art tracker.
"""
import argparse
import copy
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from evaluate_real import box_iou

HERE=Path(__file__).resolve().parents[1];DATA=HERE/'data/DAVIS'

class Siamese(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.ReLU(),
            nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.Conv2d(64,64,3,2,1))
    def forward(self,z,x):
        z=F.normalize(self.encoder(z),dim=1);x=F.normalize(self.encoder(x),dim=1)
        b,c,h,w=x.shape
        return F.conv2d(x.reshape(1,b*c,h,w),z,groups=b).reshape(b,9,9)*.5


def read(path):
    x=cv2.imread(str(path))
    if x is None:raise ValueError(f'Missing image {path}')
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)

def crop(image,cx,cy,side,size):
    # Output pixel centers map to image pixel centers; reflect padding is fixed.
    scale=side/size
    mat=np.array([[scale,0,cx-side/2+scale/2],[0,scale,cy-side/2+scale/2]],dtype='float32')
    return cv2.warpAffine(image,mat,(size,size),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)

def tensor(images):
    return torch.from_numpy(np.stack(images).transpose(0,3,1,2).copy()).float().cuda()/255.

def make_real(manifest):
    bank=[];evaluation=[]
    for r in manifest.itertuples(index=False):
        paths=sorted((DATA/'JPEGImages/480p'/r.sequence).glob('*.jpg'))[:25]
        frames=[]
        for p in paths:
            mask=np.asarray(Image.open(DATA/'Annotations/480p'/r.sequence/(p.stem+'.png')))
            y,x=np.where(mask==r.object_id)
            if not len(x):continue
            box=np.array([x.min(),y.min(),x.max()-x.min()+1,y.max()-y.min()+1],dtype='float32')
            frames.append((read(p),box,p.stem))
        if not frames:raise ValueError(f'No usable frames {r.sequence}')
        entry={'name':r.sequence,'template':frames[0][0],'box':frames[0][1],'frames':frames}
        (bank if r.role=='train' else evaluation).append(entry)
    return bank,evaluation

def make_generated(root,accepted=None):
    bank=[]
    manifest=pd.read_csv(root/'candidates_manifest.csv')
    track=pd.read_csv(root/'candidate_verification/trajectories.csv')
    for r in manifest.itertuples(index=False):
        if accepted is not None and r.name not in accepted:continue
        folder=HERE/'outputs/standard/candidates'/r.name
        frames=[]
        for t in track[track.name==r.name].itertuples(index=False):
            if not t.tracker_success:continue
            box=np.array([t.tracker_x,t.tracker_y,t.tracker_w,t.tracker_h],dtype='float32')
            frames.append((read(folder/f'{t.frame:04d}.png'),box,str(t.frame)))
        if len(frames)<2:continue
        initial=np.array([r.x,r.y,r.w,r.h],dtype='float32')
        bank.append({'name':r.name,'template':read(folder/'input.png'),'box':initial,'frames':frames})
    return bank

def examples(real,generated,rng,batch,augment):
    templates=[];searches=[];labels=[]
    for _ in range(batch):
        bank=generated if generated and rng.rand()<.5 else real
        sequence=bank[rng.randint(len(bank))]
        frame,box,_=sequence['frames'][rng.randint(len(sequence['frames']))]
        tb=sequence['box'];side=max(tb[2:])*1.5
        # Fixed scale matches the translation-only evaluation assumption.
        z=crop(sequence['template'],tb[0]+tb[2]/2,tb[1]+tb[3]/2,side,64)
        center=np.array([box[0]+box[2]/2,box[1]+box[3]/2]);jitter=rng.uniform(-.18,.18,size=2)*(side*2)
        x=crop(frame,*(center+jitter),side*2,128)
        offset=-jitter/(side*2/16)
        target=np.clip(np.round(offset+4),0,8).astype(int)
        if augment:
            gain=rng.uniform(.75,1.25);shift=rng.uniform(-15,15)
            z=np.clip(z.astype(float)*gain+shift,0,255).astype('uint8')
            x=np.clip(x.astype(float)*gain+shift,0,255).astype('uint8')
            if rng.rand()<.5:z=z[:,::-1].copy();x=x[:,::-1].copy();target[0]=8-target[0]
        templates.append(z);searches.append(x);labels.append(target[1]*9+target[0])
    return tensor(templates),tensor(searches),torch.tensor(labels,dtype=torch.long,device='cuda')

@torch.inference_mode()
def evaluate(net,bank,seed,arm):
    metrics=[];decisions=[]
    for seq in bank:
        initial=seq['box'];side=float(max(initial[2:])*1.5);box=initial.copy()
        z=tensor([crop(seq['template'],box[0]+box[2]/2,box[1]+box[3]/2,side,64)])
        values=[]
        for index,(frame,gt,name) in enumerate(seq['frames']):
            if index:
                cx=float(box[0]+box[2]/2);cy=float(box[1]+box[3]/2)
                x=tensor([crop(frame,cx,cy,side*2,128)])
                scores=net(z,x)[0].cpu().numpy()
                # Fixed mild center preference. No evaluation-label fitting.
                window=np.outer(np.hanning(9),np.hanning(9));scores=scores-scores.min()
                scores=scores/max(float(scores.max()),1e-8)+.1*window
                y,k=np.unravel_index(np.argmax(scores),scores.shape)
                cx+=float(k-4)*(side*2/16);cy+=float(y-4)*(side*2/16)
                box[0]=np.clip(cx-box[2]/2,0,max(0,frame.shape[1]-box[2]))
                box[1]=np.clip(cy-box[3]/2,0,max(0,frame.shape[0]-box[3]))
                iou=box_iou(box,gt);values.append(iou)
                decisions.append(dict(arm=arm,seed=seed,sequence=seq['name'],frame=name,iou=iou,
                    predicted_x=float(box[0]),predicted_y=float(box[1]),predicted_w=float(box[2]),predicted_h=float(box[3]),
                    target_x=float(gt[0]),target_y=float(gt[1]),target_w=float(gt[2]),target_h=float(gt[3])))
        metrics.append(dict(arm=arm,seed=seed,sequence=seq['name'],frames=len(values),mean_iou=float(np.mean(values)),recall_50=float(np.mean(np.array(values)>=.5))))
    return metrics,decisions

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=600);p.add_argument('--seeds',type=int,nargs='+',default=[7,42,123]);p.add_argument('--batch',type=int,default=16);a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    root=HERE/'results/standard';out=root/'tracker_training';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.csv').exists():raise FileExistsError('Do not overwrite previous training results')
    manifest=pd.read_csv(HERE/'results/sequence_manifest.csv')
    if set(manifest.query("role=='train'").sequence)&set(manifest.query("role=='val'").sequence):raise ValueError('Split overlap')
    real,evaluation=make_real(manifest)
    if len(real)!=8 or len(evaluation)!=8:raise ValueError('Expected eight train/val sequences')
    motion=pd.read_csv(root/'motion_audit/summary.csv').set_index('name')
    agreement=pd.read_csv(root/'candidate_verification/summary.csv').set_index('name')
    accepted=set(motion.index[(motion.relative_displacement_diagonals>=.1)&(motion.target_retention>=.2)&(agreement.mean_tracker_flow_iou>=.6)])
    all_generated=make_generated(root);filtered=[g for g in all_generated if g['name'] in accepted]
    random_subset=[]
    if filtered:
        chosen=np.random.RandomState(2026).choice(len(all_generated),len(filtered),replace=False)
        random_subset=[all_generated[int(i)] for i in chosen]
    (out/'protocol.json').write_text(json.dumps(dict(steps=a.steps,batch=a.batch,seeds=a.seeds,real_sources=[r['name'] for r in real],evaluation_sources=[r['name'] for r in evaluation],generated=[r['name'] for r in all_generated],accepted=sorted(accepted),random_subset=[r['name'] for r in random_subset],synthetic_probability=.5,checkpoint_rule='last fixed step, no validation selection',architecture='3-convolution Siamese cross-correlation, translation only'),indent=2)+'\n')
    all_metrics=[];all_decisions=[];losses=[]
    arms=[('real_only',[],False),('real_augmented',[],True),('pf_all',all_generated,True)]
    if filtered:
        arms.append(('pf_random_subset',random_subset,True))
        arms.append(('pf_filtered',filtered,True))
    else:print('No motion-and-agreement-qualified clips; pf_filtered skipped',flush=True)
    for seed in a.seeds:
        for arm,gen,aug in arms:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.RandomState(seed)
            net=Siamese().cuda();opt=torch.optim.Adam(net.parameters(),lr=1e-3)
            for step in range(a.steps):
                z,x,y=examples(real,gen,rng,a.batch,aug);opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(net(z,x).flatten(1),y);loss.backward();opt.step()
                if (step+1)%100==0:losses.append(dict(seed=seed,arm=arm,step=step+1,loss=float(loss)));print(seed,arm,step+1,float(loss),flush=True)
            net.eval();m,d=evaluate(net,evaluation,seed,arm);all_metrics+=m;all_decisions+=d
            torch.save(net.state_dict(),out/f'{arm}_seed_{seed}.pt')
            print('Evaluated',seed,arm,np.mean([r['mean_iou'] for r in m]),flush=True)
    pd.DataFrame(all_metrics).to_csv(out/'per_sequence.csv',index=False);pd.DataFrame(all_decisions).to_csv(out/'per_frame.csv',index=False);pd.DataFrame(losses).to_csv(out/'training_losses.csv',index=False)
    per_seed=pd.DataFrame(all_metrics).groupby(['arm','seed'],as_index=False)[['mean_iou','recall_50']].mean();per_seed.to_csv(out/'per_seed.csv',index=False)
    per_seed.groupby('arm')[['mean_iou','recall_50']].agg(['mean','std']).to_csv(out/'summary.csv')
    print(per_seed.to_string(index=False),flush=True)
if __name__=='__main__':main()
