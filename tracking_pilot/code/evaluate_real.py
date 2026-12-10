"""Measure OpenCV MIL tracker against DAVIS validation mask-derived boxes."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parents[1];DATA=HERE/'data/DAVIS'

def box_iou(a,b):
    ax,ay,aw,ah=a;bx,by,bw,bh=b
    x=max(0,min(ax+aw,bx+bw)-max(ax,bx));y=max(0,min(ay+ah,by+bh)-max(ay,by))
    inter=x*y;union=aw*ah+bw*bh-inter
    return inter/union if union>0 else 0.

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tracker',choices=['MIL','CSRT'],default='MIL')
    args=parser.parse_args()
    cv2.setNumThreads(4)
    manifest=pd.read_csv(HERE/'results/sequence_manifest.csv')
    rows=[];decisions=[]
    for r in manifest[manifest.role=='val'].itertuples(index=False):
        images=sorted((DATA/'JPEGImages/480p'/r.sequence).glob('*.jpg'))[:25]
        net=cv2.TrackerCSRT_create() if args.tracker=='CSRT' else cv2.TrackerMIL_create()
        first=cv2.imread(str(images[0]))
        initial=(int(r.x),int(r.y),int(r.w),int(r.h));net.init(first,initial)
        valid=0;failures=0;ious=[]
        for idx,path in enumerate(images):
            frame=cv2.imread(str(path));mask=np.asarray(Image.open(DATA/'Annotations/480p'/r.sequence/(path.stem+'.png')))
            ys,xs=np.where(mask==r.object_id)
            if idx==0:ok,pred=True,initial
            else:ok,pred=net.update(frame)
            if not ok: failures+=1
            if len(xs):
                target=(int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1))
                iou=box_iou(pred,target) if ok else 0.;ious.append(iou);valid+=1
                decisions.append(dict(sequence=r.sequence,frame=idx,iou=iou,tracker_success=bool(ok)))
        if not valid:raise ValueError(f'No visible target {r.sequence}')
        rows.append(dict(sequence=r.sequence,frames=len(images),visible_frames=valid,failures=failures,
            mean_iou=float(np.mean(ious)),recall_50=float(np.mean(np.array(ious)>=.5))))
        print(r.sequence,rows[-1],flush=True)
    out=HERE/'results'/('real_validation' if args.tracker=='MIL' else 'real_validation_csrt');out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(decisions).to_csv(out/'per_frame.csv',index=False)
    print('Macro mean IoU:',np.mean([r['mean_iou'] for r in rows]))
if __name__=='__main__':main()
