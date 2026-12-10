"""Audit whether tracker/optical-flow agreement detects tracker errors on real videos."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from evaluate_real import box_iou
from verify_candidates import clip
HERE=Path(__file__).resolve().parents[1];DATA=HERE/'data/DAVIS'

def main():
    cv2.setNumThreads(4);rows=[]
    for r in pd.read_csv(HERE/'results/sequence_manifest.csv').query("role == 'val'").itertuples(index=False):
        images=sorted((DATA/'JPEGImages/480p'/r.sequence).glob('*.jpg'))[:25]
        frame=cv2.imread(str(images[0]));h,w=frame.shape[:2]
        fb=(int(r.x),int(r.y),int(r.w),int(r.h));tracker=cv2.TrackerMIL_create();tracker.init(frame,fb);prev=frame
        for path in images[1:]:
            frame=cv2.imread(str(path));ok,pred=tracker.update(frame)
            a=cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
            x,y,bw,bh=fb;region=flow[y:y+bh,x:x+bw]
            delta=np.median(region.reshape(-1,2),axis=0) if region.size else np.zeros(2)
            fb=clip((x+delta[0],y+delta[1],bw,bh),w,h)
            mask=np.asarray(Image.open(DATA/'Annotations/480p'/r.sequence/(path.stem+'.png')))
            yy,xx=np.where(mask==r.object_id)
            if len(xx):
                target=(int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1))
                rows.append(dict(sequence=r.sequence,frame=path.stem,tracker_ok=bool(ok),
                    tracker_flow_iou=box_iou(pred,fb) if ok else 0.,
                    ground_truth_iou=box_iou(pred,target) if ok else 0.))
            prev=frame
        print('Verifier audit',r.sequence,flush=True)
    out=HERE/'results/real_validation';d=pd.DataFrame(rows);d.to_csv(out/'verifier_audit.csv',index=False)
    y=(d.ground_truth_iou>=.5).astype(int)
    print('Frames:',len(d),'agreement AUROC for IoU>=0.5:',roc_auc_score(y,d.tracker_flow_iou),
          'Spearman:',d[['ground_truth_iou','tracker_flow_iou']].corr(method='spearman').iloc[0,1],flush=True)
if __name__=='__main__':main()
