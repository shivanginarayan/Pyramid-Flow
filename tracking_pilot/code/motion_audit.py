"""Track source-mask feature points and background separately; exploratory motion gate."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['short','standard'],default='standard');a=ap.parse_args()
    root=HERE/'results' if a.variant=='short' else HERE/'results'/a.variant
    images=HERE/'outputs/candidates' if a.variant=='short' else HERE/'outputs'/a.variant/'candidates'
    sources=pd.read_csv(HERE/'results/sequence_manifest.csv').set_index('sequence')
    candidates=pd.read_csv(root/'candidates_manifest.csv');summary=[];records=[]
    out=root/'motion_audit';out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(4)
    for r in candidates.itertuples(index=False):
        paths=sorted((images/r.name).glob('[0-9][0-9][0-9][0-9].png'))
        first=cv2.imread(str(paths[0]));h,w=first.shape[:2];prev=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)
        source=sources.loc[r.sequence]
        mask=np.asarray(Image.open(HERE/'data/DAVIS/Annotations/480p'/r.sequence/'00000.png'))
        mask=cv2.resize((mask==source.object_id).astype('uint8')*255,(w,h),interpolation=cv2.INTER_NEAREST)
        target_mask=cv2.erode(mask,np.ones((3,3),'uint8'))
        background_mask=cv2.bitwise_not(cv2.dilate(mask,np.ones((21,21),'uint8')))
        groups={}
        for name,area in [('target',target_mask),('background',background_mask)]:
            pts=cv2.goodFeaturesToTrack(prev,maxCorners=150,qualityLevel=.01,minDistance=5,mask=area)
            if pts is None or len(pts)<5:raise ValueError(f'Insufficient {name} features {r.name}')
            groups[name]={'points':pts,'n':len(pts),'total':np.zeros(2),'travel':0.}
        max_relative=0.;relative_travel=0.;panels=[]
        for index,path in enumerate(paths[1:],1):
            frame=cv2.imread(str(path));gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);delta={}
            for name,state in groups.items():
                p=state['points']
                if p is None or len(p)<3:delta[name]=np.zeros(2);state['points']=None;continue
                q,status,_=cv2.calcOpticalFlowPyrLK(prev,gray,p,None,winSize=(21,21),maxLevel=3)
                back,bstatus,_=cv2.calcOpticalFlowPyrLK(gray,prev,q,None,winSize=(21,21),maxLevel=3)
                valid=(status.ravel()==1)&(bstatus.ravel()==1)&(np.linalg.norm((back-p).reshape(-1,2),axis=1)<1.5)
                delta[name]=np.median((q-p).reshape(-1,2)[valid],axis=0) if valid.any() else np.zeros(2)
                state['points']=q[valid].reshape(-1,1,2);state['total']+=delta[name];state['travel']+=float(np.linalg.norm(delta[name]))
            relative=groups['target']['total']-groups['background']['total']
            max_relative=max(max_relative,float(np.linalg.norm(relative)))
            relative_travel+=float(np.linalg.norm(delta['target']-delta['background']))
            records.append(dict(name=r.name,frame=index,relative_x=relative[0],relative_y=relative[1],
                target_points=0 if groups['target']['points'] is None else len(groups['target']['points'])))
            prev=gray
        diag=float(np.hypot(r.w,r.h));state=groups['target'];retained=(0 if state['points'] is None else len(state['points']))/state['n']
        row=dict(name=r.name,frames=len(paths),initial_target_points=state['n'],target_retention=retained,
            max_relative_displacement_pixels=max_relative,relative_displacement_diagonals=max_relative/diag,
            relative_travel_diagonals=relative_travel/diag,background_travel_pixels=groups['background']['travel'],
            exploratory_motion_pass=bool(max_relative/diag>=.1 and retained>=.2))
        summary.append(row)
        sheet=Image.new('RGB',(960,576),'black')
        for k,index in enumerate(np.linspace(0,len(paths)-1,9).round().astype(int)):
            im=Image.open(paths[index]).convert('RGB');im.thumbnail((320,192));draw=ImageDraw.Draw(im);draw.text((4,4),f'frame {index}',fill='yellow');sheet.paste(im,((k%3)*320,(k//3)*192))
        sheet.save(out/f'{r.name}_nine_frames.jpg')
        print(row,flush=True)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(records).to_csv(out/'point_tracks.csv',index=False)
if __name__=='__main__':main()
