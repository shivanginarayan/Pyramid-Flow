"""Exploratory MIL vs dense-flow agreement; not pseudo-label ground truth."""
from pathlib import Path
import argparse
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
import cv2
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from evaluate_real import box_iou

HERE=Path(__file__).resolve().parents[1]

def clip(b,w,h):
    x,y,bw,bh=b;x=max(0,min(w-1,x));y=max(0,min(h-1,y))
    return (int(x),int(y),max(1,min(int(bw),w-int(x))),max(1,min(int(bh),h-int(y))))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['short','standard'],default='short')
    args=parser.parse_args()
    result_root=HERE/'results' if args.variant=='short' else HERE/'results'/args.variant
    output_root=HERE/'outputs/candidates' if args.variant=='short' else HERE/'outputs'/args.variant/'candidates'
    cv2.setNumThreads(4)
    table=pd.read_csv(result_root/'candidates_manifest.csv')
    if len(table)!=8:raise ValueError('Expected all eight generated candidates')
    results=[];trajectories=[]
    tracker_name='CSRT' if args.variant=='standard' else 'MIL'
    if tracker_name=='CSRT' and not hasattr(cv2,'TrackerCSRT_create'):
        raise RuntimeError('Pilot-local OpenCV contrib is required for CSRT')
    for r in table.itertuples(index=False):
        tracker_seed=int(hashlib.sha256(r.name.encode()).hexdigest()[:7],16)
        cv2.setRNGSeed(tracker_seed)
        folder=output_root/r.name;paths=sorted(folder.glob('[0-9][0-9][0-9][0-9].png'))
        if len(paths)!=r.frames or len(paths)<2:raise ValueError(f'Invalid frames {r.name}')
        first=cv2.imread(str(paths[0]));height,width=first.shape[:2]
        box=clip((round(r.x),round(r.y),round(r.w),round(r.h)),width,height)
        tracker=cv2.TrackerCSRT_create() if tracker_name=='CSRT' else cv2.TrackerMIL_create()
        tracker.init(first,box);flow_box=box;prev=first
        overlaps=[];displacements=[];failures=0;thumbs=[]
        flow_position=np.array(flow_box[:2],dtype=float)
        for index,path in enumerate(paths):
            frame=cv2.imread(str(path))
            if index:
                ok,pred=tracker.update(frame)
                if not ok:failures+=1;pred=box
                a=cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
                x,y,w,h=flow_box; region=flow[y:y+h,x:x+w]
                delta=np.median(region.reshape(-1,2),axis=0) if region.size else np.zeros(2)
                flow_position+=delta
                flow_position[0]=np.clip(flow_position[0],0,width-w)
                flow_position[1]=np.clip(flow_position[1],0,height-h)
                flow_box=clip((*flow_position,w,h),width,height)
                overlaps.append(box_iou(pred,flow_box));displacements.append(float(np.linalg.norm(delta)))
                box=clip(pred,width,height)
            else:ok=True
            trajectories.append(dict(name=r.name,frame=index,tracker=tracker_name,tracker_x=box[0],tracker_y=box[1],tracker_w=box[2],tracker_h=box[3],
                                     flow_x=flow_box[0],flow_y=flow_box[1],flow_w=flow_box[2],flow_h=flow_box[3],tracker_success=bool(ok)))
            if index in {0,len(paths)//2,len(paths)-1}:
                panel=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(panel)
                for b,col in [(box,'lime'),(flow_box,'red')]:
                    x,y,w,h=b;d.rectangle((x,y,x+w,y+h),outline=col,width=3)
                panel.thumbnail((320,192));thumbs.append(panel)
            prev=frame
        sheet=Image.new('RGB',(320*len(thumbs),192),'black')
        for k,im in enumerate(thumbs):sheet.paste(im,(320*k,0))
        dest=result_root/'candidate_contact_sheets';dest.mkdir(exist_ok=True);sheet.save(dest/f'{r.name}.jpg')
        results.append(dict(name=r.name,sequence=r.sequence,prompt=r.prompt,frames=len(paths),tracker=tracker_name,tracker_failures=failures,tracker_seed_requested=tracker_seed,
                            mean_tracker_flow_iou=float(np.mean(overlaps)),mean_flow_pixels_per_frame=float(np.mean(displacements))))
        print(results[-1],flush=True)
    out=result_root/'candidate_verification';out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(trajectories).to_csv(out/'trajectories.csv',index=False)
if __name__=='__main__':main()
