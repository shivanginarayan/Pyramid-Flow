"""Re-evaluate saved checkpoints and retain auditable predicted/target boxes."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from train_tracker import Siamese,make_real,evaluate,HERE

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    out=HERE/'results/standard/tracker_training'
    expected=pd.read_csv(out/'per_sequence.csv');_,bank=make_real(pd.read_csv(HERE/'results/sequence_manifest.csv'))
    rows=[];scores=[]
    for (arm,seed),g in expected.groupby(['arm','seed']):
        net=Siamese().cuda().eval();net.load_state_dict(torch.load(out/f'{arm}_seed_{seed}.pt',map_location='cuda'),strict=True)
        m,d=evaluate(net,bank,int(seed),arm);scores+=m;rows+=d
    observed=pd.DataFrame(scores)
    merged=expected.merge(observed,on=['arm','seed','sequence'],suffixes=('_saved','_reload'),validate='one_to_one')
    error=float((merged.mean_iou_saved-merged.mean_iou_reload).abs().max())
    if error>1e-6:raise ValueError(f'Checkpoint metric reproduction mismatch {error}')
    frame=pd.DataFrame(rows)
    left=np.maximum(frame.predicted_x,frame.target_x);top=np.maximum(frame.predicted_y,frame.target_y)
    right=np.minimum(frame.predicted_x+frame.predicted_w,frame.target_x+frame.target_w)
    bottom=np.minimum(frame.predicted_y+frame.predicted_h,frame.target_y+frame.target_h)
    intersection=np.maximum(right-left,0)*np.maximum(bottom-top,0)
    union=frame.predicted_w*frame.predicted_h+frame.target_w*frame.target_h-intersection
    recomputed=intersection/union
    box_error=float(np.max(np.abs(recomputed-frame.iou)))
    if box_error>1e-6:raise ValueError(f'Box score mismatch {box_error}')
    if frame.duplicated(['arm','seed','sequence','frame']).any():raise ValueError('Duplicate evaluated frame')
    frame.to_csv(out/'audited_frame_boxes.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(checkpoints=len(expected.groupby(['arm','seed'])),
        sequences=len(merged),frames=len(frame),max_checkpoint_metric_difference=error,max_iou_recompute_difference=box_error),indent=2)+'\n')
    print('Saved checkpoint/box audit:',error,box_error,len(frame),flush=True)

if __name__=='__main__':main()
