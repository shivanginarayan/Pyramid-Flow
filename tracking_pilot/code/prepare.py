"""Create deterministic train/validation sequence list and initial mask boxes."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'tracking_pilot';DATA=HERE/'data/DAVIS'

def choose(seq):
    masks=sorted((DATA/'Annotations/480p'/seq).glob('*.png'))
    imgs=sorted((DATA/'JPEGImages/480p'/seq).glob('*.jpg'))
    if not masks or not imgs or masks[0].stem!=imgs[0].stem: raise ValueError(f'Missing initial pair {seq}')
    mask=np.asarray(Image.open(masks[0])); ids,counts=np.unique(mask[mask>0],return_counts=True)
    if not len(ids):raise ValueError(f'Empty mask {seq}')
    target=int(ids[np.argmax(counts)]); y,x=np.where(mask==target)
    box=[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]
    if min(box[2:])<16:raise ValueError(f'Target too small {seq} {box}')
    w,h=Image.open(imgs[0]).size
    return dict(sequence=seq,initial_image=str(imgs[0]),object_id=target,x=box[0],y=box[1],w=box[2],h=box[3],width=w,height=h)

def main():
    rows=[]
    for role in ('train','val'):
        names=(DATA/f'ImageSets/2017/{role}.txt').read_text().split()
        names=sorted(names,key=lambda n:hashlib.sha256(n.encode()).hexdigest())[:8]
        for n in names:
            r=choose(n);r['role']=role;rows.append(r)
    df=pd.DataFrame(rows)
    out=HERE/'results';out.mkdir(exist_ok=True);df.to_csv(out/'sequence_manifest.csv',index=False)
    archive=HERE/'data/DAVIS-2017-trainval-480p.zip'
    digest=hashlib.sha256()
    with open(archive,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):digest.update(b)
    (HERE/'data/archive_sha256.txt').write_text(digest.hexdigest()+'  '+archive.name+'\n')
    print(df[['sequence','role','object_id','w','h']].to_string(index=False))
if __name__=='__main__':main()
