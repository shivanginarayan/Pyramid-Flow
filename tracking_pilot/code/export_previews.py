"""Package existing generated PNG frames as MP4 previews without changing data."""
import argparse
from pathlib import Path
import cv2
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['short','standard'],default='standard');a=ap.parse_args()
    results=HERE/'results' if a.variant=='short' else HERE/'results'/a.variant
    outputs=HERE/'outputs/candidates' if a.variant=='short' else HERE/'outputs'/a.variant/'candidates'
    out=results/'previews';out.mkdir(parents=True,exist_ok=True)
    for r in pd.read_csv(results/'candidates_manifest.csv').itertuples(index=False):
        paths=sorted((outputs/r.name).glob('[0-9][0-9][0-9][0-9].png'))
        if len(paths)!=r.frames:raise ValueError('Incomplete frames')
        first=cv2.imread(str(paths[0]));h,w=first.shape[:2]
        video=cv2.VideoWriter(str(out/f'{r.name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(w,h))
        if not video.isOpened():raise RuntimeError('MP4 writer unavailable')
        for p in paths:video.write(cv2.imread(str(p)))
        video.release()
    print(f'Saved {len(pd.read_csv(results/"candidates_manifest.csv"))} MP4 previews to {out}')
if __name__=='__main__':main()
