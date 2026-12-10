"""Diagnostic metrics and blinded review; no proxy-based quality winner."""
import csv
import html
import json
import random
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def pair_metrics(previous, current):
    # Backward flow samples the previous image at each current pixel.
    backward = cv2.calcOpticalFlowFarneback(current, previous, None, .5, 3, 15, 3, 5, 1.2, 0)
    yy, xx = np.mgrid[:current.shape[0], :current.shape[1]].astype(np.float32)
    mx, my = xx + backward[..., 0], yy + backward[..., 1]
    valid = (mx >= 0) & (mx < current.shape[1]-1) & (my >= 0) & (my < current.shape[0]-1)
    warped = cv2.remap(previous, mx, my, cv2.INTER_LINEAR)
    error = np.abs(warped.astype(float)-current.astype(float))[valid].mean() / 255
    return float(np.median(np.linalg.norm(backward, axis=-1))), float(error)


def main():
    records = json.loads((HERE / 'results/generation.json').read_text())
    assert len(records) == 24, 'Require complete paired pilot'
    metrics = []
    review = HERE / 'results/review'
    review.mkdir(exist_ok=True)
    for row in records:
        paths = sorted((HERE / 'outputs' / row['name']).glob('[0-9][0-9][0-9][0-9].png'))
        assert len(paths) == 121
        # Measure all adjacent frames at 320x192; diagnostics only.
        gray = [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (320,192)), cv2.COLOR_BGR2GRAY) for p in paths]
        pairs = [pair_metrics(a,b) for a,b in zip(gray[:-1], gray[1:])]
        sharp = np.mean([cv2.Laplacian(g, cv2.CV_64F).var() for g in gray])
        motion, warp = np.mean(pairs, axis=0)
        metrics.append(dict(name=row['name'], sequence=row['sequence'], seed=row['seed'],
            arm=row['arm'], seconds=row['seconds'], motion_px=motion,
            warp_error=warp, sharpness=sharp))
    df = pd.DataFrame(metrics)
    baseline = df[df.arm == 'uniform'].set_index(['sequence','seed']).seconds
    df['runtime_ratio'] = [r.seconds / baseline.loc[(r.sequence,r.seed)] for r in df.itertuples()]
    df['runtime_matched_5pct'] = df.runtime_ratio.between(.95, 1.05)
    df.to_csv(HERE / 'results/metrics.csv', index=False)
    df.groupby('arm')[['seconds','runtime_ratio','motion_px','warp_error','sharpness']].mean().to_csv(HERE / 'results/summary.csv')
    # Deterministic hidden mapping: no arm labels in review page or rating sheet.
    rng = random.Random(71123)
    mapping, ratings, sections = [], [], []
    for group, ((sequence, seed), subset) in enumerate(df.groupby(['sequence','seed'])):
        ordered = list(subset.itertuples()); rng.shuffle(ordered)
        videos = []
        for label, row in zip('ABC', ordered):
            blind = 'pair{:02d}_{}'.format(group, label)
            target = review / (blind + '.mp4')
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), 24, (640,384))
            if not writer.isOpened(): raise RuntimeError('MP4 encoder unavailable')
            for p in sorted((HERE / 'outputs' / row.name).glob('[0-9][0-9][0-9][0-9].png')):
                writer.write(cv2.imread(str(p)))
            writer.release()
            mapping.append(dict(blind_id=blind, name=row.name, arm=row.arm))
            ratings.append(dict(blind_id=blind, motion_plausibility_1_to_5='',
                prompt_fulfillment_1_to_5='', visual_integrity_1_to_5='', notes=''))
            videos.append('<div><p>{}</p><video controls loop width="400" src="{}.mp4"></video></div>'.format(blind,blind))
        prompt = next(r['prompt'] for r in records if r['sequence']==sequence)
        sections.append('<section><h2>Pair {:02d}</h2><p>{}</p><div style="display:flex;flex-wrap:wrap">{}</div></section>'.format(group,html.escape(prompt),''.join(videos)))
    pd.DataFrame(mapping).to_csv(HERE / 'results/blind_key.csv',index=False)
    rating_path = review / 'ratings.csv'
    if not rating_path.exists(): pd.DataFrame(ratings).to_csv(rating_path,index=False)
    (review / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Blinded PF comparison</title><h1>Blinded stage allocation pilot</h1><p>Rate motion plausibility, prompt fulfillment and visual integrity separately (1 poor, 5 excellent). Static output is not automatically good. Record ratings in ratings.csv before opening blind_key.csv.</p>' + ''.join(sections))
    failed = df[(df.arm != 'uniform') & ~df.runtime_matched_5pct]
    (HERE / 'results/REPORT.md').write_text(
        '# Stage allocation pilot\n\n24 videos completed: 4 images × 2 seeds × 3 schedules.\n\n'
        '{} of 16 alternative videos fall outside the preregistered ±5% measured runtime band. '
        'Out-of-band pairs cannot support a matched-runtime claim.\n\n'.format(len(failed)) +
        df.groupby('arm')[['seconds','runtime_ratio','motion_px','warp_error','sharpness']].mean().to_string() +
        '\n\nMetrics are diagnostics, not a motion-quality score. Human blinded ratings are pending in review/ratings.csv. '
        'No quality winner, novelty claim, or submission-readiness conclusion can be inferred from these proxies. '
        'Images, not frames or random seeds, are the four experimental units.\n')

if __name__ == '__main__': main()
