"""Write the completed feasibility report using saved outputs; no model selection."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
def main():
    root=HERE/'results/standard';train=root/'tracker_training'
    per_seed=pd.read_csv(train/'per_seed.csv');details=pd.read_csv(train/'per_sequence.csv')
    if per_seed.duplicated(['arm','seed']).any():raise ValueError('Duplicate seed results')
    if set(per_seed.seed)!={7,42,123}:raise ValueError('Incomplete seeds')
    for arm,g in per_seed.groupby('arm'):
        if len(g)!=3:raise ValueError(f'Incomplete arm {arm}')
        if len(details[details.arm==arm])!=24:raise ValueError(f'Incomplete sequences {arm}')
    summary=per_seed.groupby('arm')[['mean_iou','recall_50']].agg(['mean','std'])
    protocol=json.loads((train/'protocol.json').read_text())
    motion=pd.read_csv(root/'motion_audit/summary.csv')
    verification=pd.read_csv(root/'candidate_verification/summary.csv')
    candidates=pd.read_csv(root/'candidates_manifest.csv')
    rows=['# Completed tracking feasibility pilot','',
      'The queued short jobs completed, followed by a longer 121-frame-per-clip experiment and fixed-budget downstream training. All PF generation uses the original video checkpoint. This is a small exploratory development experiment, not a publication-ready tracking benchmark.','',
      '## Data and execution','',
      f'- DAVIS 2017 is locally available and passed ZIP integrity and split checks. Eight train and eight separate validation sources were fixed before scoring.',
      f'- The short pilot produced eight 25-frame clips. The standard follow-up produced {len(candidates)} clips and {int(candidates.frames.sum())} frames from the same four training images. Repeated prompts/seeds are correlated and are not eight independent source scenes.',
      f'- Standard generation used 10 steps per stage and 16 temporal units; mean generation time was {candidates.seconds.mean():.1f} seconds per clip on an A100 80 GB, excluding initial model loading. This is a workload measurement with other cluster jobs present.',
      '- CSRT from a pilot-local OpenCV contrib package supplied standard pseudo-boxes; dense flow and source-mask feature tracks supplied heuristic verification. MIL was used in the historical short experiment. CSRT repeatability passed on both eight synthetic fixtures and eight real sequences.',
      '- Independent human annotations of generated trajectories have not been collected. Pseudo-boxes are not ground truth. Source-mask point retention and flow agreement can also follow the wrong target.',
      '', '## Generated-data selection','',
      f'The fixed exploratory motion check accepted {int(motion.exploratory_motion_pass.sum())}/{len(motion)} clips before the agreement requirement. The combined motion/retention/CSRT-flow rule retained {len(protocol["accepted"])}/{len(candidates)} clips: '+(', '.join(protocol['accepted']) or 'none')+'.',
      '', '## Downstream result','',
      'Each arm used the same three-convolution translation-only Siamese tracker from scratch, 600 Adam steps, batch 16, seeds 7/42/123 and final checkpoints. Every seed was scored on all eight real development sequences and the first 25 frames, excluding initialization. No tracking evaluation label chose checkpoints or filtering parameters. This is a weak fixed-scale feasibility control; it cannot establish state-of-the-art tracking.',
      '', '| Training arm | Mean box IoU | Seed SD | Recall at IoU 0.5 |','| --- | ---: | ---: | ---: |']
    for arm,r in summary.iterrows():rows.append(f'| {arm} | {r[("mean_iou","mean")]:.4f} | {r[("mean_iou","std")]:.4f} | {r[("recall_50","mean")]:.4f} |')
    rows+=['','Seed SD describes variation in these three training runs, not uncertainty across machines, videos or populations. The eight real sequences were already inspected for the separate baseline/verifier audits, so this is development evaluation, not an untouched final test.','']
    if 'pf_filtered' in set(per_seed.arm):
        pivot=per_seed.pivot(index='seed',columns='arm',values='mean_iou')
        gain=pivot.pf_filtered-pivot.real_augmented
        random_gain=pivot.pf_filtered-pivot.pf_random_subset
        rows+=['Filtered-minus-real-augmentation IoU by seed: '+', '.join(f'{s}: {gain[s]:+.4f}' for s in gain.index)+'.',
               'Filtered-minus-random-subset IoU by seed: '+', '.join(f'{s}: {random_gain[s]:+.4f}' for s in random_gain.index)+'.','']
        if (gain>0).all() and (random_gain>0).all():
            rows+=['The filtered arm is better than both controls in each of the three tested seeds. This is a preliminary effect worth replicating; it is not evidence of general tracking improvement or novelty.']
        else:rows+=['The filtered arm does not consistently beat both controls across seeds. The current run does not demonstrate a reliable advantage for the selection framework.']
    else:rows+=['No generated clip met the combined rule; filtered and size-matched random arms were skipped explicitly. This is a feasibility failure for the selected gate and videos, not a fabricated successful framework.']
    rows+=['','## Remaining research requirements','',
      'The infrastructure and local data are operational. A paper still needs independent label-quality annotation, a strong modern tracker, many more training sources, full-length/occlusion-aware evaluation and a fresh real test set. The prompts do not guarantee motion or occlusion. Static generation, disappearing targets, label drift and source imbalance remain substantive research problems. The generic generation-to-pseudo-label pipeline has prior art; using PF alone does not establish novelty.',
      '', 'Files: `results/standard/tracker_training/` for checkpoints, protocol and seed/sequence/frame scores; `results/standard/motion_audit/` for motion measurements and nine-frame views; `results/standard/previews/` for MP4 previews; `protocol/PROTOCOL.md` for decisions and amendments.']
    (HERE/'RESULTS.md').write_text('\n'.join(rows)+'\n')
    print(summary.to_string())
if __name__=='__main__':main()
