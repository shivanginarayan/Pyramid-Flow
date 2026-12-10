"""Apply the frozen continuation gate after a reviewer fills blinded ratings."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
COLS = ['motion_plausibility_1_to_5', 'prompt_fulfillment_1_to_5', 'visual_integrity_1_to_5']


def main():
    ratings = pd.read_csv(HERE / 'results/review/ratings.csv')
    key = pd.read_csv(HERE / 'results/blind_key.csv')
    metrics = pd.read_csv(HERE / 'results/metrics.csv')
    if len(ratings) != 24 or ratings.blind_id.duplicated().any() or set(ratings.blind_id) != set(key.blind_id):
        raise ValueError('Expected exactly one rating per blinded video')
    values = ratings[COLS].apply(pd.to_numeric, errors='raise')
    if values.isna().any().any() or not ((values >= 1) & (values <= 5)).all().all():
        raise ValueError('Complete all ratings with scores from 1 to 5 before unblinding')
    ratings[COLS] = values
    combined = ratings.merge(key, on='blind_id', validate='one_to_one').merge(
        metrics.drop(columns=['arm']), on='name', validate='one_to_one')
    by_image = combined.groupby(['arm','sequence'])[COLS].mean()
    baseline = by_image.loc['uniform']
    gates = {}
    for arm in ['coarse','fine']:
        delta = by_image.loc[arm] - baseline
        matched = int(combined[combined.arm == arm].runtime_matched_5pct.sum())
        improved = int((delta[COLS[0]] >= .5).sum())
        fidelity = bool((delta[COLS[1:]].mean() >= -.25).all())
        gates[arm] = dict(runtime_matched_pairs=matched, improved_images=improved,
            mean_rating_deltas=delta.mean().to_dict(),
            exploratory_gate_passed=bool(matched >= 7 and improved >= 3 and fidelity))
    (HERE / 'results/rating_decision.json').write_text(json.dumps(gates, indent=2))
    combined.to_csv(HERE / 'results/unblinded_ratings.csv', index=False)
    print(json.dumps(gates, indent=2))
    print('Passing permits a broader study; it does not establish novelty or submission readiness.')

if __name__ == '__main__': main()
