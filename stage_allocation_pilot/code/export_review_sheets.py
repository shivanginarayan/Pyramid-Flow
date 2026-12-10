"""Export timestamped contact sheets from the existing review mapping.

These help inspect gross trajectory changes; they cannot establish smoothness
between sampled frames or replace playback and independent human ratings.
"""
import json
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
FRAMES = [0, 20, 40, 60, 80, 100, 120]


def main():
    key = pd.read_csv(HERE / 'results/blind_key.csv')
    records = {r['name']: r for r in json.loads((HERE / 'results/generation.json').read_text())}
    out = HERE / 'results/review/contact_sheets'
    out.mkdir(exist_ok=True)
    for pair, rows in key.groupby(key.blind_id.str.rsplit('_', n=1).str[0]):
        sheet = Image.new('RGB', (7*240, 3*172+50), 'white')
        draw = ImageDraw.Draw(sheet)
        prompt = records[rows.iloc[0]['name']]['prompt']
        draw.text((8, 8), pair + ': ' + prompt, fill='black')
        for row_index, row in enumerate(rows.itertuples(index=False)):
            top = 50 + row_index*172
            for column, frame in enumerate(FRAMES):
                path = HERE / 'outputs' / row.name / ('%04d.png' % frame)
                with Image.open(path) as image:
                    sheet.paste(image.convert('RGB').resize((240,144)), (column*240,top+24))
                draw.text((column*240+4,top+4), '{}  {:.2f}s'.format(row.blind_id,frame/24),fill='black')
        sheet.save(out / (pair + '.jpg'), quality=92)
    print('Exported {} contact sheets'.format(key.blind_id.str.rsplit('_', n=1).str[0].nunique()))


if __name__ == '__main__': main()
