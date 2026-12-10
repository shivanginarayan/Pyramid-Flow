"""Download the 64 preregistered Ottawa MATLAB sources, checking publisher hashes."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, Request

HERE=Path(__file__).resolve().parent
BASE='https://data.mendeley.com/public-api/datasets/msxs4vj48g/files'
FOLDERS={'0':'6f6a2a17-c54d-47dc-bc02-b145233de93d','1':'06fee1a5-1041-4f74-bbf5-4ddb3872876a'}
CONDS=('H_H','R_U','R_M','S_W','V_U','B_R','K_A','F_B')

def fetch(url):
    with urlopen(Request(url,headers={'User-Agent':'academic-motor-research/1.0'}),timeout=120) as r: return r.read()

def get(item):
    details=item['content_details']; name=item['filename']
    if Path(name).name!=name or not details['download_url'].startswith('https://data.mendeley.com/public-files/datasets/msxs4vj48g/files/'):
        raise ValueError('Unexpected name or URL')
    out=HERE/'recordings'/name; out.parent.mkdir(exist_ok=True)
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    if not out.exists() or sha(out)!=details['sha256_hash']:
        tmp=out.with_suffix('.part')
        try:
            tmp.write_bytes(fetch(details['download_url']))
            if sha(tmp)!=details['sha256_hash']: raise ValueError('Checksum mismatch '+name)
            os.replace(str(tmp),str(out))
        finally:
            if tmp.exists(): tmp.unlink()
    print('Verified',name,flush=True)

def main():
    metadata=[]
    for load, folder in FOLDERS.items():
        url=f'{BASE}?folder_id={folder}&version=1&%24start=0&%24limit=1000'
        entries=json.loads(fetch(url))
        required={f'{condition}_{speed}_{load}.mat' for condition in CONDS for speed in range(1,5)}
        chosen=[x for x in entries if x['filename'] in required]
        if {x['filename'] for x in chosen}!=required: raise ValueError('Expected source files missing')
        metadata.extend(chosen)
    (HERE/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(get,metadata))
    print('Verified',len(metadata),'source recordings')

if __name__=='__main__': main()
