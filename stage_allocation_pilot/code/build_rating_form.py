"""Add an offline rating form to the anonymized review page."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
START = '<!-- interactive ratings start -->'
FORM = r'''
<!-- interactive ratings start -->
<style>
body{font:16px system-ui,sans-serif;margin:24px;max-width:1500px;background:#fafafa;color:#222}
section{padding:20px;margin:20px 0;background:white;border:1px solid #ddd;border-radius:8px}
video{max-width:100%} label{display:block;margin:10px 0} select{padding:5px}
button{padding:9px 14px;margin:6px;cursor:pointer} #rating-status{font-weight:bold}
.rating-fields{padding:10px;max-width:370px} textarea{width:95%;min-height:55px}
</style>
<aside><h2>Record your review</h2>
<p>Score each clip independently: 1 poor, 2 weak, 3 acceptable, 4 good, 5 excellent.
Assess plausible movement, requested action, and visible integrity separately.
Stillness alone does not establish good motion. Score before opening the arm key.
Scores are saved in this browser when storage is available. Export a CSV to retain them.</p>
<button id="export-ratings">Download ratings.csv</button><span id="rating-status"></span>
<p>Place the exported file at results/review/ratings.csv, then run code/evaluate_ratings.py in the pyramid environment.</p></aside>
<script>
(() => {
  const storageKey='pf-stage-allocation-review-v1';
  const columns=['motion_plausibility_1_to_5','prompt_fulfillment_1_to_5','visual_integrity_1_to_5'];
  const titles=['Motion plausibility','Prompt fulfillment','Visual integrity'];
  let saved={};
  try {saved=JSON.parse(localStorage.getItem(storageKey)||'{}');} catch(e) {}
  const entries=[];
  const status=document.getElementById('rating-status');
  function update(){
    const complete=entries.filter(e=>columns.every(c=>Number(e.values[c])>=1&&Number(e.values[c])<=5)).length;
    status.textContent=` ${complete}/${entries.length} clips fully scored`;
    try{localStorage.setItem(storageKey,JSON.stringify(Object.fromEntries(entries.map(e=>[e.id,e.values]))));}
    catch(e){status.textContent+=' — browser storage unavailable; export to save';}
  }
  document.querySelectorAll('section').forEach(section=>{
    const controls=document.createElement('div');
    ['Play together','Pause together','Restart together'].forEach((text,index)=>{
      const button=document.createElement('button');button.textContent=text;
      button.onclick=()=>section.querySelectorAll('video').forEach(v=>{
        if(index===0)v.play().catch(()=>{});
        if(index===1)v.pause();
        if(index===2){v.pause();v.currentTime=0;}
      });controls.append(button);
    });section.insertBefore(controls,section.querySelector('div'));
    section.querySelectorAll('video').forEach(video=>{
      const id=video.getAttribute('src').replace('.mp4','');
      const values={};
      columns.forEach(c=>{const v=Number((saved[id]||{})[c]); values[c]=v>=1&&v<=5?String(v):'';});
      values.notes=String((saved[id]||{}).notes||'');
      const entry={id,values};entries.push(entry);
      const fields=document.createElement('div');fields.className='rating-fields';
      columns.forEach((column,i)=>{
        const label=document.createElement('label');label.textContent=titles[i]+' ';
        const select=document.createElement('select');select.setAttribute('aria-label',id+' '+titles[i]);
        ['',1,2,3,4,5].forEach(value=>{const option=document.createElement('option');
          option.value=value;option.textContent=value||'Choose';select.append(option);});
        select.value=values[column];select.onchange=()=>{values[column]=select.value;update();};
        label.append(select);fields.append(label);
      });
      const noteLabel=document.createElement('label');noteLabel.textContent='Notes';
      const notes=document.createElement('textarea');notes.value=values.notes;
      notes.oninput=()=>{values.notes=notes.value;update();};noteLabel.append(notes);fields.append(noteLabel);
      video.parentElement.append(fields);
    });
  });
  document.getElementById('export-ratings').onclick=()=>{
    if(entries.some(e=>columns.some(c=>!e.values[c]))){
      status.textContent='Complete all three scores for every clip before exporting.';return;
    }
    const quote=value=>'"'+String(value).replace(/"/g,'""')+'"';
    const header=['blind_id',...columns,'notes'];
    const rows=[header,...entries.map(e=>[e.id,...columns.map(c=>e.values[c]),e.values.notes])];
    const blob=new Blob([rows.map(row=>row.map(quote).join(',')).join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});
    const url=URL.createObjectURL(blob);const link=document.createElement('a');
    link.href=url;link.download='ratings.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  update();
})();
</script>
'''


def main():
    page = HERE / 'results/review/index.html'
    text = page.read_text().split(START)[0]
    if text.count('<video ') != 24:
        raise ValueError('Expected 24 review videos')
    page.write_text(text + FORM)
    print('Built offline rating form for 24 videos')


if __name__ == '__main__': main()
