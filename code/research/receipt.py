"""Verify the official aggregate, prediction digest and export identity."""
import hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'outputs'
log=(out/'test.log').read_text()
decoder=json.JSONDecoder()
prediction,end=decoder.raw_decode(log)
score,_=decoder.raw_decode(log[end:].lstrip())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert score['n']==prediction['n']==240
assert abs(100*score['correct']/score['n']-score['accuracy'])<1e-10
assert score['predictions_sha256']==digest(out/'test.json')
assert score['scorer_sha256'] in (root/'official.sha256').read_text()
for line in (root/'frozen.sha256').read_text().splitlines():
    h,p=line.split(None,1)
    assert h==digest(root/p)
peak=int(re.search(r'peak_container_bytes\s+(\d+)',log)[1])
cpu=int(re.search(r'usage_usec (\d+)',log)[1])/1e6
receipt=dict(**score,prediction_seconds=prediction['prediction_seconds'],
             total_prediction_scoring_seconds=prediction['prediction_seconds']+score['scoring_seconds'],
             container_cpu_seconds=cpu,container_peak_memory_bytes=peak,
             full_score_sha256=digest(out/'test-score.json'),
             export_manifest_sha256=digest(root/'frozen.sha256'),
             export_bytes=sum(p.stat().st_size for p in (root/'submission').rglob('*') if p.is_file()))
(root/'official-summary.json').write_text(json.dumps(receipt,indent=2)+'\n')
