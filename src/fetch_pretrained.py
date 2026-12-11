import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def fetch_weights(names=None):
 models=json.loads((ROOT/'pretrained_manifest.json').read_text())
 for name,entry in models.items():
  if names is not None and name not in names:continue
  path=ROOT/'models'/name
  if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']:continue
  path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
  urllib.request.urlretrieve(entry['url'],tmp)
  if hashlib.sha256(tmp.read_bytes()).hexdigest()!=entry['sha256']:raise RuntimeError('Weight checksum mismatch: '+name)
  tmp.replace(path);print('Verified',name,flush=True)
if __name__=='__main__':fetch_weights()
