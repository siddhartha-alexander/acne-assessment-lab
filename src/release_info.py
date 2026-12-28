"""Identify and verify the exact trained checkpoints used for a release."""
import hashlib,json
from pathlib import Path
FILES=('severity_capsule.pth','severity_hybrid.joblib','type_capsule.pth','type_hybrid.joblib')
def load_release(root,verify=False):
 root=Path(root);path=root/'model_release.json'
 if not path.exists():return {'id':'hybrid-v1','fingerprint':'legacy'}
 release=json.loads(path.read_text())
 if verify:
  if set(release['model_hashes'])!=set(FILES):raise RuntimeError('Release checkpoint manifest is incomplete.')
  for name in FILES:
   actual=hashlib.sha256((root/'models'/name).read_bytes()).hexdigest()
   if actual!=release['model_hashes'][name]:raise RuntimeError('Model update is incomplete. Please retry after deployment finishes.')
 return release
