"""Reconstruct the frozen experiment split from the three original input ZIPs."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
names={'detection':'acne-detection-yolo.v1i.coco.zip',
       'severity':'Acne Severity Classification.v3i.folder.zip',
       'type':'Acne type classification.v3i.folder.zip'}
ap=argparse.ArgumentParser()
ap.add_argument('--input-dir',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args()
if args.out.exists():
    raise SystemExit('Use a fresh output directory.')
summary=json.loads((ROOT/'data'/'strict_summary.json').read_text())
rows=[json.loads(s) for s in (ROOT/'data'/'strict_manifest.jsonl').read_text().splitlines()]
args.out.mkdir(parents=True)
for task,name in names.items():
    path=args.input_dir/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['inputs'][name]['sha256'],name
    with zipfile.ZipFile(path) as z:
        for r in rows:
            if r['task']==task and r['status'].startswith('retained'):
                data=z.read(r['member'])
                assert hashlib.sha256(data).hexdigest()==r['sha256']
                target=args.out/r['output_path']
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)
# Rebuild COCO annotations in the coordinated strict detection splits.
lookup={r['member']:r for r in rows if r['task']=='detection' and r['status'].startswith('retained')}
with zipfile.ZipFile(args.input_dir/names['detection']) as z:
    original={split:json.loads(z.read(split+'/_annotations.coco.json')) for split in ['train','valid','test']}
    outputs={split:{'images':[],'annotations':[],'categories':original['train']['categories'],'licenses':original['train'].get('licenses',[])} for split in ['train','valid','test']}
    for oldsplit,j in original.items():
        annotations={}
        for a in j['annotations']:annotations.setdefault(a['image_id'],[]).append(a)
        for image in j['images']:
            key=oldsplit+'/'+image['file_name']
            if key not in lookup:continue
            split=lookup[key]['assigned_split'];out=outputs[split];newid=len(out['images'])
            out['images'].append(dict(image,id=newid))
            for a in annotations.get(image['id'],[]):out['annotations'].append(dict(a,id=len(out['annotations']),image_id=newid))
    for split,j in outputs.items():
        folder=args.out/'data'/'detection'/split;folder.mkdir(parents=True,exist_ok=True)
        (folder/'_annotations.coco.json').write_text(json.dumps(j),encoding='utf-8')
shutil.copyfile(ROOT/'data'/'strict_manifest.jsonl',args.out/'manifest.jsonl')
print('Strict experiment images restored. Classification training can now use --data-root',args.out)
