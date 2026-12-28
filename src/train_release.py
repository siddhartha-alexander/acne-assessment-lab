"""Refit r4 base/stacking heads from fixed released encoders and strict images.
Usage: python src/train_release.py --data-root strict_data --out training_runs/r4
This reproduces the selected configuration; it does not perform test-driven tuning.
"""
import argparse,copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
local=ROOT.parents[1]/'work/ml_vendor'
if local.exists():sys.path.insert(0,str(local))
import numpy as np,torch,joblib
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from lightgbm import LGBMClassifier
from hybrid_models import MultiScaleSwin,CapsuleEncoder
from pipeline import tensor
def models(task):
 return {'svm':SVC(C=10,kernel='linear',probability=True,class_weight='balanced',random_state=42),'random_forest':RandomForestClassifier(n_estimators=300,min_samples_leaf=4 if task=='severity' else 2,class_weight='balanced',random_state=42,n_jobs=4),'lightgbm':LGBMClassifier(n_estimators=150,num_leaves=15 if task=='severity' else 7,max_depth=5,min_child_samples=10,reg_lambda=1,verbosity=-1,class_weight='balanced',random_state=42,n_jobs=4)}
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--data-root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();assert args.out.resolve()!=ROOT,'Use a separate output directory.'
 (args.out/'models').mkdir(parents=True,exist_ok=True);(args.out/'results').mkdir(exist_ok=True);torch.set_num_threads(4);np.random.seed(42);torch.manual_seed(42);swin=MultiScaleSwin(ROOT/'models/swin_t.pth').eval()
 for task in ['severity','type']:
  proof=json.loads((ROOT/'results'/f'{task}_split_proof.json').read_text());rows=proof['all_records'];classes=sorted({r['label'] for r in rows});k=len(classes);rep=set(proof['representation_groups']);cap=CapsuleEncoder(k);cap.load_state_dict(torch.load(ROOT/'models'/f'{task}_capsule.pth',weights_only=True));cap.eval();cache=args.out/f'{task}_features.npy'
  if cache.exists():features=np.load(cache)
  else:
   features=[]
   with torch.inference_mode():
    for i,r in enumerate(rows):
     with Image.open(args.data_root/r['output_path']) as im:
      f=torch.cat([torch.nn.functional.normalize(swin(tensor(im,224)[None]),dim=1),torch.nn.functional.normalize(cap(tensor(im,96)[None],features=True),dim=1)],dim=1).numpy()[0];features.append(f)
     if i%100==0:print(task,'features',i,'/',len(rows),flush=True)
   features=np.stack(features);np.save(cache,features)
  ids={s:np.array([i for i,r in enumerate(rows) if (r['assigned_split']=='train' and r['group_id'] not in rep if s=='stack' else r['assigned_split']==s)]) for s in ['stack','valid','test']};x={s:features[ii] for s,ii in ids.items()};y={s:np.array([classes.index(rows[i]['label']) for i in ii]) for s,ii in ids.items()};base=models(task);oof=np.zeros((len(x['stack']),3*k))
  for tr,va in StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(x['stack'],y['stack']):
   for j,m in enumerate(base.values()):oof[va,j*k:(j+1)*k]=copy.deepcopy(m).fit(x['stack'][tr],y['stack'][tr]).predict_proba(x['stack'][va])
  meta=LogisticRegression(C=.1,class_weight=None if task=='severity' else 'balanced',max_iter=3000,random_state=42).fit(oof,y['stack'])
  for m in base.values():m.fit(x['stack'],y['stack'])
  joblib.dump({'base':base,'meta':meta,'classes':classes,'task':task,'model_version':'hybrid-r4','capsule_source':'v2' if task=='severity' else 'v1'},args.out/'models'/f'{task}_hybrid.joblib');result={}
  for split in ['valid','test']:
   p=meta.predict(np.concatenate([m.predict_proba(x[split]) for m in base.values()],axis=1));result[split]={'accuracy':float(accuracy_score(y[split],p)),'macro_f1':float(f1_score(y[split],p,labels=list(range(k)),average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y[split],p,labels=list(range(k))).tolist(),'predictions':[{'group_id':rows[i]['group_id'],'source_label':classes[int(t)],'prediction':classes[int(q)]} for i,t,q in zip(ids[split],y[split],p)]}
  (args.out/'results'/f'{task}_metrics.json').write_text(json.dumps(result,indent=2));print(task,{s:{key:result[s][key] for key in ['accuracy','macro_f1']} for s in result},flush=True)
