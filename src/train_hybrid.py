"""Hybrid experiment: disjoint representation training and group-safe stacking."""
import sys,json,hashlib,random,time,collections,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[1]/'work/ml_vendor'))
import numpy as np,torch,joblib
from torch.utils.data import Dataset,DataLoader
from PIL import Image,ImageOps
from torchvision.transforms import functional as TF
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,accuracy_score,f1_score,confusion_matrix,cohen_kappa_score
from lightgbm import LGBMClassifier
from hybrid_models import CapsuleEncoder,MultiScaleSwin

def prep(im,size):
 im=ImageOps.pad(im.convert('RGB'),(size,size),color='black')
 return TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
class Images(Dataset):
 def __init__(self,rows):self.rows=rows
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]
  with Image.open(DATA/r['output_path']) as im:return prep(im,224),prep(im,96),r['label_index']
def save(name,data):(ROOT/'results'/name).write_text(json.dumps(data,indent=2))
def factory():return {'svm':make_pipeline(StandardScaler(),SVC(C=1,probability=True,class_weight='balanced',random_state=42)), 'random_forest':RandomForestClassifier(n_estimators=200,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=4),'lightgbm':LGBMClassifier(n_estimators=150,num_leaves=15,max_depth=5,verbosity=-1,class_weight='balanced',random_state=42,n_jobs=4)}
def metric(y,p,k):return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=list(range(k)),average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=list(range(k))).tolist(),'per_class':classification_report(y,p,labels=list(range(k)),output_dict=True,zero_division=0)}
if __name__=='__main__':
 start=time.time();torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42)
 DATA=Path(os.environ.get('DATA_ROOT',str(ROOT.parents[1]/'work/reproduced_strict_data')))
 allrows=[json.loads(s) for s in (DATA/'manifest.jsonl').read_text().splitlines()]
 swin=MultiScaleSwin(ROOT/'models/swin_t.pth').eval()
 for task in ['severity','type']:
  rr=[r for r in allrows if r['task']==task and r['status'].startswith('retained')]
  # One deterministic representative per group, reducing augmentation dominance.
  grouped={}
  for r in sorted(rr,key=lambda x:x['member']):grouped.setdefault(r['group_id'],r)
  rows=list(grouped.values());classes=sorted({r['label'] for r in rows})
  for r in rows:r['label_index']=classes.index(r['label'])
  train=[r for r in rows if r['assigned_split']=='train']
  representation,stackrows=train_test_split(train,test_size=.4,stratify=[r['label'] for r in train],random_state=42)
  assert not {r['group_id'] for r in representation}&{r['group_id'] for r in stackrows}
  cap=CapsuleEncoder(len(classes),normalize_head=os.environ.get("NORMALIZE_CAPSULE_HEAD","0")=="1");opt=torch.optim.Adam(cap.parameters(),lr=.002,weight_decay=1e-4)
  count=np.bincount([r['label_index'] for r in representation],minlength=len(classes));lossfn=torch.nn.CrossEntropyLoss(weight=torch.tensor(len(representation)/(len(classes)*count),dtype=torch.float32))
  loader=DataLoader(Images(representation),batch_size=24,shuffle=True)
  losses=[]
  for epoch in range(20):
   cap.train();total=0
   for _,x,y in loader:
    opt.zero_grad();loss=lossfn(cap(x),y);loss.backward();opt.step();total+=loss.item()*len(y)
   losses.append(total/len(representation));print(task,'capsule epoch',epoch+1,'loss',losses[-1],flush=True)
  cap.eval();torch.save(cap.state_dict(),ROOT/'models'/f'{task}_capsule.pth')
  # Fixed learned representations never trained on stacking or evaluation samples.
  allfeatures=[]
  with torch.inference_mode():
   for i,(x,c,y) in enumerate(DataLoader(Images(rows),batch_size=12,shuffle=False)):
    allfeatures.append(torch.cat([torch.nn.functional.normalize(swin(x),dim=1),torch.nn.functional.normalize(cap(c,features=True),dim=1)],dim=1).numpy())
    if i%10==0:print(task,'hybrid features',min((i+1)*12,len(rows)),'/',len(rows),flush=True)
  features=np.concatenate(allfeatures);stackids={r['group_id'] for r in stackrows};indices={s:np.array([i for i,r in enumerate(rows) if (r['group_id'] in stackids if s=='stack' else r['assigned_split']==s)]) for s in ['stack','valid','test']}
  xx={s:features[ii] for s,ii in indices.items()};yy={s:np.array([rows[i]['label_index'] for i in ii]) for s,ii in indices.items()}
  k=len(classes);folds=min(3,int(np.bincount(yy['stack'],minlength=k).min()));assert folds>=2
  cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=42);oof=np.zeros((len(xx['stack']),3*k));foldrecords=[]
  for fold,(tr,va) in enumerate(cv.split(xx['stack'],yy['stack'])):
   for j,(name,model) in enumerate(factory().items()):
    model.fit(xx['stack'][tr],yy['stack'][tr]);oof[va,j*k:(j+1)*k]=model.predict_proba(xx['stack'][va])
   foldrecords.append({'fold':fold,'fit_groups':[rows[indices['stack'][i]]['group_id'] for i in tr],'oof_groups':[rows[indices['stack'][i]]['group_id'] for i in va]})
  meta=LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42).fit(oof,yy['stack'])
  base=factory()
  for model in base.values():model.fit(xx['stack'],yy['stack'])
  results={}
  for split in ['valid','test']:
   probabilities=np.concatenate([model.predict_proba(xx[split]) for model in base.values()],axis=1);p=meta.predict(probabilities)
   results[split]=metric(yy[split],p,k)
   results[split]['predictions']=[{'file':rows[i]['member'],'group_id':rows[i]['group_id'],'source_label':classes[int(y)],'prediction':classes[int(pred)]} for i,y,pred in zip(indices[split],yy[split],p)]
   results[split]['base_models']={name:metric(yy[split],m.predict(xx[split]),k) for name,m in base.items()}
  joblib.dump({'base':base,'meta':meta,'classes':classes,'task':task},ROOT/'models'/f'{task}_hybrid.joblib')
  save(f'{task}_hybrid_metrics.json',dict(results,classes=classes,capsule_losses=losses,representation_groups=len(representation),stacking_groups=len(stackrows),folds=folds,feature_dim=features.shape[1],label_status='unverified source-folder labels',architecture='frozen two-scale Swin-T + trained routing capsule encoder; normalized concatenation; SVM/RF/LightGBM OOF logistic stacking'))
  save(f'{task}_split_proof.json',{'representation_groups':[r['group_id'] for r in representation],'folds':foldrecords,'all_records':rows})
  print(task,'COMPLETE',results['test']['accuracy'],results['test']['macro_f1'],flush=True)
 save('hybrid_run.json',{'seed':42,'seconds':time.time()-start,'clinical_validation':False,'swin_frozen':True,'capsule_epochs':20,'representation_stack_disjoint':True})
