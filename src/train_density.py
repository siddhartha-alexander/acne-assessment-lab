import json,collections,random,time,os
from pathlib import Path
import numpy as np,torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import functional as TF
from density_model import DensityNet
ROOT=Path(__file__).resolve().parents[1];DATA=Path(os.environ.get('DETECTION_DATA_ROOT',str(ROOT.parents[1]/'work/similarity_trial/data/detection')))
class Spots(Dataset):
 def __init__(self,split):
  self.split=split;j=json.loads((DATA/split/'_annotations.coco.json').read_text());self.images=j['images'];self.anns=collections.defaultdict(list)
  for a in j['annotations']:self.anns[a['image_id']].append(a)
 def __len__(self):return len(self.images)
 def __getitem__(self,i):
  r=self.images[i];im=Image.open(DATA/self.split/'images'/r['file_name']).convert('RGB').resize((128,128));target=np.zeros((32,32),dtype=np.float32)
  yy,xx=np.mgrid[:32,:32]
  for a in self.anns[r['id']]:
   x,y,w,h=a['bbox'];cx=(x+w/2)/r['width']*32;cy=(y+h/2)/r['height']*32;g=np.exp(-((xx-cx)**2+(yy-cy)**2)/2);target+=g/g.sum()
  return TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225]),torch.from_numpy(target)[None],r['file_name']
if __name__=='__main__':
 torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
 model=DensityNet();opt=torch.optim.Adam(model.parameters(),lr=.001);best=float('inf');history=[]
 loaders={s:DataLoader(Spots(s),batch_size=16,shuffle=s=='train') for s in ['train','valid','test']}
 for epoch in range(30):
  model.train();losses=[]
  for x,y,_ in loaders['train']:
   opt.zero_grad();p=model(x);loss=((p-y)**2).mean()*1000+torch.nn.functional.smooth_l1_loss(p.sum((1,2,3)),y.sum((1,2,3)))*.1;loss.backward();opt.step();losses.append(float(loss))
  model.eval();errors=[]
  with torch.inference_mode():
   for x,y,_ in loaders['valid']:errors.extend((model(x).sum((1,2,3))-y.sum((1,2,3))).abs().tolist())
  mae=float(np.mean(errors));history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'validation_mae':mae})
  if mae<best:best=mae;torch.save(model.state_dict(),ROOT/'models/density.pth')
  print('density',epoch+1,'validation MAE',mae,flush=True)
 model.load_state_dict(torch.load(ROOT/'models/density.pth',weights_only=True));model.eval();predictions=[]
 with torch.inference_mode():
  for x,y,names in loaders['test']:
   p=model(x).sum((1,2,3));truth=y.sum((1,2,3));predictions.extend({'file':n,'annotated_count':float(t),'estimated_count':float(v)} for n,t,v in zip(names,truth,p))
 result={'test_mae':float(np.mean([abs(p['annotated_count']-p['estimated_count']) for p in predictions])),'test_images':len(predictions),'history':history,'predictions':predictions,'scope':'generic annotated spot density; lesion subtypes and clinical validity unverified'}
 (ROOT/'results/density_metrics.json').write_text(json.dumps(result,indent=2));print('DENSITY COMPLETE',result['test_mae'],flush=True)
