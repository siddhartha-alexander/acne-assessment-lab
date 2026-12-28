"""Single inference pipeline for the academic research application."""
import io,base64,json,time,sys,threading
from pathlib import Path
import numpy as np,torch,joblib
from PIL import Image,ImageOps
from hybrid_models import CapsuleEncoder,MultiScaleSwin
from face_analysis import FaceAnalysis
from density_model import DensityNet
from release_info import load_release
ROOT=Path(__file__).resolve().parents[1]
def tensor(im,size):
 from torchvision.transforms import functional as TF
 im=ImageOps.pad(im.convert('RGB'),(size,size),color='black')
 return TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
def encode(im):
 b=io.BytesIO();im.save(b,format='PNG');return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
class Pipeline:
 def __init__(self):
  self.release=load_release(ROOT,verify=True);torch.set_num_threads(2);self.lock=threading.Lock();self.swin=MultiScaleSwin(ROOT/'models/swin_t.pth').eval();self.heads={};self.caps={}
  for task in ['severity','type']:
   head=joblib.load(ROOT/'models'/f'{task}_hybrid.joblib');self.heads[task]=head;cap=CapsuleEncoder(len(head['classes']));cap.load_state_dict(torch.load(ROOT/'models'/f'{task}_capsule.pth',weights_only=True));self.caps[task]=cap.eval()
  self.faces=FaceAnalysis(ROOT/'models');self.density=DensityNet();self.density.load_state_dict(torch.load(ROOT/'models/density.pth',weights_only=True));self.density.eval();self.enhancer=None
 def features(self,im,task):
  with torch.inference_mode():return torch.cat([torch.nn.functional.normalize(self.swin(tensor(im,224)[None]),dim=1),torch.nn.functional.normalize(self.caps[task](tensor(im,96)[None],features=True),dim=1)],1).numpy()
 def classify(self,im,task):
  f=self.features(im,task);h=self.heads[task];base=np.concatenate([m.predict_proba(f) for m in h['base'].values()],axis=1);p=h['meta'].predict_proba(base)[0];idx=int(p.argmax())
  return {'model_version':h.get('model_version','hybrid-v1'),'label':h['classes'][idx],'model_scores':{c:float(v) for c,v in zip(h['classes'],p)},'score_note':'Uncalibrated model scores, not clinical confidence'}
 def analyze(self,im,enhance=False,attribution=False):
  started=time.time();im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((1024,1024));original=im.copy();messages=[]
  gray=np.asarray(im.convert('L'),dtype=float);quality={'width':im.width,'height':im.height,'brightness':float(gray.mean()),'contrast_std':float(gray.std())}
  if min(im.size)<224:messages.append('Low resolution: small lesions may be poorly represented.')
  if gray.mean()<45 or gray.mean()>220:messages.append('Extreme image brightness; interpret results cautiously.')
  if enhance:
   from fetch_pretrained import fetch_weights
   fetch_weights(['realesrgan_x4plus.pth'])
   from enhancement import Enhancer
   if self.enhancer is None:self.enhancer=Enhancer(ROOT/'models/realesrgan_x4plus.pth')
   im=self.enhancer.enhance(im.copy());messages.append('Real-ESRGAN enhancement is experimental and can synthesize details; classification is reported on the original image to preserve the evaluated protocol.')
  # Enhancement is displayed as a comparison, never silently changes trained inference.
  skin,parsed=self.faces.parse(original);points,mesh=self.faces.landmarks(original)
  if not points:messages.append('No reliable face landmarks found; regional clinical assessment unavailable.')
  severity=self.classify(original,'severity');kind=self.classify(original,'type')
  with torch.inference_mode():density=self.density(tensor(original.resize((128,128)),128)[None])[0,0].numpy()
  count=float(density.sum());heat=density/max(float(density.max()),1e-8);heat=np.asarray(Image.fromarray(heat.astype('float32'),mode='F').resize(original.size,Image.Resampling.BILINEAR));rgb=np.asarray(original,dtype=float);tint=np.zeros_like(rgb);tint[:,:,0]=255;tint[:,:,1]=100;alpha=.5*heat[:,:,None];overlay=Image.fromarray(np.clip(rgb*(1-alpha)+tint*alpha,0,255).astype('uint8'))
  regions=None
  if points:
   centres={'forehead':points[10],'nose':points[1],'chin':points[152],'right_cheek':points[234],'left_cheek':points[454]};yy,xx=np.mgrid[:original.height,:original.width];names=list(centres);dist=np.stack([(xx-centres[n][0])**2+(yy-centres[n][1])**2 for n in names]);assignment=dist.argmin(0)
   regions={n:{'visible_skin_pixels':int(((assignment==i)&skin).sum())} for i,n in enumerate(names)}
  result={'model_release':self.release['id'],'checkpoint_fingerprint':self.release['fingerprint'],'severity_source_class':severity,'acne_type_source_class':kind,'estimated_annotated_spot_count':round(count,1),'count_note':'Exploratory density estimate of generic annotated spots; not lesion-type counts','clinical_score':None,'clinical_category':None,'clinical_status':'Not inferable from supplied annotations; IGA source class is not verified GAGS','landmark_count':len(points),'regions':regions,'region_note':'Approximate nearest-landmark skin regions; no lesion-grade evidence','quality':quality,'messages':messages,'images':{'original':encode(original),'skin_mask':encode(parsed),'landmarks':encode(mesh),'density':encode(overlay)},'pipeline':['RGB preprocessing','ESRGAN comparison' if enhance else 'ESRGAN bypassed','MediaPipe landmarks','BiSeNet face parsing','two-scale Swin-T + trained Capsule Network','normalized feature fusion','SVM / Random Forest / LightGBM','OOF logistic stacking','clinical evidence availability check','density visualization'], 'clinical_validation':False}
  if enhance:result['images']['enhancement_comparison']=encode(im)
  if attribution:
   # Local occlusion attribution of the full hybrid stack, not deep-only Grad-CAM.
   base=severity['label'];idx=self.heads['severity']['classes'].index(base);score=severity['model_scores'][base];drops=[]
   for y in range(4):
    for x in range(4):
     occluded=original.copy();from PIL import ImageDraw
     ImageDraw.Draw(occluded).rectangle((x*original.width//4,y*original.height//4,(x+1)*original.width//4,(y+1)*original.height//4),fill=(124,116,104));drops.append(score-self.classify(occluded,'severity')['model_scores'][base])
   a=np.maximum(np.array(drops).reshape(4,4),0);a=a/max(a.max(),1e-8);a=np.asarray(Image.fromarray(a.astype('float32'),mode='F').resize(original.size,Image.Resampling.BILINEAR))[:,:,None]*.55;result['images']['attribution']=encode(Image.fromarray(np.clip(rgb*(1-a)+tint*a,0,255).astype('uint8')));result['attribution_note']='4x4 occlusion of full hybrid classifier. Attribution is not a lesion mask or clinical proof.'
  result['seconds']=round(time.time()-started,2);return result
