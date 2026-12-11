"""RRDB inference for official Real-ESRGAN x4plus weights (ESRGAN family).
Architecture follows BasicSR RRDBNet; model attribution retained in THIRD_PARTY_MODELS.
"""
import torch
from torch import nn
import numpy as np
from PIL import Image
class DenseBlock(nn.Module):
 def __init__(self):
  super().__init__()
  for i in range(1,6):setattr(self,'conv'+str(i),nn.Conv2d(64+(i-1)*32,32 if i<5 else 64,3,1,1))
 def forward(self,x):
  features=[x]
  for i in range(1,5):features.append(torch.nn.functional.leaky_relu(getattr(self,'conv'+str(i))(torch.cat(features,1)),.2))
  return x+.2*self.conv5(torch.cat(features,1))
class RRDB(nn.Module):
 def __init__(self):
  super().__init__();self.rdb1=DenseBlock();self.rdb2=DenseBlock();self.rdb3=DenseBlock()
 def forward(self,x):return x+.2*self.rdb3(self.rdb2(self.rdb1(x)))
class RRDBNet(nn.Module):
 def __init__(self):
  super().__init__();self.conv_first=nn.Conv2d(3,64,3,1,1);self.body=nn.Sequential(*[RRDB() for _ in range(23)])
  for name in ['conv_body','conv_up1','conv_up2','conv_hr']:setattr(self,name,nn.Conv2d(64,64,3,1,1))
  self.conv_last=nn.Conv2d(64,3,3,1,1)
 def forward(self,x):
  f=self.conv_first(x);f=f+self.conv_body(self.body(f))
  for layer in [self.conv_up1,self.conv_up2]:f=torch.nn.functional.leaky_relu(layer(torch.nn.functional.interpolate(f,scale_factor=2,mode='nearest')),.2)
  return self.conv_last(torch.nn.functional.leaky_relu(self.conv_hr(f),.2))
class Enhancer:
 def __init__(self,path):
  self.model=RRDBNet();state=torch.load(path,map_location='cpu',weights_only=True);self.model.load_state_dict(state.get('params_ema',state.get('params',state)));self.model.eval()
 def enhance(self,im):
  # Bound computation on the public CPU service; explicit limit exposed in API.
  im=im.convert('RGB');im.thumbnail((192,192))
  x=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float().unsqueeze(0)/255
  with torch.inference_mode():y=self.model(x).clamp(0,1)[0].permute(1,2,0).numpy()
  return Image.fromarray((y*255).round().astype('uint8'))
