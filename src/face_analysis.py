"""Face geometry and semantic parsing. Neither model detects acne lesions."""
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import onnxruntime as ort
from pathlib import Path
class FaceAnalysis:
 def __init__(self,model_dir):
  self.root=Path(model_dir);options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1;self.parser=ort.InferenceSession(str(self.root/'bisenet_face.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
  self.landmarker=None
 def parse(self,im):
  rgb=im.convert('RGB');x=np.asarray(rgb.resize((512,512)),dtype=np.float32)/255
  x=((x-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype('float32')
  outputs=self.parser.run(None,{self.parser.get_inputs()[0].name:x});a=outputs[0]
  labels=a.argmax(1)[0] if a.ndim==4 else np.squeeze(a)
  mask=np.asarray(Image.fromarray(labels.astype('uint8')).resize(rgb.size,Image.Resampling.NEAREST))
  skin=np.isin(mask,[1,10]);overlay=np.asarray(rgb).copy();overlay[skin]=(overlay[skin]*.65+np.array([45,140,160])*.35).astype('uint8')
  return skin,Image.fromarray(overlay)
 def landmarks(self,im):
  import mediapipe as mp
  if self.landmarker is None:
   options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(self.root/'face_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1)
   self.landmarker=mp.tasks.vision.FaceLandmarker.create_from_options(options)
  result=self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.asarray(im.convert('RGB'))))
  canvas=im.convert('RGB').copy();draw=ImageDraw.Draw(canvas);points=[]
  if result.face_landmarks:
   for p in result.face_landmarks[0]:
    x,y=int(p.x*im.width),int(p.y*im.height);points.append([x,y]);draw.ellipse((x-1,y-1,x+1,y+1),fill='#49c9af')
  return points,canvas
