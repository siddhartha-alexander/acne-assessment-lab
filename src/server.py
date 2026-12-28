import sys,os,io,json,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
# Local development dependencies; production uses pinned requirements.
local=ROOT.parents[1]/'work/ml_vendor'
if local.exists():sys.path.insert(0,str(local))
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image,UnidentifiedImageError
from pipeline import Pipeline
app=FastAPI(title='Acne Assessment Lab',version='1.0')
engine=None;lock=threading.Lock()
def get_engine():
 global engine
 if engine is None:engine=Pipeline()
 return engine
@app.get('/health')
def health():
 required=['swin_t.pth','severity_capsule.pth','type_capsule.pth','severity_hybrid.joblib','type_hybrid.joblib','density.pth','bisenet_face.onnx','face_landmarker.task']
 missing=[p for p in required if not (ROOT/'models'/p).exists()]
 from release_info import load_release
 release=load_release(ROOT)
 return {'model_release':release['id'],'fingerprint':release['fingerprint'],'status':'ready' if not missing else 'models_pending','missing':missing,'clinical_validation':False}
@app.get('/')
def home():return FileResponse(ROOT/'web/index.html')
@app.get('/api/results')
def results():
 return {task:json.loads((ROOT/'results'/f'{task}_hybrid_metrics.json').read_text()) for task in ['severity','type'] if (ROOT/'results'/f'{task}_hybrid_metrics.json').exists()}
@app.post('/api/analyze')
def analyze(image:UploadFile=File(...),enhance:bool=Form(False),explain:bool=Form(False)):
 data=image.file.read(10*1024*1024+1)
 if len(data)>10*1024*1024:raise HTTPException(413,'Choose an image smaller than 10 MB.')
 try:
  im=Image.open(io.BytesIO(data))
  if im.width*im.height>20000000:raise HTTPException(413,'Image exceeds 20 megapixels.')
  im.verify();im=Image.open(io.BytesIO(data));im.load()
 except (UnidentifiedImageError,OSError):raise HTTPException(400,'Unable to read this image. Use JPG or PNG.')
 if not lock.acquire(blocking=False):raise HTTPException(429,'An analysis is running. Please try again shortly.')
 try:return get_engine().analyze(im,enhance,explain)
 finally:lock.release()
@app.post('/api/clinical-score')
def clinical_score(payload:dict):
 from clinical_scoring import calculate_gags
 try:return calculate_gags(payload.get('grades'))
 except ValueError as exc:raise HTTPException(422,str(exc))
app.mount('/assets',StaticFiles(directory=ROOT/'web'),name='assets')
