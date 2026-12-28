"""Free-hosting entry point; uses exactly the trained hybrid inference pipeline."""
import sys,json,base64,io,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
local=ROOT.parents[1]/'work/ml_vendor'
if local.exists():sys.path.insert(0,str(local))
import streamlit as st
from release_info import load_release
release=load_release(ROOT)
from PIL import Image,ImageOps,UnidentifiedImageError
st.set_page_config(page_title='Acne Assessment Lab',page_icon='🔬',layout='wide')
st.markdown('''<style>.stApp{background:#f4f6f8}h1,h2,h3{color:#203c58}div.stButton>button[kind="primary"]{background:#285b87;border-color:#285b87}.block-container{max-width:1150px;padding-top:2rem}footer{visibility:hidden}</style>''',unsafe_allow_html=True)
st.title('Acne Assessment Lab')
st.caption('ECE · Final-year engineering project | Hybrid image analysis')
st.sidebar.caption('Model release: '+release['id']+' | '+release['fingerprint'])
if st.session_state.get('active_release')!=release['fingerprint']:
 st.session_state.pop('analysis_result',None);st.session_state['active_release']=release['fingerprint']
page=st.sidebar.radio('Project workspace',['Image analysis','Method & pipeline','Experiments','Dataset notes'])
@st.cache_resource
def engine(release_key):
 from fetch_pretrained import fetch_weights
 fetch_weights(['swin_t.pth','bisenet_face.onnx','face_landmarker.task'])
 from pipeline import Pipeline
 return Pipeline()
@st.cache_resource
def analysis_lock():return threading.Lock()
def clear_analysis():st.session_state.pop('analysis_result',None)
if page=='Image analysis':
 st.subheader('Assess a facial image')
 st.info('Academic use only. Source-dataset labels are not clinically validated grades.')
 left,right=st.columns([1.1,1])
 with left:
  upload=st.file_uploader('Input photograph',type=['jpg','jpeg','png'],max_upload_size=10,on_change=clear_analysis)
  st.caption('Images are processed in memory; this application does not save uploads.')
 with right:
  explain=st.checkbox('Include occlusion attribution',value=False,help='Explains changes in the complete hybrid classifier; takes longer on a CPU.')
  enhance=st.checkbox('Compare Real-ESRGAN enhancement',value=False,help='Experimental preview; predictions use the original image.')
  run=st.button('Run analysis',type='primary',disabled=upload is None)
 if run:
  clear_analysis()
  try:
   with Image.open(io.BytesIO(upload.getvalue())) as raw:
    if raw.width*raw.height>20000000:raise ValueError('Choose an image below 20 megapixels.')
    im=ImageOps.exif_transpose(raw).convert('RGB')
   lock=analysis_lock()
   if not lock.acquire(blocking=False):st.warning('Another analysis is running. Try again shortly.')
   else:
    try:
     with st.spinner('Running the hybrid pipeline. The first request also loads the models.'):
      st.session_state['analysis_result']=engine(release['fingerprint']).analyze(im,enhance,explain)
    finally:lock.release()
  except UnidentifiedImageError:st.error('This file is not a readable image. Upload a valid JPG or PNG photograph.')
  except Exception as exc:st.error('Analysis failed: '+str(exc))
 if 'analysis_result' in st.session_state:
  r=st.session_state['analysis_result'];a,b,c=st.columns(3)
  a.metric('Source severity class',r['severity_source_class']['label']);b.metric('Source acne-type class',r['acne_type_source_class']['label'].replace('acne-',''));c.metric('Estimated annotated spots',r['estimated_annotated_spot_count'])
  st.caption('Release '+r.get('model_release','legacy')+' | '+r.get('checkpoint_fingerprint','')+' | Whole-image source classes and experimental spot density; not a clinical grade.')
  for message in r['messages']:st.warning(message)
  names={'original':'Original','skin_mask':'Facial skin','landmarks':'Landmarks','density':'Spot density','attribution':'Attribution','enhancement_comparison':'Enhancement comparison'}
  tabs=st.tabs([names[k] for k in r['images']])
  for t,(key,value) in zip(tabs,r['images'].items()):
   with t:st.image(Image.open(io.BytesIO(base64.b64decode(value.split(',',1)[1]))),width=450)
  st.caption('Skin masks and attribution maps are not lesion masks. Enhancement can synthesize details.')
  st.subheader('Clinical assessment')
  st.write(r['clinical_status'])
  if r['regions']:st.dataframe([dict(region=n,**data) for n,data in r['regions'].items()],hide_index=True)
  export={k:v for k,v in r.items() if k!='images'}
  st.download_button('Download analysis JSON',json.dumps(export,indent=2),'acne-analysis.json','application/json')
  with st.expander('Pipeline execution'):st.write(r['pipeline']);st.write('Runtime:',r['seconds'],'seconds')
elif page=='Method & pipeline':
 st.subheader('Project pipeline')
 st.write('RGB preprocessing → optional Real-ESRGAN comparison → parallel facial analysis and hybrid feature extraction → normalized fusion → SVM / Random Forest / LightGBM → out-of-fold logistic stacking → clinical-evidence availability check → visual explanation.')
 a,b=st.columns(2)
 a.markdown('### Facial analysis\nMediaPipe landmarks, BiSeNet semantic face parsing and approximate skin-region summaries.')
 b.markdown('### Hybrid representation\nFrozen Swin-T features at two scales and a supervised dynamic-routing Capsule Network.')
 st.write('Capsule representation learning and stacking use disjoint training groups. Validation and test groups do not fit either stage.')
 st.info('Clinical scoring and four individual lesion classes remain unsupported by the supplied annotations. No scores or labels are fabricated.')
elif page=='Experiments':
 st.subheader('Recorded experiments')
 st.caption('Accuracy-focused hybrid r4. Source-label classification; test sets have been reused and remain exploratory.')
 comparison=ROOT/'results/release_comparison.json'
 if comparison.exists():st.dataframe(json.loads(comparison.read_text()),hide_index=True)
 st.caption('Exploratory test results: these test sets were previously examined. Model settings were selected on training folds and validation. The final criterion prioritizes validation accuracy with a macro-F1 floor; all earlier runs are retained.')
 for task in ['severity','type']:
  m=json.loads((ROOT/'results'/f'{task}_hybrid_metrics.json').read_text());st.markdown('### '+task.capitalize());a,b,c=st.columns(3);a.metric('Test accuracy',f"{m['test']['accuracy']:.1%}");b.metric('Macro F1',f"{m['test']['macro_f1']:.3f}");c.metric('Test images',len(m['test']['predictions']));st.dataframe([{**{'source_label':name},**dict(zip(m['classes'],values))} for name,values in zip(m['classes'],m['test']['confusion_matrix'])],hide_index=True)
 st.warning('Accuracy rose to 32/61 severity images and 13/15 type images. Severity macro F1 fell from 0.446 to 0.412, so the accuracy gain is uneven across classes. Small, reused test sets and unverified clinical labels limit conclusions.')
else:
 st.subheader('Dataset notes')
 st.write('Supplied exports: 1,197 detection images, 754 acne-type files and 6,451 severity files. Classification files include augmentation variants.')
 st.write('Source, exact-image and conservative similarity groups were kept together. Conflicting classification groups were excluded. Patient independence is unverified.')
 st.write('Type classes: comedonica, conglobata and papulopustulosa. These do not establish four individual lesion types. IGA folder labels and fore/acne box meanings need original clinical documentation.')
 st.caption('Model sources: torchvision Swin-T; Google MediaPipe; Yakhyo BiSeNet face parsing; Xinntao Real-ESRGAN. Dataset exports: Roboflow. See the project report and attribution file.')

# Separate worksheet; no source-class prediction is converted into a clinical grade.
with st.sidebar.expander('Manual GAGS research worksheet'):
 st.caption('Enter observed grades for all six regions. Nothing is inferred from the photograph. Faculty protocol approval remains pending.')
 from clinical_scoring import FACTORS,calculate_gags
 options=[None,0,1,2,3,4]
 grade_names={None:'Not assessed',0:'No lesions',1:'Comedones',2:'Papules',3:'Pustules',4:'Nodules'}
 grades={name:st.selectbox(name.replace('_',' ').title(),options,format_func=lambda v:grade_names[v],key='gags_'+name) for name in FACTORS}
 if st.button('Calculate manual worksheet'):
  try:
   worksheet=calculate_gags(grades);st.write('Manual GAGS score:',worksheet['score']);st.write('Literature category:',worksheet['category']);st.dataframe([dict(region=n,**v) for n,v in worksheet['regional_contributions'].items()],hide_index=True);st.caption(worksheet['note']);st.link_button('Published scoring reference',worksheet['reference'])
  except ValueError as exc:st.warning(str(exc))
