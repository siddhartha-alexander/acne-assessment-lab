"""Model-level project report. Actual measurements only."""
from pathlib import Path
import json
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Spacer,PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
ROOT=Path(__file__).resolve().parents[1];style=getSampleStyleSheet();story=[]
def p(s):return Paragraph(str(s),style['BodyText'])
def add(s):story.append(p(s));story.append(Spacer(1,8))
def title(s):story.append(Paragraph(s,style['Title']));story.append(Spacer(1,12))
def table(rows,widths):
 t=Table([[p(c) for c in r]for r in rows],colWidths=widths,repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eff5')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#ccd5df')),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]));story.append(t);story.append(Spacer(1,12))
title('Acne Assessment Lab')
add('<b>A Clinically Guided and Explainable Multi-Scale Hybrid Framework for Automated Acne Grading and Severity Assessment</b>')
add('Implementation and experimental results | 11 December 2026 | ECE final-year research prototype')
add('This delivery contains trained hybrid classifiers and an integrated web application. Clinical label validity, four individual lesion types, and automatic clinical scoring are not established by the supplied data. Public hosting is pending authenticated deployment. Streamlit Community Cloud is being prepared as the free option; no public URL is claimed in this report.')
add('<b>Implemented flow:</b> RGB preprocessing and quality checks; optional Real-ESRGAN comparison; MediaPipe landmarks and BiSeNet face parsing; two-scale Swin-T plus trained dynamic-routing Capsule Network; normalized fusion; SVM, Random Forest and LightGBM; out-of-fold logistic stacking; clinical-evidence availability check; visual attribution and generic spot-density estimation.')
add('Swin and face-analysis models use externally pretrained weights. Capsule encoders, base classifiers, meta-classifiers and the density network were fitted to supplied project data. Enhancement is not silently applied to classification: it remains an experimental comparison until an accuracy ablation supports its use.')
rows=[['Experiment','Test n','Accuracy','Macro F1']]
for task in ['severity','type']:
 m=json.loads((ROOT/'results'/f'{task}_hybrid_metrics.json').read_text());rows.append([task,len(m['test']['predictions']),f"{m['test']['accuracy']:.1%}",f"{m['test']['macro_f1']:.3f}"])
table(rows,[190,80,100,100])
add('The full hybrid underperformed the earlier ResNet feature baseline (severity: 59.0% accuracy; type: 86.7%). The more complex architecture is not demonstrated to improve this dataset. Report both experiments; do not replace these measurements with published or invented results.')
story.append(PageBreak());title('Architecture and leakage control')
table([['Module','Implementation'],['Preprocessing','RGB, EXIF correction, brightness/contrast checks, aspect-preserving 224-pixel padding and ImageNet normalization.'],['Enhancement','Official Real-ESRGAN x4plus RRDB model. CPU input limited to 192 pixels on each side; preview only. This is an ESRGAN-family variant, not a newly trained ESRGAN.'],['Facial branch','MediaPipe Face Landmarker and pretrained BiSeNet face parsing. Approximate region summaries use nearest landmark centers restricted to parsed skin. A parsing mask is not an acne mask.'],['Swin branch','Frozen ImageNet Swin-T evaluated at 224 and 112 pixels; two 768-dimensional features concatenated.'],['Capsule branch','Convolutional stem, 128 primary capsules, 8 routed output capsules of dimension 16, three routing iterations. Twenty supervised training epochs.'],['Fusion and stacking','L2-normalized Swin and capsule features concatenated into 1664 dimensions. SVM, 200-tree RF and LightGBM feed a logistic meta-classifier using stratified out-of-fold probabilities.'],['Localization and XAI','Separately supervised low-resolution density map estimates generic annotated spots. Full-stack 4x4 occlusion explains classifier score changes. This is not Grad-CAM or subtype segmentation.']],[110,360])
add('Each source/exact/perceptual group stays in one split. For classification, one representative per group is retained. Training groups are further split: 60% for capsule representation learning, 40% for base/stacking training. The capsule encoder is frozen before stacking. Scaling is fitted inside each SVM fold. The meta-classifier receives only out-of-fold base probabilities. Validation/test samples are never used to fit these stages.')
story.append(PageBreak());title('Evaluation and application checks')
for task in ['severity','type']:
 m=json.loads((ROOT/'results'/f'{task}_hybrid_metrics.json').read_text());add('<b>'+task.capitalize()+'</b>');add(f"Representation groups: {m['representation_groups']}; stacking groups: {m['stacking_groups']}; OOF folds: {m['folds']}; validation macro F1: {m['valid']['macro_f1']:.3f}.")
 rows=[['True / predicted']+m['classes']]
 rows += [[name]+list(values) for name,values in zip(m['classes'],m['test']['confusion_matrix'])]
 table(rows,[110]+[360/len(m['classes'])]*len(m['classes']))
d=json.loads((ROOT/'results/density_metrics.json').read_text());add(f"Density/count model: held-out mean absolute count error {d['test_mae']:.2f}, on {d['test_images']} images. This is experimental and does not establish reliable lesion counting.")
add('The type capsule training loss remained nearly constant. Its learned contribution is not established; ablations and further validation are needed. Small evaluation sets, source-label uncertainty and conservative grouping constrain all performance claims.')
add('Verified: model loading; positive facial-landmark example with 478 landmarks; no-face handling; BiSeNet mask inference; RRDB upscaling; integrated prediction; browser upload, attribution and JSON download; invalid-file rejection; optional-enhancement HTTP workflow; recomputed metrics; representation/stack/evaluation group separation.')
story.append(PageBreak());title('Reproduction, deployment and limits')
add('Use README.txt for exact setup, inference and reproduction commands. The container starts a FastAPI service with a same-origin HTML/CSS/JavaScript frontend. Original photographs are processed in memory. Source weights are fetched from official locations with recorded SHA-256 checksums. Trained project checkpoints and split proofs are included.')
add('<b>Hosting:</b> A Streamlit entry point using the same trained pipeline is prepared for free Community Cloud hosting through GitHub. Its startup and experiment navigation tests passed. The custom FastAPI interface and Render Docker configuration are also retained. Docker was unavailable locally; cloud build, memory and live inference remain unverified. No paid service is authorized. Public deployment is incomplete until an authenticated source repository, returned URL and live inference are verified.')
add('<b>Data limitations:</b> IGA0-IGA4 remain source-folder labels with unverified clinical provenance. The three type classes are image-level comedonica, conglobata and papulopustulosa; they do not supply separate comedone, papule, pustule and nodule supervision. Detection labels fore/acne are semantically unverified. Patient identifiers and acne masks were not supplied.')
add('<b>Clinical scoring:</b> GAGS requires region-level clinical lesion grades and chest/upper-back observations. The app checks for unavailable evidence and returns no automatic clinical score/category. It does not fabricate these from IGA or count outputs. Faculty or clinician review and additional annotations are required for the full clinical claim in the title.')
add('<b>Source attribution:</b><br/>Torchvision Swin-T: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.swin_t.html<br/>MediaPipe: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker<br/>BiSeNet: https://github.com/yakhyo/face-parsing<br/>Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN<br/>Potential ACNE04 original: https://github.com/xpwu95/LDL<br/>Supplied Roboflow exports: acne-severity/acne-detection-yolo and taschenbier acne-type-classification / acne-severity-classification.')
add('Preserve upstream model and dataset terms. This project is for academic research, not clinical diagnosis. No claim of medical validation or completion of unsupported clinical targets is made.')
def footer(c,d):
 c.setFont('Helvetica',8);c.drawString(45,25,'Acne Assessment Lab | Academic research prototype');c.drawRightString(550,25,str(d.page))
SimpleDocTemplate(str(ROOT/'Project_Implementation_Report.pdf'),pagesize=(595,842),leftMargin=55,rightMargin=70,topMargin=45,bottomMargin=45).build(story,onFirstPage=footer,onLaterPages=footer)
print('Project report created')
