# Acne Assessment Lab

Public application: https://acne-assessment-lab.streamlit.app/

An ECE final-year research prototype for acne image analysis using multi-scale
Swin Transformer features, a dynamic-routing Capsule Network and ensemble stacking.

The application includes facial landmarks, face parsing, an experimental spot
count/density view, optional super-resolution comparison and occlusion attribution.
It predicts the supplied dataset's image-level classes. Clinical scoring and four
individual lesion-type predictions are unsupported by the available annotations.

## Run locally

Python 3.12 is used for this project.

```sh
python -m pip install -r requirements.txt
python src/fetch_pretrained.py
python -m streamlit run streamlit_app.py
```

For the custom HTML interface:

```sh
python -m uvicorn server:app --app-dir src --host 127.0.0.1 --port 8767
```

Open `http://127.0.0.1:8767`. The trained project checkpoints are included.
Large official pretrained weights are downloaded separately with checksum checks.

## Method

RGB preprocessing feeds two branches:

- MediaPipe landmarks and BiSeNet face parsing provide approximate region information.
- Frozen Swin-T at two scales and a trained Capsule Network provide fused image features.

SVM, Random Forest and LightGBM outputs are combined by an out-of-fold logistic
meta-classifier. Representation learning and stacking use disjoint training groups.
A separate supervised density network estimates generic annotated spots.

Real-ESRGAN is an optional comparison view. Classification uses the original image
until an enhancement ablation establishes a benefit. Occlusion explains the full
stacked classifier; it is not a lesion mask or a medical explanation.

## Evaluation

Recorded metrics, predictions and split proofs are in `results/`. Small held-out
sets, unknown patient identities and unverified source labels limit conclusions.
The first hybrid experiment underperformed the earlier transfer-learning baseline.
All measured results and later validation comparisons are retained in the report.

## Deployment

`streamlit_app.py` is the free Streamlit Community Cloud entry point. Deployment
requires this repository to be accessible to the owner's Community Cloud account.
The free Linux cloud build, default inference, enhancement, attribution, JSON export, experiment navigation and manual worksheet were verified on 11 December 2026. One default synthetic-image smoke test took 1.85 seconds after model loading; both optional features took 14.87 seconds. These are functional tests, not clinical accuracy evidence. Free hosting may sleep and cold starts take longer.
The custom FastAPI service also has a Dockerfile and optional Render configuration.
No paid service is authorized by this repository.

## Documentation

- `README.txt`: setup, reproduction, API and implementation details
- `Project_Implementation_Report.pdf`: methods, measured results and limitations
- `VIVA_NOTES.txt`: technical discussion notes
- `pretrained_manifest.json`: official pretrained sources and SHA-256 hashes

## Data and model attribution

Supplied dataset exports are from the Roboflow Acne Severity and Taschenbier
projects. Possible original ACNE04 provenance is documented at
https://github.com/xpwu95/LDL. Pretrained components are from torchvision,
Google MediaPipe, Yakhyo's BiSeNet face-parsing implementation and Xinntao's
Real-ESRGAN/BasicSR work. Preserve the upstream academic/non-commercial usage
terms and attribution. This is not a clinically validated diagnostic application.


The submission ZIP contains the full local source, trained checkpoints, split manifests, proofs and both experiment runs. It excludes source photographs and externally downloaded pretrained weights; fetch_pretrained.py downloads the latter with SHA-256 checks.

The separate manual GAGS worksheet requires all six observed region grades. It does not infer clinical grades from image predictions.
