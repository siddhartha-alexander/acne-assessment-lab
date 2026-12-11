ACNE ASSESSMENT LAB
Engineering project - trained hybrid research prototype

START HERE
The computational pipeline is implemented and tested locally. Public deployment
is pending account authorization. Clinical scoring and four individual lesion
classes cannot be verified or learned from the supplied labels.

Run the free-hosting interface locally:
  python -m streamlit run streamlit_app.py
Run the custom HTML/FastAPI interface:
  python -m uvicorn server:app --app-dir src --host 127.0.0.1 --port 8767
Open http://127.0.0.1:8767 for the FastAPI interface.

SETUP
Python 3.12. Create a virtual environment on a new machine, then:
  python -m pip install -r requirements.txt
  python src/fetch_pretrained.py
The pretrained fetcher verifies SHA-256 hashes. Trained project checkpoints are
already included. The Streamlit entry point fetches missing public weights on
its first analysis request. No API key is needed for model inference.
Only load joblib files from this trusted project bundle.

FILES
src/hybrid_models.py     Swin-T and dynamic-routing capsule encoders
src/train_hybrid.py      Hybrid feature, base classifier and OOF stacking training
src/density_model.py     Generic spot-density estimator
src/train_density.py     Density training and held-out evaluation
src/face_analysis.py     MediaPipe landmarks and BiSeNet face parsing
src/enhancement.py       RRDB Real-ESRGAN inference
src/pipeline.py          Shared application inference pipeline
src/server.py            FastAPI endpoints and custom frontend serving
streamlit_app.py         Alternative frontend for free Streamlit hosting
src/verify_training.py   Recomputes metrics and checks split/OOF separation
results/                 Measured results and verification records
models/                  Trained checkpoints and pretrained weights
pretrained_manifest.json Official source URLs and model checksums
Project_Implementation_Report.pdf  Methods, actual results and limitations

PIPELINE
1. Read JPG/PNG; correct EXIF orientation; preserve RGB; check quality.
2. Optionally display Real-ESRGAN x4plus enhancement. Classifier predictions stay
   on the original image until enhancement benefit is demonstrated by ablation.
   This is an ESRGAN-family variant. Input is bounded to 192x192 for CPU runtime.
3. Branch A: MediaPipe landmarks, BiSeNet face parsing and approximate regions.
4. Branch B: frozen pretrained Swin-T at 224 and 112 pixels; trained Capsule
   Network with three dynamic-routing iterations and 128-dimensional output.
5. Normalize and concatenate features into a 1664-dimensional representation.
6. SVM, Random Forest and LightGBM produce base predictions.
7. Logistic meta-classifier learns from out-of-fold base probabilities.
8. Check clinical evidence availability. No verified GAGS score is produced.
9. Display source severity/type classes, density/count estimate and optional
   4x4 occlusion attribution of the complete stacked classifier.

TRAINING DESIGN
Fixed seed 42. Strict source/exact/perceptual groups remain in one split.
One representative per classification group is used. Sixty percent of training
classification groups train the capsule encoder; the remaining forty percent
train the base classifiers and meta-classifier. These sets are disjoint.
Swin weights remain frozen. The capsule encoder is frozen during stacking.
Each OOF fold fits its own standardized SVM, RF and LightGBM. The meta-classifier
receives predictions from base models that did not fit those OOF samples.
Validation/test groups fit neither representation learning nor stacking.
Twenty capsule epochs and three OOF folds were used. Training was CPU-only.

ACTUAL HELD-OUT RESULTS
Severity source classes: 37.7% accuracy, macro F1 0.446, 61 test images.
Type source classes: 66.7% accuracy, macro F1 0.573, 15 test images.
Density count MAE: 8.25 annotated spots, 65 test images.
The type capsule loss stayed nearly flat. Its useful learned contribution is
not established. The hybrid underperformed the earlier ResNet baseline in these
runs. Do not claim the added complexity improved performance. Different training
protocols also prevent attributing the difference to architecture alone.
All per-class metrics, confusion matrices and predictions are in results/.

REPRODUCE DATA AND TRAINING
Keep the original three nested input ZIPs. Reconstruct the fixed strict data:
  python src/materialize_strict_data.py --input-dir INPUT_ZIP_FOLDER --out strict_data
This verifies original archive/image hashes and reconstructs classification
images plus COCO detection annotations. Data is not included in the public
source repository. Then set DATA_ROOT to the absolute strict_data folder and
run python src/train_hybrid.py. Set DETECTION_DATA_ROOT to the absolute
strict_data/data/detection folder and run python src/train_density.py.
PowerShell example:
  $env:DATA_ROOT = (Resolve-Path strict_data).Path
  python src/train_hybrid.py
Training writes models/results in this project; copy the project first if you
want to retain the included experiment unchanged.
  python src/verify_training.py

INPUT/OUTPUT API
GET /health               Required-checkpoint availability
GET /api/results          Recorded hybrid evaluation
POST /api/analyze         multipart image, enhance boolean, explain boolean
Maximum upload: 10 MB; maximum pixel count: 20 million. Inference requests are
serialized. A concurrent FastAPI request receives 429 rather than overlapping
large model computations. The app does not persist uploaded images.
JSON source-class scores are uncalibrated; they are not clinical confidence.
No-face images produce an explicit unavailable region summary.

DEPLOYMENT OPTIONS
Preferred free option: Streamlit Community Cloud, backed by GitHub. Push the
source, trained small checkpoints, pretrained_manifest.json and requirements;
exclude the large official pretrained weights using .gitignore. Select
streamlit_app.py and Python 3.12 in the Community Cloud deployment form. Test
memory use and inference on the live host before sharing its URL. Free resource
limits and cold starts can affect availability; no public URL is verified yet.

Optional Render deployment: Dockerfile and render.yaml are included. The Linux
Docker build is not verified locally because Docker is unavailable here. A
Render source repository/account connection is required. No paid service is
selected or authorized. The local server measured about 1 GB resident memory
and 2.2 GB private memory; the 512 MB free tier is insufficient for this stack.
For Docker: docker build -t acne-assessment-lab .
            docker run --rm -p 10000:10000 acne-assessment-lab

TESTS COMPLETED
Capsule forward/backward; Swin weights SHA-256 and strict load; full trained
model loading; facial parsing; 478-landmark positive example; no-face handling;
RRDB upscaling; integrated inference; invalid-file HTTP rejection; optional
ESRGAN HTTP workflow; browser upload, attribution view and JSON download;
Streamlit startup and experiment navigation; metric recomputation; OOF/group
separation; dataset reconstruction with hashes. Remaining: Linux cloud build,
patient/clinical label validation. Live cloud functionality was verified on 11 December 2026.

DATA AND CLINICAL LIMITS
Supplied type labels are image-level comedonica/conglobata/papulopustulosa, not
separate comedone/papule/pustule/nodule annotations. IGA folders are not verified
clinical grades. Detection labels fore and acne lack a documented definition.
The density model targets generic supplied spot boxes, including their annotation
uncertainty. A BiSeNet skin mask is not acne segmentation. Approximate regions
are not clinically validated facial delineations. Patient IDs, acne masks and
full clinical GAGS observations were not supplied. Clinical score/category are
returned as unavailable; this is deliberate and not a placeholder prediction.
Similarity grouping can join different images and reduce the usable dataset.
Undetected near duplicates and patient overlap can remain despite group checks.

SOURCE ATTRIBUTION
Torchvision Swin-T: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.swin_t.html
MediaPipe: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
BiSeNet face parsing: https://github.com/yakhyo/face-parsing
Real-ESRGAN / BasicSR RRDB: https://github.com/xinntao/Real-ESRGAN
Possible original ACNE04: https://github.com/xpwu95/LDL
Roboflow: acne-severity/acne-detection-yolo; taschenbier/acne-type-classification;
taschenbier/acne-severity-classification (v3).
Preserve upstream attribution and academic/non-commercial model/data terms.
The original ACNE04 source specifies academic use. A Roboflow CC BY label does
not independently establish upstream rights. No general clinical-use claim is made.

PUBLIC DEPLOYMENT
https://acne-assessment-lab.streamlit.app/
Free Streamlit Community Cloud, Python 3.12 CPU. Verified default inference, optional enhancement and attribution, JSON export, experiment/method/data pages, missing-grade rejection and manual GAGS score 44. Synthetic-image smoke timings: default 1.85 seconds after loading, optional features 14.87 seconds. First requests download verified pretrained weights and can take longer. Free instances may sleep. These functional checks do not validate diagnosis or clinical accuracy.

MANUAL WORKSHEET
All six region grades must be explicitly observed. Missing observations are rejected. No image prediction is converted to GAGS. Source: Kaya et al., Turk J Med Sci 2022;52:477-483, p478, DOI 10.3906/sag-2011-304. Faculty protocol approval is pending.

MODEL SELECTION
Both tasks retain v1 by validation macro F1. The normalized-head v2 run did not improve validation. Both experiments are retained. Previously viewed test results are exploratory.
