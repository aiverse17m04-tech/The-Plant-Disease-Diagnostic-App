# LeafGuard: The Plant Disease Diagnostic App

An AI-powered web application that helps gardeners, farmers and plant enthusiasts identify plant health problems from a photo of a leaf and get practical next steps.

Plant diseases can devastate crops and home gardens if they are not caught early. LeafGuard connects agricultural science with everyday growers: take a picture of a troubled leaf and get a diagnosis, the three most likely alternatives, and general treatment guidance. If the model is not confident, it says so instead of guessing.

**Semester project, AI Methods course.** The full report is in `report/` (see Section X of the report for how it maps to the course criteria).

**Run it in your browser:** [Open LeafGuard_demo.ipynb in Google Colab](https://colab.research.google.com/github/aiverse17m04-tech/The-Plant-Disease-Diagnostic-App/blob/main/LeafGuard_demo.ipynb) and click Runtime → Run all (about 6–10 minutes).

## Results at a glance (test set, 855 images, 38 classes)

| Model | Accuracy | Macro-F1 | Top-3 accuracy | Healthy vs diseased |
|---|---|---|---|---|
| Baseline: colour histogram + Logistic Regression | 56.5% | 0.558 | 80.1% | 86.7% |
| Proposed: colour + texture features + SVM (RBF) | **91.0%** | **0.910** | 98.2% | 97.8% |
| Proposed + data augmentation (used in the app) | 88.0% | 0.879 | 97.4% | 97.3% |

Main finding: both models lose most of their accuracy on photos that do not look like the lab images they were trained on (dim light, a different white balance, blur). Training on augmented "field-like" copies of the images recovers much of it (for example dim light: 40% → 74%), so the app uses that model. See report Section VII.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python 00_get_data.py          # downloads 150 images per class (5,700 images, ~100 MB) from the PlantVillage GitHub repo
python 02_train_evaluate.py    # features, Baseline vs Proposed, robustness test, saves models/ and results/ (~8 min on a laptop)
python 03_make_figures.py      # builds figures/fig1 ... fig8
streamlit run app.py           # opens the app in your browser
```

Random seeds are fixed (42), so every team member gets the same images, split and numbers.

## Repository structure

| Path | Contents |
|---|---|
| `00_get_data.py` | Downloads a stratified, seeded subset of PlantVillage (raw/color) with a git sparse checkout |
| `01_explore_data.py` | First data exploration via the Hugging Face copy of PlantVillage (needs `pip install datasets`) |
| `02_train_evaluate.py` | Feature extraction, tuning, Baseline vs Proposed, ablations, robustness test, augmentation, reject option |
| `03_make_figures.py` | All report figures |
| `05_train_cnn_optional.py` | Optional MobileNetV2 transfer-learning extension (TensorFlow; run on Colab / GPU) |
| `app.py` | Streamlit web app |
| `leafguard/features.py` | Image → feature vector (shared by training and app) |
| `leafguard/predict.py` | Diagnosis, top-3, "not sure" rule, occlusion explanation |
| `leafguard/treatments.json` | Advice knowledge base for the 26 disease/pest classes (kept separate from the ML model) |
| `results/` | `metrics.json`, per-class F1, test predictions, confusion matrices |
| `figures/` | Generated PNG figures |
| `models/` | Trained models (`leafguard_svm.joblib` = app model) |

## Data

PlantVillage dataset (Hughes & Salathé, 2015): 54,305 leaf images, 14 crops, 38 crop/condition classes, photographed in a lab on plain backgrounds. We use 150 random images per class (5,700 images) split 70/15/15 into train/validation/test, stratified by class. Data is downloaded by the script and is not stored in this repository.

## Important limitations

- Trained on lab photos of single detached leaves; accuracy on real field photos will be lower (report Sections 7.2 and VIII).
- Recognises only the 38 PlantVillage classes; any other crop or disease will be forced into one of them (the "not sure" rule only partly protects against this).
- Treatment advice is general guidance. Confirm with a local agricultural extension service before using any pesticide.

## Team

| Member | Responsibility | Report sections |
|---|---|---|
| MD Seyam Monse | Data pipeline & modelling | IV, V, VI (6.1–6.3) |
| MD Rakibul Hasan Rana | Web app, explainability & figures | 6.4, Figures 1–8, app.py |
| Mahmodul Hasan | Report writing, ethics review, references | I, II, III, VIII, IX |
| MD Tarek Hasan | Experiments & evaluation (robustness, augmentation, reject option) | VII, X |
