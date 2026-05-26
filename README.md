# Fake Currency Checker

A deep learning project that classifies **Indian currency note images** as **real** or **fake** using transfer learning with **MobileNetV2**, plus a **Streamlit** web app for quick checks.

> **Disclaimer:** This is an educational / demo project. It is not a substitute for official bank or RBI verification. Do not rely on it alone for financial decisions.

---

## Features

- Binary classifier (real vs fake) trained on a curated image dataset
- **Transfer learning** with ImageNet-pretrained MobileNetV2
- Training and evaluation scripts for reproducible workflows
- **Streamlit** UI: upload an image and get a prediction with confidence
- Original **Google Colab** notebook for experimentation and dataset splitting

---

## Tech stack

| Component | Technology |
|-----------|------------|
| Deep learning | [TensorFlow](https://www.tensorflow.org/) / Keras |
| Base model | [MobileNetV2](https://keras.io/api/applications/mobilenet_v2/) (frozen backbone) |
| Image I/O & UI | [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/) |
| Data loading | `ImageDataGenerator`, folder-based `train` / `validation` / `test` |
| Notebook workflow | Google Colab, `scikit-learn` train/val split, Pillow |
| Language | Python 3.10+ recommended |

---

## How we built it

### 1. Dataset

Images are organized under `Indian Currency Dataset/`:

```
Indian Currency Dataset/
├── train/
│   ├── fake/
│   └── real/
├── validation/
│   ├── fake/
│   └── real/
└── test/
    ├── fake/
    └── real/
```

Approximate counts:

| Split | Fake | Real | Total |
|-------|------|------|-------|
| Train | 77 | 73 | 150 |
| Validation | 31 | 29 | 60 |
| Test | 59 | 48 | 107 |

In the Colab notebook (`Fake Currency Detection.ipynb`), we first mounted Google Drive, then split **15%** of the training images into a validation set using `train_test_split`, moving files into `validation/fake` and `validation/real`. The local repo already includes that split.

### 2. Model architecture

1. Load **MobileNetV2** (`input_shape=(224, 224, 3)`, `include_top=False`, `weights='imagenet'`).
2. **Freeze** all base layers.
3. Add a custom head:
   - `Flatten` → `Dropout(0.5)` → `Dense(1, activation='sigmoid')`
4. Compile with **Adam**, **binary crossentropy**, metric **accuracy**.
5. Train for **5 epochs**, batch size **32**, with augmentation on the training set only.

Training augmentations: rotation, shifts, shear, zoom, horizontal flip (see `train_model.py`).

### 3. Inference rule

- Model output is a single sigmoid value in `[0, 1]`.
- **`> 0.5`** → predicted **Real**
- **`≤ 0.5`** → predicted **Fake**

Confidence shown in the app is derived from that score (higher when the model is more certain for the chosen class).

### 4. Artifacts

After training, the model is saved as:

```
Fake-currency.keras
```

(~10 MB). This file is included so you can run testing and the Streamlit app without retraining.

### 5. Reported performance (from Colab training run)

On the held-out **test** set (notebook evaluation):

- **Test accuracy:** ~85%
- **Test loss:** ~0.51

Your numbers may vary slightly if you retrain on a different machine or TensorFlow version.

---

## Project structure

```
.
├── Deploy.py                      # Streamlit web app
├── train_model.py                 # Train and save the model
├── test_model.py                  # Evaluate on test set
├── Fake Currency Detection.ipynb  # Colab notebook (original workflow)
├── Fake-currency.keras            # Trained weights
├── requirements.txt
├── README.md
├── .gitignore
└── Indian Currency Dataset/       # Images and splits
```

---

## Local setup

### Prerequisites

- **Python 3.10+** (3.11 works well)
- **Git** (to clone the repo)
- ~**2 GB** free disk space (TensorFlow + dataset + model)
- Optional: **CUDA** GPU for faster training (CPU is fine for inference)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Fake-Currency-Checker.git
cd Fake-Currency-Checker
```

Replace `YOUR_USERNAME` with your GitHub username after you create the remote repo.

### 2. Create a virtual environment (recommended)

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

First install of TensorFlow can take several minutes.

### 4. Verify the model file

Ensure `Fake-currency.keras` exists in the project root (same folder as `Deploy.py`). If you deleted it, train again (step below).

---

## Usage

Run all commands from the **project root** (where `Fake-currency.keras` lives).

### Train the model (optional)

Only needed if you want to retrain from scratch or the `.keras` file is missing.

```bash
python train_model.py
```

This will:

- Load data from `Indian Currency Dataset/train`, `validation`, and `test`
- Train for 5 epochs
- Print validation metrics during training
- Evaluate on the test set
- Save `Fake-currency.keras`

### Test the model

```bash
python test_model.py
```

Prints test loss/accuracy, per-class breakdown, and sample predictions.

### Run the web app

```bash
streamlit run Deploy.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`), upload a **JPG/JPEG/PNG** image of a currency note, and click **Detect**.

---

## Google Colab (original workflow)

1. Upload `Indian Currency Dataset` to Google Drive.
2. Open `Fake Currency Detection.ipynb` in Colab.
3. Run cells to mount Drive, create the validation split, train, and test single images.

Paths in the notebook use `/content/drive/My Drive/...` — adjust if your Drive folder name differs.

---

## Pushing to GitHub

From the project root:

```bash
git init
git add .
git commit -m "Add fake currency detection project with model and Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Fake-Currency-Checker.git
git push -u origin main
```

The full repo (dataset + model) is about **~275 MB**, which is within normal GitHub limits. Avoid adding files larger than **100 MB**; use [Git LFS](https://git-lfs.github.com/) if you add much larger assets later.

---

## Limitations

- Small dataset (~300+ labeled images) — good for learning, not for production fraud detection.
- Works on **note images** similar to the training set; poor lighting, heavy cropping, or non-Indian notes may fail.
- Does not read serial numbers, watermarks, or security threads like a human expert or official device.
- Class balance and image quality in `fake/` vs `real/` folders strongly affect results.

---

## Future improvements

- Fine-tune top MobileNetV2 layers after initial training
- More data and stricter train/val/test splits
- Export to TensorFlow Lite for mobile
- Add `LICENSE`, CI, and model/version metadata
- Docker image for one-command deployment

---

## Author & acknowledgments

Built as a machine learning demo using transfer learning and a custom Indian currency image dataset.  
Dataset images and notebook experimentation were done in **Google Colab**; local scripts (`train_model.py`, `test_model.py`, `Deploy.py`) package the same pipeline for offline use.

If you use or extend this project, consider adding an open-source **LICENSE** file (e.g. MIT) in the repository root.

---

## Quick reference

| Task | Command |
|------|---------|
| Install deps | `pip install -r requirements.txt` |
| Train | `python train_model.py` |
| Evaluate | `python test_model.py` |
| Web UI | `streamlit run Deploy.py` |
