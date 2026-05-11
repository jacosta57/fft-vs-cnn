# FFT vs CNN AI Image Detection

Comparing classical machine learning and a small CNN for detecting
AI-generated images on the AI-ArtBench dataset.

## Results

| Model                       | Accuracy | Precision | Recall | F1     |
|-----------------------------|----------|-----------|--------|--------|
| Linear Perceptron (pixels)  | 0.5353   | 0.5360    | 0.5267 | 0.5313 |
| Logistic Regression (FFT)   | 0.6023   | 0.6068    | 0.5813 | 0.5938 |
| SVM – RBF Kernel (FFT)      | 0.6763   | 0.6772    | 0.6740 | 0.6756 |
| **CNN (raw RGB)**           | **0.9077** | **0.9042** | **0.9120** | **0.9081** |

Switching from raw pixels to FFT magnitude features bumped a linear
classifier from near-chance (53.5%) to 60.2%, and an RBF kernel on the
same features added another 7 points to 67.6%. A small 4-block CNN
trained on raw RGB beat every classical model by a wide margin, hitting
90.8% test accuracy in about 82 seconds on a single GTX 1070.

📄 **[Read the full report](report/report_final.pdf)** for methods,
related work, error analysis, and limitations.

## What's in this repo

| Path                          | Purpose                                              |
|-------------------------------|------------------------------------------------------|
| `src/preprocess.py`           | Load images, extract pixel/FFT/RGB features, save `.npz` |
| `src/classical.py`            | Train Perceptron, LogReg, and SVM with hyperparameter tuning |
| `src/cnn.py`                  | Train 4-block CNN with early stopping                |
| `report/project_final.tex`    | LaTeX source for the report                          |
| `report/project_final.pdf`    | Compiled report (6 pages + references)               |
| `requirements.txt`            | Python dependencies                                  |

## Setup

```bash
python -m venv .venv
```

Activate the virtual environment.

**Linux / macOS:**
```bash
source .venv/bin/activate
```

**Windows:**
```powershell
.venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### Dataset

Download the [AI-ArtBench dataset from Kaggle](https://www.kaggle.com/datasets/ravidussilva/real-ai-art)
and extract it somewhere on disk. The preprocessing script will auto-detect
the real and AI-generated folders by name, or you can pass them explicitly
with `--real_dirs` and `--ai_dirs`.

## Usage

**1. Preprocess** — loads images, extracts pixel + FFT + RGB features, saves `.npz`:
```bash
python src/preprocess.py --data_dir /path/to/real-ai-art --max_per_class 10000
```

**2. Classical models** — trains Perceptron, LogReg, and SVM with hyperparameter tuning:
```bash
python src/classical.py --features features.npz
```

**3. CNN** — trains 4-block CNN on raw RGB with early stopping:
```bash
python src/cnn.py --features features.npz --epochs 30
```

The `--max_per_class` flag in preprocessing controls how many images per
class to keep — start with 5000 or 10000 for faster iteration, scale up
once things work. The full 20,000-image run with all three classical
models and the CNN takes about 10 minutes end-to-end on a modern desktop
with a mid-range GPU.

## What each script does

**`preprocess.py`** scans the dataset directory, auto-detects real vs.
AI folders by name (or accepts `--real_dirs`/`--ai_dirs` explicitly), loads
and resizes images to 64×64, and extracts three feature representations:
grayscale pixel features (4096-d), FFT log-magnitude features (4096-d), and
raw RGB arrays for the CNN. It produces a 70/15/15 stratified split and
saves everything to a single `.npz` so all four models train on identical
images.

**`classical.py`** loads the `.npz`, standardizes features, and trains
three models with validation-tuned hyperparameters: a Perceptron on raw
pixels, Logistic Regression on FFT features (tuning C over
`{0.01, 0.1, 1, 10}`), and an RBF-kernel SVM on FFT features (tuning C
over `{1, 10, 100}` and γ over `{scale, auto}`). It prints per-model
accuracy, precision, recall, F1, and confusion matrices.

**`cnn.py`** trains a 4-block CNN (Conv → BN → ReLU → MaxPool, channels
32 → 64 → 128 → 128) with a 512-unit dense head and dropout. Uses Adam,
`ReduceLROnPlateau`, and early stopping with patience 5. Saves the best
checkpoint to `cnn_best.pt`.

## Methods at a glance

The classical models test the idea that generative models leave
detectable artifacts in the frequency domain — an observation that goes
back to [Frank et al. (2020)](https://arxiv.org/abs/2003.08685). The 2D
FFT magnitude spectrum throws away phase information but keeps the
distribution of frequency energy across the image, which turns out to be
discriminative enough to push a linear classifier well past chance.

The CNN is intentionally small (~1.3M parameters) and trained without
data augmentation. The goal was to see how a deliberately modest model
would compare to the classical pipeline, not to chase state-of-the-art
numbers.

## Limitations

A few honest caveats about what this project does and doesn't show:

- **Same-distribution evaluation.** Train and test both draw from the
  same set of generators, so these accuracies likely overstate how well
  the models would do on outputs from a generator unseen at training
  time. Real-world cross-generator generalization is a substantially
  harder problem.
- **No data augmentation.** The CNN was trained without random crops,
  flips, or color jitter. Prior work suggests augmentation matters a lot
  for cross-generator robustness, so a more thoroughly trained CNN would
  likely do better on out-of-distribution images than ours does.
- **Per-generator analysis was not done.** The preprocessing pipeline
  didn't retain source paths, so accuracy can't be broken down by
  individual generator within the test set. This is a natural follow-up.

## Acknowledgments

Dataset: [AI-ArtBench](https://www.kaggle.com/datasets/ravidussilva/real-ai-art)
by Ravidu Silva on Kaggle.

Course project for COMS 4740 at Iowa State University, Spring 2026.

## License

MIT