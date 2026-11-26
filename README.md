# ECG-Only RP-CNN Replication (Taghizadegan et al., 2021)

This project predicts **Obstructive Sleep Apnea (OSA)** events before they happen using **only a single-channel ECG signal**. It converts 8-second ECG segments into **Recurrence Plot (RP)** images and classifies them with pretrained **ShuffleNet** and **ResNet-18** CNNs, replicating the ECG-only pipeline of:

> Y. Taghizadegan, N. J. Dabanloo, K. Maghooli, and A. Sheikhani, *"Obstructive sleep apnea event prediction using recurrence plots and convolutional neural networks (RP-CNNs) from polysomnographic signals,"* Biomedical Signal Processing and Control, vol. 69, 102928, 2021.

**Zero manual dataset setup is required.** Only the code lives in this repository—when you run it, the script automatically downloads the raw MIT-BIH Polysomnographic Database (`slpdb`, ~600 MB) from PhysioNet, generates the RP images, downloads the ImageNet-pretrained CNN weights, trains, and saves charts.

---

## Option 1: Easiest Way — Run on Google Colab (Free GPU)

No Python setup on your computer is needed. A free Colab T4 GPU trains 20 epochs in ~1 minute instead of ~15+ minutes on a CPU.

### Using Google Colab in your Browser
1. Open [Google Colab](https://colab.research.google.com/).
2. Click **File → Open notebook → GitHub**.
3. Paste `https://github.com/Mourya2044/ECG-Only-RP-CNN-Replication` and open **`colab_train.ipynb`**.
4. In the top menu, click **Runtime → Change runtime type → T4 GPU → Save**.
5. Click **Runtime → Run all** (click *Run anyway* if prompted about GitHub notebooks).
6. Wait ~3–5 minutes for data download, RP image generation, training, and plots. At the end, your browser will automatically download **`ecg_rp_cnn_outputs.zip`** containing all models, metrics, and figures.

### Using the Colab Extension Inside Your IDE (VS Code / Antigravity)
1. Clone this repository and open **`colab_train.ipynb`**.
2. Click **Select Kernel** (top-right) → **Colab** → **New Colab Server** → sign in → pick **T4 GPU**.
3. Click **Run All** at the top of the notebook.

---

## Option 2: Run Locally (Windows / macOS / Linux)

**Requirement:** Python 3.10+ (check with `python --version`) and an internet connection for the first run.

### Step 1 — Clone the repository
```bash
git clone https://github.com/Mourya2044/ECG-Only-RP-CNN-Replication.git
cd ECG-Only-RP-CNN-Replication
```

### Step 2 — Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install required Python packages
```bash
pip install --upgrade pip
pip install wfdb numpy scipy pandas pillow matplotlib scikit-learn torch torchvision
```
*(If you have an NVIDIA GPU locally, install CUDA-enabled PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first so training uses your GPU.)*

### Step 4 — Run everything in two commands
```bash
# 1. Auto-download MIT-BIH slpdb (~600 MB), prepare 30s horizon RP images, and train both CNNs
python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet resnet18 --protocol tt --epochs 20

# 2. Generate ECG/RP sample plots, confusion matrices, and paper comparison charts
python run_ecg_rp_cnn.py --visualize --horizon 30
```

Look inside **`output/figures/`** and **`output/metrics/`** when it finishes!

---

## Command Cheat Sheet

| Goal | Command |
| :--- | :--- |
| **Quick 1-epoch sanity check** | `python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet --protocol tt --epochs 1` |
| **Download raw `slpdb` data only** | `python run_ecg_rp_cnn.py --download` |
| **Prepare RP images only (30s horizon)** | `python run_ecg_rp_cnn.py --prepare --horizon 30` |
| **Prepare all 4 horizons (30, 60, 90, 120s)** | `python run_ecg_rp_cnn.py --prepare --all-horizons` |
| **Train 80:20 Train-Test split (30s)** | `python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet resnet18 --protocol tt --epochs 20` |
| **Run 10-fold Cross-Validation** | `python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet resnet18 --protocol 10fold --epochs 20` |
| **Run Leave-One-Subject-Out (LOSO) CV** | `python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet resnet18 --protocol loso --epochs 20` |
| **Run everything (all horizons + all protocols)** | `python run_ecg_rp_cnn.py --train --all-horizons --models shufflenet resnet18 --protocol all --epochs 20` |
| **Generate presentation figures** | `python run_ecg_rp_cnn.py --visualize --horizon 30` |

### All CLI Flags (`run_ecg_rp_cnn.py`)
- `--download`: Download any missing MIT-BIH `slpdb` records from PhysioNet into `input/slpdb/`.
- `--prepare`: Filter ECG, localize events, and generate 224×224 Recurrence Plot PNGs.
- `--train`: Fine-tune CNNs and evaluate metrics (automatically downloads `slpdb` and prepares RP images if missing).
- `--visualize`: Generate ECG + RP examples, confusion matrices, and benchmark comparison bar charts.
- `--horizon {30,60,90,120}`: Seconds before OSA onset to predict (default: `30`).
- `--all-horizons`: Run across all 4 horizons (`30`, `60`, `90`, `120`).
- `--windows-per-epoch INT`: Number of 8s ECG windows extracted per clean event (default: `1`).
- `--models {shufflenet,resnet18}`: Backbones to train (default: both).
- `--protocol {tt,10fold,loso,all}`: Evaluation split — 80:20 (`tt`), 10-fold CV (`10fold`), Leave-One-Subject-Out (`loso`), or `all` (default: `tt`).
- `--folds INT`: Number of folds for `10fold` (default: `10`).
- `--epochs INT`: Training epochs per split (default: `20`).
- `--batch-size INT`: Mini-batch size (default: `32`).
- `--lr FLOAT`: Adam learning rate (default: `1e-4`).

---

## Folder Structure (Inputs vs. Outputs)

```text
ECG-Only-RP-CNN-Replication/
├── README.md                  # This guide
├── colab_train.ipynb          # One-click Colab GPU notebook
├── run_ecg_rp_cnn.py          # Main CLI entry point
├── .gitignore                 # Keeps raw data, RP PNGs, and .pth weights out of Git
├── input/                     # RAW INPUT DATA (auto-downloaded, never edited)
│   └── slpdb/                 # PhysioNet MIT-BIH Polysomnographic Database (18 records)
├── src/                       # SOURCE CODE
│   ├── config.py              # Paths, hyperparameters, and paper benchmark tables
│   ├── preprocessing.py       # Auto-download, ECG filtering, 128 Hz resampling, window extraction
│   ├── recurrence_plot.py     # Takens embedding (m=4, tau=5) -> 224x224 RGB RP images
│   ├── models.py              # Pretrained ShuffleNetV2 x1.0 & ResNet-18 with Dropout(0.3)
│   ├── trainer.py             # Train/val/test loops (tt, 10fold, loso) & metric computation
│   └── visualize.py           # Sample ECG+RP plot, confusion matrices, paper comparison charts
└── output/                    # GENERATED RESULTS
    ├── rp_images/             # 224x224 RGB recurrence plots: h{30,60,90,120}/{0,1}/*.png
    ├── metadata/              # Window-level CSV manifests (metadata_h30.csv, etc.)
    ├── models/                # Best validation-checkpoint weights (*.pth)
    ├── metrics/               # Per-split CSVs (folds_*.csv) and summary JSONs (summary_*.json)
    └── figures/               # Ready-to-present PNG charts
```

---

## Troubleshooting

- **Training is very slow on my laptop:** Your machine doesn't have a CUDA GPU configured. Use **Option 1 (Google Colab)** for free T4 GPU acceleration, or test locally with `--epochs 1 --protocol tt`.
- **PhysioNet download failed partway through:** Just re-run the exact same command. `ensure_slpdb_downloaded()` checks `input/slpdb/` and only downloads missing records.
- **CUDA Out of Memory on GPU:** Add `--batch-size 16` to your `--train` command.
- **Windows says `python` is not recognized:** Try `py -3 run_ecg_rp_cnn.py ...` instead of `python`, or install Python 3.10+ from [python.org](https://www.python.org/downloads/) with *"Add python.exe to PATH"* checked.
- **PowerShell `&&` error:** Use `;` instead of `&&` when chaining commands in older Windows PowerShell.

---

## Using an AI Assistant to Help You Run or Modify This Repo

### Copy-Paste Prompts for Beginners
If you are using an AI coding assistant (GitHub Copilot, Cursor, Antigravity, Claude Code, etc.) inside this folder, you can copy-paste one of these prompts:

- **To set up and run locally:**
  > *"Read `README.md` and `run_ecg_rp_cnn.py`. Check my Python environment, install any missing dependencies (`wfdb`, `torch`, `torchvision`, `scikit-learn`, `scipy`, `pandas`, `pillow`, `matplotlib`), run a 1-epoch smoke test on `--horizon 30 --protocol tt`, and show me the generated figures."*
- **To run full evaluation:**
  > *"Run `python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet resnet18 --protocol 10fold --epochs 20` and `--visualize`, then summarize the results in `output/metrics/` compared to the paper benchmarks in `src/config.py`."*

### AI Context / Repo Map (For Coding Agents)
- **Entry Point:** `run_ecg_rp_cnn.py` (`--download`, `--prepare`, `--train`, `--visualize`).
- **Auto-Bootstrap Invariant:** `src/preprocessing.ensure_slpdb_downloaded()` auto-downloads missing `slpdb` records (`.hea`, `.dat`, `.st`) into `input/slpdb/` via `wfdb.dl_database`. `src/trainer.run_experiment()` calls `is_horizon_prepared(horizon)` and auto-runs `prepare_horizon_dataset(horizon)` if any CSV or PNG is missing.
- **Module Contracts:**
  - `src/config.py`: `ROOT_DIR`, `INPUT_DIR`, `OUTPUT_DIR`, `RECORDS` (18 records, 16 subjects via `subject_group()`), `TARGET_FS=128`, `WINDOW_SEC=8`, `EPOCH_SEC=30`, `EMBEDDING_DIM=4`, `TIME_DELAY=5`, `EPSILON_RATIO=0.10`, `RP_IMAGE_SIZE=224`, `PAPER_ECG_BENCHMARKS`.
  - `src/preprocessing.py`: Reads ECG channel 0 (`250 Hz`), applies 0.5 Hz 4th-order Butterworth high-pass (`sosfiltfilt`), 50 Hz IIR notch (`Q=25`, `filtfilt`) + 49–51 Hz Butterworth band-stop (`sosfiltfilt`), resamples to `128 Hz` (`1024` samples / 8s window). **Important:** `localize_apnea_offset()` uses bandpass-filtered respiration (`0.05–1.0 Hz`) strictly to locate the actual 8s apnea sub-window inside coarse 30s `.st` `OA`/`X` epochs for ground-truth alignment; model inputs are 100% ECG-only. Negative windows (`label=0`) are placed `horizon` seconds earlier, verified free of any apnea/hypopnea tags (`OA`, `X`, `CA`, `CAA`, `H`, `HA`), and verified to have higher respiration std than the apnea window.
  - `src/recurrence_plot.py`: `compute_recurrence_matrix()` z-score normalizes each 8s ECG window, clips to `[-5.0, 5.0]`, builds Takens trajectory (`m=4, tau=5`), computes Euclidean distances, thresholds at `0.10 * max_diam`, maps `R=1 -> 0` (black) / `R=0 -> 255` (white), and resizes via `Image.Resampling.BOX` to `224x224` RGB.
  - `src/models.py`: `build_model("shufflenet" | "resnet18")` loads `shufflenet_v2_x1_0` or `resnet18` with `DEFAULT` ImageNet weights and `nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, 2))`.
  - `src/trainer.py`: `run_experiment()` holds out a 10% stratified validation split from `train_df` to select/save the best checkpoint (`best_val_acc`, tie-broken on lowest `val_loss`), uses Adam (`lr=1e-4`, `betas=(0.9, 0.99)`, `weight_decay=1e-4`) + `CosineAnnealingLR`, sets `DataLoader(num_workers=2 if os.name != "nt" else 0)` (keep `0` on Windows), and writes `output/metrics/folds_*.csv`, `output/metrics/summary_*.json`, and `output/models/*.pth`.
  - `src/visualize.py`: Writes `output/figures/sample_ecg_and_rp_h{horizon}.png`, `model_vs_paper_comparison.png`, and `confusion_matrices.png`.
- **Verification Commands:**
  - `python run_ecg_rp_cnn.py --help`
  - `python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet --protocol tt --epochs 1`
  - `python run_ecg_rp_cnn.py --visualize --horizon 30`

---

## Paper Methodology & Benchmark Reference (MIT-BIH ECG-Only)

| Stage | Paper Specification (ECG, MIT-BIH) | Code Module |
| :--- | :--- | :--- |
| **Input Data** | MIT-BIH Polysomnographic Database (`slpdb`, 18 records / 16 subjects, 250 Hz ECG) | [preprocessing.py](src/preprocessing.py) |
| **Preprocessing** | Baseline removal (0.5 Hz high-pass), 50 Hz notch + 49–51 Hz bandstop, resample to 128 Hz, 8s windows (1024 samples) | [preprocessing.py](src/preprocessing.py) |
| **Recurrence Plot** | Takens embedding `m=4`, `tau=5`, Euclidean norm, `epsilon = 0.10 * max_diameter`, `R=1` black / `R=0` white, `224x224` RGB | [recurrence_plot.py](src/recurrence_plot.py) |
| **CNN Backbones** | ImageNet-pretrained `ShuffleNet` (`shufflenet_v2_x1_0`) & `ResNet-18`, 2-class head, Adam (`lr=1e-4`, `betas=(0.9, 0.99)`, batch `32`) | [models.py](src/models.py), [trainer.py](src/trainer.py) |
| **Evaluation** | Train-Test 80:20 (`tt`), 10-fold CV (`10fold`), Leave-One-Subject-Out (`loso`); Accuracy, Sensitivity, Specificity, Precision, Paper AUC | [trainer.py](src/trainer.py) |

### Reported Paper Benchmarks (30s Horizon, MIT-BIH ECG-Only)
- **RP-ShuffleNet (Table 2):**
  - `10-fold CV`: Accuracy **79.50%**, Sensitivity **78.42%**, Specificity **78.25%**, Precision **78.10%**, AUC **0.7845**
  - `T-T (80:20)`: Accuracy **77.71%**, Sensitivity **77.59%**, Specificity **77.36%**, Precision **77.25%**, AUC **0.7724**
  - `LOSO CV`: Accuracy **75.51%**, Sensitivity **75.32%**, Specificity **75.25%**, Precision **75.15%**, AUC **0.7513**
- **RP-ResNet-18 (Table 4):**
  - `10-fold CV`: Accuracy **78.15%**, Sensitivity **78.12%**, Specificity **78.06%**, Precision **78.10%**, AUC **0.7815**
  - `T-T (80:20)`: Accuracy **77.53%**, Sensitivity **77.48%**, Specificity **77.36%**, Precision **77.28%**, AUC **0.7735**
  - `LOSO CV`: Accuracy **75.34%**, Sensitivity **75.25%**, Specificity **75.13%**, Precision **75.19%**, AUC **0.7526**
