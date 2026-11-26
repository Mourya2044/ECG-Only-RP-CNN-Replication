# ECG-Only RP-CNN Replication (Taghizadegan et al., 2021)

Modular PyTorch replication of the **single-channel ECG** pipeline from:

> Y. Taghizadegan, N. J. Dabanloo, K. Maghooli, and A. Sheikhani, *"Obstructive sleep apnea event prediction using recurrence plots and convolutional neural networks (RP-CNNs) from polysomnographic signals,"* Biomedical Signal Processing and Control, vol. 69, 102928, 2021.

---

## Folder Structure

```text
sandip/
├── Obstructive sleep apnea event prediction using recurrence plots and convolutional neural networks (RP-CNNs) from polysomnographic signals.pdf
├── README.md
├── run_ecg_rp_cnn.py          # Main CLI entry point
├── input/
│   └── slpdb/                 # Raw PhysioNet MIT-BIH Polysomnographic Database (18 records, 72 files)
├── src/
│   ├── config.py              # Paths, paper hyperparameters, and Table 2 & 4 ECG benchmarks
│   ├── preprocessing.py       # Filtering, 128 Hz resampling, and paired 8s ECG window extraction
│   ├── recurrence_plot.py     # Phase-space embedding (m=4, tau=5) and 224x224 RP generation
│   ├── models.py              # Pretrained ShuffleNet (ShuffleNetV2 x1.0) and ResNet-18
│   ├── trainer.py             # T-T (80:20), 10-fold CV, and LOSO CV training & evaluation
│   └── visualize.py           # ECG + RP visualization, confusion matrices, and paper comparison charts
└── output/
    ├── rp_images/             # Generated 224x224 RGB recurrence plots (h30/{0,1}/, etc.)
    ├── metadata/              # Window-level CSV manifests (metadata_h30.csv, etc.)
    ├── models/                # Saved PyTorch model weights (.pth)
    ├── metrics/               # Per-split CSVs and summary JSONs vs. paper benchmarks
    └── figures/               # Presentation-ready PNG figures
```

---

## Paper Methodology & Mapping

| Stage | Paper Specification (ECG, MIT-BIH) | Code Module |
| :--- | :--- | :--- |
| **Input Data** | MIT-BIH Polysomnographic Database (`slpdb`, 18 records / 16 subjects, 250 Hz ECG) | `input/slpdb/` |
| **Preprocessing** | Baseline removal (0.5 Hz high-pass), 50 Hz notch + 49–51 Hz bandstop, resample to 128 Hz, 8s windows (1024 samples) | [preprocessing.py](src/preprocessing.py) |
| **Recurrence Plot** | Takens embedding `m=4`, `tau=5`, Euclidean norm, `epsilon = 0.10 * max_diameter`, `R=1` black / `R=0` white, `224x224` RGB | [recurrence_plot.py](src/recurrence_plot.py) |
| **CNN Backbones** | ImageNet-pretrained `ShuffleNet` (`shufflenet_v2_x1_0`) & `ResNet-18`, 2-class head, Adam (`lr=1e-4`, `betas=(0.9, 0.99)`, batch `32`) | [models.py](src/models.py), [trainer.py](src/trainer.py) |
| **Evaluation** | Train-Test 80:20 (`tt`), 10-fold CV (`10fold`), Leave-One-Subject-Out (`loso`); Accuracy, Sensitivity, Specificity, Precision, Paper AUC | [trainer.py](src/trainer.py) |

---

## Reported Paper Benchmarks (MIT-BIH ECG-Only, 30s Horizon)

- **RP-ShuffleNet (Table 2)**:
  - `10-fold CV`: Accuracy **79.50%**, Sensitivity **78.42%**, Specificity **78.25%**, Precision **78.10%**, AUC **0.7845**
  - `T-T (80:20)`: Accuracy **77.71%**, Sensitivity **77.59%**, Specificity **77.36%**, Precision **77.25%**, AUC **0.7724**
  - `LOSO CV`: Accuracy **75.51%**, Sensitivity **75.32%**, Specificity **75.25%**, Precision **75.15%**, AUC **0.7513**
- **RP-ResNet-18 (Table 4)**:
  - `10-fold CV`: Accuracy **78.15%**, Sensitivity **78.12%**, Specificity **78.06%**, Precision **78.10%**, AUC **0.7815**
  - `T-T (80:20)`: Accuracy **77.53%**, Sensitivity **77.48%**, Specificity **77.36%**, Precision **77.28%**, AUC **0.7735**
  - `LOSO CV`: Accuracy **75.34%**, Sensitivity **75.25%**, Specificity **75.13%**, Precision **75.19%**, AUC **0.7526**

---

## Usage

Everything is self-contained: only the code needs to be shared. Missing MIT-BIH `slpdb` files are downloaded automatically from PhysioNet into `input/slpdb/`, and missing RP images are generated automatically before training.

### 1. Download & Prepare ECG Recurrence Plot Dataset (Optional — `--train` does this automatically)
```bash
# Download MIT-BIH slpdb (if missing) and prepare 30s horizon RP images
python run_ecg_rp_cnn.py --download --prepare --horizon 30

# Or all four horizons (30s, 60s, 90s, 120s)
python run_ecg_rp_cnn.py --download --prepare --all-horizons
```

### 2. Train and Evaluate Models
```bash
# Auto-downloads slpdb & prepares RP images if missing, then trains on 80:20 Train-Test split
python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet resnet18 --protocol tt --epochs 20

# Run 10-fold CV or Leave-One-Subject-Out CV
python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet --protocol 10fold --epochs 20
python run_ecg_rp_cnn.py --train --horizon 30 --models shufflenet --protocol loso --epochs 20
```

### 3. Generate Figures
```bash
python run_ecg_rp_cnn.py --visualize --horizon 30
```
