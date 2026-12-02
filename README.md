# Quantum Feature Encoding for Ovarian Cancer Histotype Classification

This repository contains the source notebooks, evaluation artefacts, and manuscript resources for a reproducibility-focused comparison of a classical ResNet18 classifier and a hybrid quantum--classical ResNet18 classifier for five-class ovarian histopathology patch classification.

The study evaluates whether inserting a small variational quantum feature encoder into a pretrained deep network improves classification performance. The available experiments do **not** demonstrate a quantum advantage; they are reported as a transparent benchmark with explicit limitations and reproducibility checks.

## Paper

**Title:** Evaluating Quantum Feature Encoding in Deep Networks for Ovarian Cancer Histotype Classification  
**Venue:** 5th International Conference on Advanced Communications and Machine Intelligence (MICA 2026), NIT Warangal, India  
**Conference dates:** 22--24 December 2026

### Authors

- D. S. S. Lakshmi Kumari P.
- Solleti Phanikumar
- Pindi Venkanna
- DNSB Kavitha
- Suresh Kumar Samarla
- Dawed Omer Ahmed

## Study Overview

The image-classification task contains the following ovarian carcinoma histotypes:

| Code | Histotype |
|---|---|
| CC | Clear-cell carcinoma |
| EC | Endometrioid carcinoma |
| HGSC | High-grade serous carcinoma |
| LGSC | Low-grade serous carcinoma |
| MC | Mucinous carcinoma |

The corrected directory enumeration contains:

| Split | Unique patches |
|---|---:|
| Training | 31,203 |
| Evaluation | 3,082 |

These are image-patch counts. The supplied data do not provide sufficient patient or source-slide identifiers to establish patient-level independence.

## Model Configurations

### Classical baseline

- ImageNet-pretrained ResNet18 backbone
- 512-dimensional backbone representation
- Classification head: `512 -> 128 -> 5`
- Focal loss with `alpha = 0.75` and `gamma = 2.0`
- AdamW optimizer with learning rate `1e-4`
- Cosine learning-rate schedule
- Weighted random sampling for class imbalance
- Batch size 32 and image size 224 x 224
- 20 logged epochs

### Hybrid quantum--classical model

- Same ImageNet-pretrained ResNet18 backbone
- Classical projection: `512 -> 4`
- Four-qubit variational quantum circuit
- `RY` angle embedding
- Two PennyLane `BasicEntanglerLayers`
- Pauli-Z expectation measurements
- Classical expansion: `4 -> 512`
- Classification head: `512 -> 128 -> 5`
- Cross-entropy loss and AdamW optimizer
- PennyLane `lightning.qubit` simulator
- 14 logged epochs from 15 planned epochs

## Repository Contents

| File or directory | Purpose |
|---|---|
| `WSI.ipynb` | Primary classical and hybrid quantum WSI classification code used for the MICA study |
| `WSI_PLOC.ipynb` | Experimental WSI--PLCO multimodal code; not used to support the accepted paper's primary results |
| `WSI_quantum.zip` | Saved checkpoints, predictions, figures, Grad-CAM outputs, and experimental artefacts |
| `camera_ready/` | Springer `SNmult` manuscript source and compiled paper, when included |
| `figures/` | Confusion-matrix, metric, training-curve, and interpretability figures |
| `tables/` | Corrected confusion matrix, per-class metrics, and bootstrap intervals |
| `analysis/` | Metric-reconstruction and evidence-audit utilities |

Large ZIP files and model checkpoints should be stored using Git LFS.

## Installation

Create an isolated Python environment and install the required packages:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install torch torchvision
pip install pennylane pennylane-lightning
pip install numpy pandas pillow matplotlib seaborn
pip install scikit-learn opencv-python tqdm
```

Optional packages required only by the experimental WSI--PLCO notebook are:

```bash
pip install imbalanced-learn shap xgboost umap-learn
```

## Dataset Organisation

Arrange the image patches using one directory per class:

```text
OC_images/
|-- Train_Images/
|   |-- CC/
|   |-- EC/
|   |-- HGSC/
|   |-- LGSC/
|   `-- MC/
`-- Test_Images/
    |-- CC/
    |-- EC/
    |-- HGSC/
    |-- LGSC/
    `-- MC/
```

The image dataset is not redistributed in this repository. Obtain it from the original source and comply with its licence and terms:

- [Ovarian Cancer Subtype Classification dataset](https://www.kaggle.com/datasets/sunilthite/ovarian-cancer-classification-dataset)

## Running the Experiments

1. Clone the repository and download Git LFS files:

   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
   cd YOUR_REPOSITORY
   git lfs install
   git lfs pull
   ```

2. Open `WSI.ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

3. Update `wsi_train_dir`, `wsi_test_dir`, and the output directory in the configuration cell.

4. Run the classical ResNet18 experiment first.

5. Run the hybrid quantum--classical experiment using the same dataset directories.

6. Run the evaluation cells to export predictions, confusion matrices, classification reports, Grad-CAM visualisations, and training curves.

## Important Data-Enumeration Correction

The original notebook searched separately for lowercase and uppercase image extensions. On a case-insensitive Windows filesystem, this returned every path twice. Use a single case-normalised, duplicate-safe enumeration method. For example:

```python
from pathlib import Path

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}

def unique_image_paths(class_directory):
    paths = {
        path.resolve()
        for path in Path(class_directory).iterdir()
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    }
    return sorted(paths)
```

This correction restores the unique support counts. It does not retrospectively undo the doubled number of optimisation steps in the original training runs.

## Reconstructed Results

| Metric | Classical ResNet18 | Hybrid quantum--classical |
|---|---:|---:|
| Macro-F1 | 0.908 | 0.878 |
| Micro-F1 / accuracy | 0.921 | 0.894 |
| Balanced accuracy | 0.915 | Not reconstructable |
| Matthews correlation coefficient | 0.894 | Not reconstructable |
| Trainable parameters | 11,242,821 | 11,247,441 |

The classical macro-F1 patch-bootstrap 95% confidence interval was 0.896--0.919. The comparison is descriptive because the runs used different objectives, checkpoint criteria, and training horizons. The evaluation directory was also reused during model selection.

## Interpretation Boundaries

- The results apply to prepared image patches, not patients or whole-slide diagnoses.
- The available evidence does not demonstrate quantum advantage.
- The quantum circuit was executed using a simulator, not quantum hardware.
- Patient-disjoint train, validation, and untouched test sets could not be verified from the supplied metadata.
- The experimental WSI--PLCO notebook contains incomplete multimodal alignment and placeholder ablation operations. Its outputs must not be presented as validated multimodal results.
- Clinical deployment claims require patient-level evaluation, external validation, calibration assessment, and pathologist review.

## Reproducibility Recommendations

Future confirmatory experiments should:

1. use patient-disjoint training, validation, and test partitions;
2. deduplicate resolved image paths before sampling;
3. match the loss, augmentation, optimiser, step budget, and checkpoint criterion across models;
4. include a classical `512 -> 4 -> 512` bottleneck control;
5. evaluate at least five prespecified random seeds;
6. save sample identifiers, probabilities, checkpoints, environment versions, runtime, memory, and circuit-evaluation counts; and
7. report paired performance differences with uncertainty on an untouched test set.

## Git LFS

Track archives and model checkpoints before committing them:

```bash
git lfs install
git lfs track "*.zip"
git lfs track "*.pth"
git lfs track "*.npy"
git add .gitattributes
```

## Citation

If you use this repository, please cite the conference paper:

```bibtex
@inproceedings{lakshmikumari2026quantum,
  title     = {Evaluating Quantum Feature Encoding in Deep Networks for Ovarian Cancer Histotype Classification},
  author    = {D. S. S. Lakshmi Kumari P. and Solleti Phanikumar and Pindi Venkanna and DNSB Kavitha and Suresh Kumar Samarla and Dawed Omer Ahmed},
  booktitle = {Proceedings of the 5th International Conference on Advanced Communications and Machine Intelligence},
  year      = {2026},
  address   = {NIT Warangal, India}
}
```

Update the citation with the final Springer proceedings details and DOI after publication.

## Licence

No repository-level reuse licence has yet been declared. Add an appropriate `LICENSE` file before public release. The image dataset remains subject to the licence and terms specified by its original distributor.

## Contact

For questions concerning the repository, please contact the corresponding author through the email address provided in the published paper.

