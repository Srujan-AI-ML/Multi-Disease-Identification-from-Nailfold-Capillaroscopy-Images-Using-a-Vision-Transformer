# Multi-Disease Identification from Nailfold Capillaroscopy Images Using a Vision Transformer (ViT)–Based Deep Learning Framework

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)](notebooks/vit_nailfold_multidisease.ipynb)
[![Open In Colab](https://img.shields.io/badge/Open%20In-Colab-F9AB00?logo=googlecolab&logoColor=white)](notebooks/vit_nailfold_multidisease.ipynb)

A leak-free, clinically grounded dual-stream framework (`NonCollapsingHybridFusionNet`, **3,180 trainable parameters**) for **4-class automated microangiopathy identification** from nailfold capillaroscopy (NFC) images. By fusing 10-fold variance-matched Out-of-Fold (OOF) Vision Transformer visual projections with 12-D OpenCV microvascular morphometry under strict anti-shortcut preprocessing, the framework resolves cross-subject domain shift and boosts unseen patient-level accuracy from ~73.53% (pure visual baselines) to **94.12% (32/34 unseen patients)** and **0.9907 Macro ROC-AUC**.

---

## Architecture & Anti-Shortcut Design

1. **Anti-Shortcut Image Preprocessing Pipeline**:
   - **JPEG Quality-85 Equalization** (`cv2.IMWRITE_JPEG_QUALITY = 85`) to eliminate camera/acquisition compression artifacts across clinical cohorts.
   - **10% Peripheral Border Cropping** to remove edge vignetting, timestamps, and microscope UI overlays.
   - **Contrast Equalization**: Green-channel Contrast Limited Adaptive Histogram Equalization (CLAHE) for vessel-contrast enhancement in microvascular biomarker extraction, alongside local LAB-CLAHE and 3×3 Gaussian denoising for visual frames.
2. **Stream A — 10-Fold Variance-Matched OOF Visual Projections**:
   - Combines frozen multi-scale representations from **`vit_small_patch16_224`** (global capillary architecture via 12-layer self-attention) and **`swin_tiny_patch4_window7_224`** (hierarchical windowed tissue textures), aligned via 10-fold patient-grouped out-of-fold projections to prevent patient-identity memorization.
3. **Stream B — 12-D OpenCV Microvascular Morphometry**:
   - Captures explicit structural biomarkers extracted from the green-channel CLAHE response:
     - **Black-Hat Coarse Density** `(15×15)` for broader microvascular structures and hemorrhagic drop-out patterns.
     - **Black-Hat Fine Density** `(9×9)` for thin capillary loops and arborized/branched neo-angiogenic morphologies.
     - **Morphological Opening Giant-Loop Density** `(7×7)` targeting pathognomonic dilated/giant megacapillaries characteristic of autoimmune scleroderma and advanced microangiopathy.
4. **Cross-Modal Balanced Fusion (`NonCollapsingHybridFusionNet`)**:
   - A compact **3,180-parameter** hyperspherical hybrid fusion bottleneck with modality-balanced gating (yielding **50.5% OOF ViT+Swin Visual / 49.5% Morphometry** L2 energy attribution on the unseen test set).

---

## Cohort & Patient-Grouped Data Split

Data is sourced from `HanaNguyen/Capillary-Dataset` across **4 diagnostic classes** (`N = 202` unique patients, **8,368 total images**). Every patient folder is strictly assigned to a single partition with **0 patient overlap** across Train/Val/Test:

| Split | Patients (`N`) | Images (`n`) | Patient Overlap |
| :--- | :---: | :---: | :---: |
| **Train** | 140 | 5,680 | 0 |
| **Validation** | 28 | 1,191 | 0 |
| **Unseen Test** | 34 | 1,497 | 0 |
| **Total** | **202** | **8,368** | **0 (Verified)** |

**Target Classes**:
- `0_Healthy_Control`
- `1_Diabetic_Microangiopathy`
- `2_Hypertensive_Avascular`
- `3_Scleroderma_Autoimmune`

---

## Benchmark Results

### 1. Unseen Test Benchmark (1,497 Images / 34 Unseen Patients)

| Evaluation Tier | Model | Loss | Image Acc | Image Macro F1 | Macro ROC-AUC | Patient Acc (`34 pts`) | Patient Macro F1 | Trainable Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (Single-Frame)** | `swin_tiny_patch4_window7_224` | 1.0938 | 67.94% | 0.5635 | 0.8252 | 64.71% (22/34) | 0.5679 | 26.33M |
| **Tier 1 (Single-Frame)** | `resnet50` | 0.7970 | 70.21% | 0.6095 | 0.8857 | 73.53% (25/34) | 0.6934 | 14.97M |
| **Tier 1 (Single-Frame)** | `vit_small_patch16_224` | 0.7510 | 70.81% | 0.6038 | 0.8850 | 70.59% (24/34) | 0.6515 | 14.20M |
| **Tier 2 (Pure-Visual MIL)** | Dual-ViT Calibrated Ensemble | 0.7913 | 68.80% | 0.5789 | 0.8783 | 73.53% (25/34) | 0.6979 | 40.53M |
| **Tier 2 (Pure-Visual MIL)** | Entropy-Gated Swin-MIL | 0.7606 | 71.08% | 0.6176 | 0.8896 | 70.59% (24/34) | 0.6707 | 26.33M |
| **Tier 3 (Proposed Hybrid)** | **`NonCollapsingHybridFusionNet`** | **0.4354** | **93.99%** | **0.9182** | **0.9907** | **94.12% (32/34)** | **0.9330** | **3,180 (0.0032M)** |

*Validation Patient-Level Accuracy at best checkpoint (Epoch 43/50): **96.43% (27/28)**.*

### 2. Leak-Free 5-Fold Patient-Grouped Cross-Validation (`N = 62` Unseen Holdout Patients)

| Model Variant | Image Acc | Image Macro F1 | Patient Acc (`62 pts`) | Patient Acc 95% CI | Patient Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pure-Visual Baseline** | 65.81% | 0.5435 | 69.35% (43/62) | [56.45%, 80.65%] | 0.6031 |
| **Proposed Hybrid (`NonCollapsingHybridFusionNet`)** | **91.56%** | **0.8924** | **91.94% (57/62)** | **[83.87%, 98.39%]** | **0.9058** |

---

##  Visual Results

### Training Convergence, Confusion Matrix & One-vs-Rest ROC
![Training Curves, Confusion Matrix, and OvR ROC Overview](figures/training_curves_cm_roc_overview.jpg)

![Final Project Report Evaluation Plots](figures/final_project_report_evaluation_plots.jpg)

### Multi-Tier Model Progression & Cross-Modal Gate Attribution
![Tier Progression and Gate Attribution](figures/tier_progression_and_gate_attribution.png)

### Macro-Averaged ROC & Precision-Recall Comparison
![ROC and Precision-Recall Comparison](figures/roc_and_precision_recall_comparison.png)

### Feature Space Geometry (Raw 1,152-D ViT+Swin vs. 20-D Hybrid Bottleneck)
![t-SNE Raw vs Hybrid Bottleneck](figures/tsne_raw_vs_hybrid_bottleneck.jpg)

### Explainability (XAI): 12-Layer ViT Attention Rollout & Grad-CAM Across Backbones
![XAI Attention Rollout and Grad-CAM](figures/xai_attention_rollout_and_gradcam.jpg)

---

## Repository Structure

```text
Multi-Disease-Identification-from-Nailfold-Capillaroscopy-Images-Using-a-Vision-Transformer/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── figures/
│   ├── final_project_report_evaluation_plots.jpg
│   ├── roc_and_precision_recall_comparison.png
│   ├── tier_progression_and_gate_attribution.png
│   ├── training_curves_cm_roc_overview.jpg
│   ├── tsne_raw_vs_hybrid_bottleneck.jpg
│   └── xai_attention_rollout_and_gradcam.jpg
└── notebooks/
    └── vit_nailfold_multidisease.ipynb
```

---

## Setup & Execution

### 1. Hugging Face Token Configuration (`HF_TOKEN`)
The notebook resolves `HF_TOKEN` safely in the following priority order without hardcoding credentials:
1. `os.environ.get("HF_TOKEN")`
2. Kaggle Secrets (`kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")`)
3. Google Colab Userdata (`google.colab.userdata.get("HF_TOKEN")`)

### 2. Running on Kaggle
1. Import [`notebooks/vit_nailfold_multidisease.ipynb`](notebooks/vit_nailfold_multidisease.ipynb) into a Kaggle Notebook with GPU enabled (e.g., T4 x2 or P100).
2. Open **Add-ons → Secrets** and add a secret named `HF_TOKEN` containing your Hugging Face token, and toggle it on for the notebook.
3. Run all cells in order.

### 3. Running on Google Colab
1. Open [`notebooks/vit_nailfold_multidisease.ipynb`](notebooks/vit_nailfold_multidisease.ipynb) in Google Colab (`Runtime → Change runtime type → T4 GPU`).
2. Open the left **Secrets (key icon)** panel, add `HF_TOKEN`, and grant notebook access.
3. Install dependencies if needed (`!pip install -r requirements.txt`) and run the cells sequentially.

### 4. Local Execution
```bash
git clone https://github.com/Srujan-AI-ML/Multi-Disease-Identification-from-Nailfold-Capillaroscopy-Images-Using-a-Vision-Transformer.git
cd Multi-Disease-Identification-from-Nailfold-Capillaroscopy-Images-Using-a-Vision-Transformer

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

export HF_TOKEN="your_huggingface_token_here"   # Windows PowerShell: $env:HF_TOKEN="your_huggingface_token_here"
jupyter notebook notebooks/vit_nailfold_multidisease.ipynb
```

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for full details.
