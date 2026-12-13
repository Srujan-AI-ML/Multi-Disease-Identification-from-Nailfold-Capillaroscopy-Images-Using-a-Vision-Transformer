# Multi-Disease Identification from Nailfold Capillaroscopy Images Using a Vision Transformer

Reference PyTorch implementation of a 4-class Nailfold Capillaroscopy (NFC) pipeline combining cross-device optical harmonization with a Compact Convex-FiLM Hybrid fusion head (33,121 Stage 2 trainable parameters). The codebase covers anti-leakage patient/group splitting, dual-backbone Stage 1 feature extraction (`vit_small_patch16_224`, `swin_tiny_patch4_window7_224`), Stage 2 FiLM-hybrid training, temperature scaling, and cluster-bootstrap evaluation.

## Repository Structure

```text
.
├── verified_canonical_pipeline.py   # Core harmonization, grouping, model, and evaluation utilities
├── run_canonical_evaluation.py      # Stage 2 training replay and benchmark driver
├── notebooks/
│   └── nfc_multidisease_pipeline.ipynb
├── figures/
│   ├── SPRINGER_fig2_harmonized_15pt.png
│   ├── SPRINGER_fig3_eval_ep23_15pt.png
│   ├── SPRINGER_fig4_tsne_cal_Twide_15pt.png
│   └── PUB_fig5_xai_4x5.png
├── requirements.txt
├── .gitignore
└── LICENSE
```

## External Datasets

Raw datasets are not hosted in this repository. Download them from their original sources:

- **Healthy Control & Diabetic Microangiopathy**: [`HanaNguyen/Capillary-Dataset`](https://huggingface.co/datasets/HanaNguyen/Capillary-Dataset) (Hugging Face Datasets)
- **Hypertensive Avascular (`ACFD_HT`)**: [ACFD_HT](https://universe.roboflow.com/) (Roboflow Universe)
- **Systemic Sclerosis (SSc)**: Nailfold Capillaroscopy dataset on Mendeley Data (DOI: `10.17632/4v777b3982.1`, https://doi.org/10.17632/4v777b3982.1)

## Quick Start

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Set your Hugging Face access token (required for gated dataset/backbone downloads):

   ```bash
   # Linux / macOS
   export HF_TOKEN="your_hf_token"

   # Windows PowerShell
   $env:HF_TOKEN="your_hf_token"
   ```

3. Run Stage 2 evaluation from a cached Stage 1 embedding archive (`real4class_FINAL_cache.npz`) and checkpoint (`FINAL_v6_compact_film_hybrid.pth`):

   ```bash
   python -c "from run_canonical_evaluation import run_all_stage2_benchmarks; run_all_stage2_benchmarks('real4class_FINAL_cache.npz', 'FINAL_v6_compact_film_hybrid.pth')"
   ```

   Or inspect the entrypoint:

   ```bash
   python run_canonical_evaluation.py
   ```

4. Run the full end-to-end pipeline (harmonization, Stage 1 fine-tuning, Stage 2 fusion, bootstrap audits, and XAI plots) on a GPU environment using:

   ```text
   notebooks/nfc_multidisease_pipeline.ipynb
   ```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
