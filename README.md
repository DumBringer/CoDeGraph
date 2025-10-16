# CoDeGraph

🎉 We are pleased to share that our paper on CoDeGraph has been accepted for publication in TMLR! 😄 Read the accepted version on OpenReview: https://openreview.net/forum?id=o2MRb5QZ34

Source code for the paper *On the Problem of Consistent Anomalies in Zero-Shot Industrial Anomaly Detection*.
## Introduction

Zero-shot image anomaly classification (AC) and anomaly segmentation (AS) play a crucial role in industrial quality control, where defects must be detected without prior training data. Current representation-based approaches rely on comparing patch features with nearest neighbors in unlabeled test images. However, these methods fail when faced with consistent anomalies—similar defects that consistently appear across multiple images—leading to poor AC/AS performance. We present Consistent-Anomaly Detection Graph (CoDeGraph), a novel algorithm that addresses this challenge by identifying and filtering consistent anomalies from similarity computations. Our key insight is that for industrial images, normal patches exhibit stable, gradually increasing similarity to other test images, whereas consistent-anomaly patches show abrupt spikes after exhausting a limited set of images with similar matches. We term this phenomenon ``neighbor-burnout'' and engineer a robust system to exploit it. CoDeGraph constructs an image-level graph, with images as nodes and edges linking those with shared consistent-anomaly patterns, using community detection to identify and filter out consistent-anomaly patches. To provide a theoretical explanation for this phenomenon, we develop a model grounded in Extreme Value Theory that explains why our approach is effective. Experimental results on MVTec AD using the ViT-L-14-336 backbone show 98.3\% AUROC for AC and AS performance of 66.8\% (+4.2\%) F1 and 68.1\% (+5.4\%) AP over state-of-the-art zero-shot methods. Additional experiments with the DINOv2 backbone further enhance segmentation, achieving a 69.1\% (+6.5\%) F1 and a 71.9\% (+9.2\%) AP, demonstrating the robustness of our approach across different architectures. [\[Link to paper on Openreview\]](https://openreview.net/forum?id=o2MRb5QZ34&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DTMLR%2FAuthors%23your-submissions))

<img src="viz/codegraph.jpg" alt="drawing" width="700px" height="400px"/>


## Requirements/Installation

- **Python**: 3.12

- **Installation**:
  1. Create a virtual environment:
     ```bash
     conda create --name codegraph python=3.12 
     conda activate codegraph
     ```
  2. Install dependencies (except faiss):
     ```bash
     pip install -r requirements.txt
     ```
  3. Install faiss using conda:
     ```bash
     conda install conda-forge::faiss
     ```

## Dataset Preparation

CoDeGraph supports zero-shot anomaly detection on MVTec AD, VisA, and LOCO datasets.

1. **Download Datasets**:
   - MVTec AD: [Official site](https://www.mvtec.com/company/research/datasets/mvtec-ad)
   - VisA: [Official site](https://github.com/VisA-Dataset)
   - LOCO: [Official site](https://www.mvtec.com/company/research/datasets/mvtec-loco)

2. **Preprocess Datasets**:
   - **MVTec AD**:
     ```bash
     python datasets/mvtec_preprocess.py
     ```
     Creates `mvtec_zero_shot/class_name/{test,gt/test}`.
   - **VisA**:
     ```bash
     python datasets/visa_preprocess.py
     ```
     Creates `visa_zero_shot/class_name/{test,gt/test}`.
   - **LOCO** (logical/structural splits):
     ```bash
     python datasets/loco_preprocess.py
     ```
     Creates `loco_logical/class_name/{test,gt/test}` and `loco_structural/class_name/{test,gt/test}`.

3. **Update Paths**:
   - Edit `source` in `mvtec_preprocess.py`, `visa_preprocess.py`, `loco_preprocess.py` to replace `Path.home() / "Documents/path/to/"` with your dataset directory.

## Project Structure

```
CoDeGraph
├── configs
│   ├── __init__.py        # Hyperparameters (e.g., CNST_PATCHES_PER_IMAGE, ALPHA)
│   └── cfg.yaml         # Config for dataset, backbone, and output
├── datasets
│   ├── loco.py            # LOCO dataset loader
│   ├── loco_preprocess.py # LOCO preprocessing (logical/structural)
│   ├── mvtec.py           # MVTec AD dataset loader
│   ├── mvtec_preprocess.py# MVTec preprocessing
│   ├── visa.py            # VisA dataset loader
│   ├── visa_preprocess.py # VisA preprocessing
├── models                 # Backbone models (loaded dynamically)
├── run_benchmark.py       # Computes evaluation metrics
├── run_graph_processor.py # Runs graph-based anomaly detection
└── utils
    ├── common.py          # Config loading and utilities
    ├── evalation_utils.py # Evaluation metrics (AUROC, F1, AP, AUPRO)
    ├── experiment_manager.py # Manages experiment outputs
    ├── graph_utils.py     # Graph construction and community detection
    ├── score_utils.py     # Anomaly score calculation
```

## Usage

### Inference
Run graph-based anomaly detection with:
```bash
python run_graph_processor.py --config configs/cfg.yaml
```
or 
```bash
python run_graph_processor.py --config configs/cfg.yaml --evaluate-all
```
to run all classes of selected dataset on cfg.yaml (MVTec or Visa).
- **Outputs**: Anomaly scores (`anomaly_scores.pt`), graphs (`graph/initial_graph.pt`), CLS tokens (`metadata/cls_tokens.pt`), metadata (`metadata/metadata.pt`).
- **Flags**:
  - `--draw`: Generate graph visualizations.
  - `--save`: Save intermediate results.
- **Config**: Edit `configs/cfg.yaml` for:
  - `dataset`: `mvtec_ad`, `visa`, `loco`.
  - `data_folder`: name of the folder resulted from mvtec_preprocess.py.
  - `class_name`: e.g., `metal_nut`, `pcb1`, `juice_bottle`.
  - `backbone_name`: e.g., `ViT-L-14-336`.
  - `r_list`: Receptive field sizes (e.g., `[1, 3, 5]`).

### Evaluation
Compute metrics (AUROC, F1, AP, AUPRO) with:
```bash
python run_benchmark.py --configs configs/seiko.yaml --class-names "metal_nut,bottle"
```
- **Outputs**: Metrics table for image-level (RsCIN) and pixel-level anomaly detection.
- **Config**: Same as above; `--class-names` for multiple classes.

## Citation

If you build on this work, please cite our paper:

```
@article{gia2025on,
title={On the Problem of Consistent Anomalies in Zero-Shot Industrial Anomaly Detection},
author={Tai Le Gia and Jaehyun Ahn},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2025},
url={https://openreview.net/forum?id=o2MRb5QZ34},
note={}
}
```

## License & Contact

- **License**: MIT
