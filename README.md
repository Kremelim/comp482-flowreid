# FlowReID — Person Re-Identification (CNN vs. ViT) & Multi-Object Flow Analytics

**COMP 482 Computer Vision — Project 2 (Term Project, Fall 2026)**  
**MEF University, Department of Computer Engineering**  
**Instructor:** Prof. Dr. Muhittin Gökmen

| Team Member | Student ID | Primary Contributions |
|---|---|---|
| **Kerem Ataç** | `042201043` | System architecture, RF-DETR/BoT-SORT integration, virtual gate counting, NiceGUI pipeline, OSNet tracklet stitching |
| **Yiğit Ahmet Turan** | `042201053` | Market-1501 data-hygiene split, from-scratch OSNet-x1.0 PyTorch module, 3-seed CNN/ViT Colab sweeps, ablations, L4 profiling |
| **Derin Yayımlı** | `042301094` | MOT17 detection/tracking evaluation, H1 & H2 hypothesis tests, Grad-CAM/Attention Rollout/PCA/t-SNE, 407-error taxonomy |

---

## Key Artifacts & Links

- **Notebook 1 (Market-1501 Re-ID Study, 13 Colab Runs):** [`notebooks/01_ReID_Training_Ablations_Analysis.ipynb`](notebooks/01_ReID_Training_Ablations_Analysis.ipynb)
- **Notebook 2 (MOT17 FlowReID Extension):** [`notebooks/02_FlowReID_MOT17_Extension.ipynb`](notebooks/02_FlowReID_MOT17_Extension.ipynb)
- **Trained Checkpoints & Colab Outputs (Google Drive):** [View-Only Shared Folder (`COMP482_P2_FlowReID_Outputs`)](https://drive.google.com/drive/folders/1AYBKpG9bIYaI28dmOYhIk8aG4hg7Ft6T)

---

## Overview

**FlowReID** pairs a controlled cross-architecture Person Re-Identification (Re-ID) study on **Market-1501** with an end-to-end detection, multi-object tracking, appearance tracklet stitching, and virtual gate-counting pipeline evaluated on **MOT17** static cameras (`MOT17-02`, `MOT17-04`, `MOT17-09`; 2,175 frames; 67 ground-truth gate crossings).

```mermaid
flowchart LR
    In["RTSP / Video (PyAV PTS + Ring Buffer)"] --> Guard["ORB+RANSAC Camera-Shift Guard (0.09 px MAE)"]
    Guard --> Det["RF-DETR Small@768 (0.617 AP, 44.1 FPS L4)"]
    Det --> Trk["BoT-SORT Multi-Object Tracker"]
    Trk --> ReID["OSNet-x1.0 Tracklet Stitcher (-8.5% IDSW)"]
    ReID --> Gate["Virtual Gate Counter (0.813 F1) + NiceGUI Dashboard"]
```

All Market-1501 backbones share an identical `256×128` crop resolution, `P×K` sampling (`P=16, K=4`), unified **BNNeck** head, joint **Label-Smoothed Cross-Entropy (`ε=0.1`) + Batch-Hard Triplet Loss (`m=0.3`)**, 40-epoch AdamW cosine budget, `torch.bfloat16` mixed precision on an **NVIDIA L4 (22.0 GB)** GPU, and strict **identity-disjoint splits**:
- **600 Train IDs** (`10,207` RAM-cached images)
- **151 Validation IDs** (`647` cross-camera queries / `2,073` gallery images — used exclusively for checkpoint & hyperparameter selection)
- **750 Held-Out Official Test IDs** (`3,368` queries / `15,913` gallery images excluding junk — evaluated once)

<p align="center">
  <img src="docs/final_results/web_figs/fig03_learning_curves.jpg" alt="Market-1501 Learning Curves across Models and Ablations" width="94%"/>
</p>

---

## Summary of Main Results (NVIDIA L4, `bfloat16`)

### 1. Market-1501 Cross-Architecture Benchmark (3 Seeds: `42, 123, 456`)

| Model (Architecture Family) | Params | Train Time | Lat. B1 (ms) | B64 Throughput (crops/s) | Test Rank-1 (%) | Test Rank-5 (%) | Test mAP (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **OSNet-x1.0** *(Scratch CNN, from-scratch PyTorch, 1 seed)* | 2.48M | 12.0 min | 23.08 | 2,007.9 | 56.80 | 78.03 | 35.75 |
| **ResNet-50 + BNNeck** *(Pretrained Stride-1 CNN, 3 seeds)* | 24.74M | 12.2 min | 10.07 | 1,838.4 | 80.67 ± 0.09 | 92.95 ± 0.03 | 60.40 ± 0.59 |
| **OSNet-x1.0** *(Pretrained CNN, 3 seeds)* | 2.48M | 11.6 min | 23.08 | **2,007.9** | 88.38 ± 0.49 | 96.31 ± 0.56 | 72.70 ± 0.43 |
| **ViT-B/16 + BNNeck** *(Pretrained Transformer, 3 seeds)* | 86.21M | 19.2 min | **8.30** | 1,192.7 | **93.78 ± 0.09** | **98.26 ± 0.05** | **84.85 ± 0.18** |

**Key Findings:**
- **Batch-Size Latency Inversion:** At `B=1`, `ViT-B/16` (`8.30 ms`) is 2.8× faster than `OSNet-x1.0` (`23.08 ms`) because fragmented multi-branch depthwise convolutions are kernel-launch bound at `B=1`. At `B=64` (batched tracking crops), `OSNet` achieves the highest throughput (`2,007.9 crops/s`).
- **Single-Factor Ablations (OSNet Seed 42):** ImageNet initialization adds **+31.12 pp Rank-1 / +36.45 pp mAP**; **Random Erasing** contributes **+4.68 pp mAP** (`72.20%` vs. `67.52%`); joint `CE + Triplet` outperforms ID-only (`−1.23 pp mAP`) and Triplet-only (`−0.76 pp mAP`).
- **Hypothesis H1 (Occlusion & Blur):** Under `50%` bottom occlusion, `ViT-B/16` retains **51.2%** of clean mAP (`43.44%`) vs. **28.2%** (`20.22%`) for `OSNet`. Under `σ=3.0 px` blur, `ViT-B/16` drops only `−8.85 pp` vs. `−15.49 pp` (`OSNet`) and `−21.98 pp` (`ResNet-50`).
- **Hypothesis H2 (Tracklet Pooling & Negative Result):** Unweighted mean tracklet pooling improves mAP by **+13.09 pp** (`OSNet`) to **+18.05 pp** (`ResNet-50`). However, top-50% Laplacian sharpness gating degrades accuracy by `−2.21` to `−5.74 pp` because background textures (pavement/bicycles) inflate sharpness variance while losing viewpoint diversity.
- **Failure Taxonomy:** Categorization of all **407** Rank-1 errors from pretrained OSNet attributes **52.1% (212)** to background/crop misalignment (supporting Kalayeh, Gökmen et al.'s SPReID [1]) and **17.2% (70)** to near-identical garments.

### 2. FlowReID End-to-End Extension on MOT17 Static Cameras (`NVIDIA L4`)

| Pipeline Configuration | Det AP@0.5 | L4 FPS | HOTA | IDF1 | MOTA | IDSW | Gate Err (%) | Gate F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-DETR Small (512) + ByteTrack | 0.564 | 50.8 | 36.66 | 40.86 | 31.73 | 244 | 17.9 | 0.685 |
| RF-DETR Small (512) + OC-SORT | 0.564 | 50.8 | 38.06 | 42.92 | 33.46 | 219 | 7.5 | 0.806 |
| RF-DETR Small (512) + BoT-SORT | 0.564 | 50.8 | 39.24 | 44.93 | 32.47 | 127 | 23.9 | 0.780 |
| RF-DETR Medium (576) + BoT-SORT | 0.581 | 46.7 | 38.88 | 43.58 | 31.10 | 112 | 35.8 | 0.764 |
| RF-DETR Small (768) + BoT-SORT | **0.617** | 44.1 | 40.10 | 45.15 | 34.09 | 130 | 19.4 | 0.793 |
| **RF-DETR Small (768) + BoT-SORT + OSNet Stitcher** | **0.617** | 44.1 | **40.60** | **46.05** | **34.10** | **119** | **16.4** | **0.813** |

Integrating trained `OSNet-x1.0` embeddings (`Δt ≤ 2.0s`, kinematic gate `≤ 220Δt + 60 px`, `cosine ≥ 0.72`) executed **22 track merges**, cutting IDSW by **8.5%** (`130 → 119`) and raising directional gate-counting **F1 to 0.813**.

---

## Repository Structure

```text
comp482-flowreid/
├── configs/                  # Pipeline config & machine hardware profiles (laptop, pc, cpu)
├── notebooks/
│   ├── 01_ReID_Training_Ablations_Analysis.ipynb   # Self-contained Market-1501 Re-ID study
│   └── 02_FlowReID_MOT17_Extension.ipynb           # Self-contained MOT17 FlowReID extension
├── docs/
│   └── final_results/        # Raw CSV/JSON summaries & plots from Colab runs
├── src/flowreid/
│   ├── analytics/            # Directional gate counting, ignore zones, ORB+RANSAC camera-shift guard
│   ├── detect/               # NMS-free RF-DETR wrapper & mock test detector
│   ├── live/                 # Multi-threaded live camera ingest & worker loop
│   ├── sources/              # PyAV PTS-accurate video source & RTSP live stream source
│   ├── ui/                   # NiceGUI browser dashboard & scene geometry editor
│   ├── processing.py         # Shared frame processor (detect -> track -> stitch -> count)
│   └── cli.py                # CLI entrypoints (`flowreid ui`, `run`, `detect`, `mot17`)
├── tests/                    # Automated unit test suite (92 fast tests passing)
└── pyproject.toml            # Python 3.12 + uv project specification
```

---

## Reproducibility & Local Setup

### Reproducing Colab Experiments
1. Open [`notebooks/01_ReID_Training_Ablations_Analysis.ipynb`](notebooks/01_ReID_Training_Ablations_Analysis.ipynb) in Google Colab (`Runtime -> NVIDIA L4`), upload/mount `Market-1501-v15.09.15.zip`, and run Cells 1–10 sequentially (the notebook unpacks images to `/content/market1501` and caches crops in RAM for fast training).
2. Open [`notebooks/02_FlowReID_MOT17_Extension.ipynb`](notebooks/02_FlowReID_MOT17_Extension.ipynb) in Google Colab (`NVIDIA L4`), pointing `CKPT_PATH` to the trained `osnet_x1_0_pretrained_seed42_best.pt` checkpoint from Notebook 1 (or our [Google Drive Weights](https://drive.google.com/drive/folders/1AYBKpG9bIYaI28dmOYhIk8aG4hg7Ft6T)), and run Cells 1–7.

### Local CLI, Live UI & Unit Tests (Python 3.12 + `uv`)
```powershell
uv sync
uv run pytest                  # 92 fast unit tests (no GPU or datasets required)
uv run flowreid check --machine laptop --detector
uv run flowreid ui --machine laptop
```

---

## Data Hygiene, Ethics & Licensing
- **Dataset Governance:** DukeMTMC-reID is strictly excluded on ethical grounds. Only Market-1501 and MOT17 static sequences (`CC BY-NC-SA 3.0`) are evaluated.
- **No Facial Recognition:** All experiments rely exclusively on full-body appearance and foot-anchor trajectory geometry.
- **Permissive Dependencies:** All source libraries (`PyTorch`, `timm`, `rfdetr`, `supervision`, `trackers`, `nicegui`, `OpenCV`) use MIT, Apache-2.0, or BSD licenses (zero AGPL/Hippocratic dependencies).

---

## References
1. M. M. Kalayeh, E. Basaran, M. Gökmen, M. E. Kamasak, and M. Shah, *"Human semantic parsing for person re-identification,"* CVPR 2018.
2. E. Basaran, M. Gökmen, and M. E. Kamasak, *"An efficient framework for visible–infrared cross modality person re-identification,"* Signal Processing: Image Communication, vol. 87, 2020.
3. L. Zheng et al., *"Scalable person re-identification: A benchmark,"* ICCV 2015.
4. K. Zhou et al., *"Omni-scale feature learning for person re-identification,"* ICCV 2019.
5. H. Luo et al., *"Bag of tricks and a strong baseline for deep person re-identification,"* CVPRW 2019.
6. A. Dosovitskiy et al., *"An image is worth 16×16 words: Transformers for image recognition at scale,"* ICLR 2021.
7. A. Milan et al., *"MOT16: A benchmark for multi-object tracking,"* arXiv:1603.00831, 2016.
8. N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, *"BoT-SORT: Robust associations multi-pedestrian tracking,"* arXiv:2206.14651, 2022.
