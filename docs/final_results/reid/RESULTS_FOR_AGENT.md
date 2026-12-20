# Notebook 1 — Market-1501 Re-ID Results Summary
- **GPU:** NVIDIA L4 (22.0 GB), PyTorch 2.14.1+cu130, AMP `torch.bfloat16`
- **Split:** 600 train IDs (10207 imgs) / 151 val IDs (647 q, 2073 g) / 750 test IDs (3368 q, 15913 g)

## Main 3-Seed Results (Test Set)
| Model                                       |   Params (M) |   Train Time (s) |   Latency B1 (ms) |   Throughput (crops/s) | Test Rank-1 (%)   | Test Rank-5 (%)   | Test mAP (%)   |
|:--------------------------------------------|-------------:|-----------------:|------------------:|-----------------------:|:------------------|:------------------|:---------------|
| OSNet-x1.0 (Pretrained, CNN)                |        2.478 |            695.1 |            23.08  |                 2007.9 | 88.38 ± 0.49      | 96.31 ± 0.56      | 72.70 ± 0.43   |
| ResNet-50 + BNNeck (Pretrained, CNN)        |       24.741 |            733.4 |            10.066 |                 1838.4 | 80.67 ± 0.09      | 92.95 ± 0.03      | 60.40 ± 0.59   |
| ViT-B/16 + BNNeck (Pretrained, Transformer) |       86.209 |           1152.1 |             8.303 |                 1192.7 | 93.78 ± 0.09      | 98.26 ± 0.05      | 84.85 ± 0.18   |

## All 13 Runs (Validation & Test)
| run_name                       | arch     | pretrained   | loss_mode    | random_erasing   |   seed |   params_M |   train_time_s |   latency_b1_ms |   best_epoch |   val_rank1 |   val_mAP |   test_rank1 |   test_rank5 |   test_mAP |
|:-------------------------------|:---------|:-------------|:-------------|:-----------------|-------:|-----------:|---------------:|----------------:|-------------:|------------:|----------:|-------------:|-------------:|-----------:|
| osnet_scratch_s42              | osnet    | False        | id+triplet   | True             |     42 |      2.478 |         721.65 |          23.08  |           40 |       72.49 |     59.35 |        56.8  |        78.03 |      35.75 |
| osnet_pretrained_s42           | osnet    | True         | id+triplet   | True             |     42 |      2.478 |         694.83 |          23.08  |           40 |       92.43 |     87.71 |        87.92 |        95.67 |      72.2  |
| osnet_pretrained_s123          | osnet    | True         | id+triplet   | True             |    123 |      2.478 |         695.33 |          23.08  |           40 |       92.74 |     87.46 |        88.33 |        96.67 |      72.93 |
| osnet_pretrained_s456          | osnet    | True         | id+triplet   | True             |    456 |      2.478 |         695.25 |          23.08  |           40 |       93.66 |     88.3  |        88.9  |        96.59 |      72.98 |
| resnet50_pretrained_s42        | resnet50 | True         | id+triplet   | True             |     42 |     24.741 |         747.14 |          10.066 |           35 |       88.41 |     79.15 |        80.76 |        92.93 |      59.77 |
| resnet50_pretrained_s123       | resnet50 | True         | id+triplet   | True             |    123 |     24.741 |         726.49 |          10.066 |           40 |       87.17 |     79.08 |        80.67 |        92.99 |      60.93 |
| resnet50_pretrained_s456       | resnet50 | True         | id+triplet   | True             |    456 |     24.741 |         726.44 |          10.066 |           40 |       88.72 |     79.93 |        80.58 |        92.93 |      60.49 |
| vit_b16_pretrained_s42         | vit_b16  | True         | id+triplet   | True             |     42 |     86.209 |        1157.32 |           8.303 |           40 |       95.83 |     93.73 |        93.88 |        98.31 |      84.95 |
| vit_b16_pretrained_s123        | vit_b16  | True         | id+triplet   | True             |    123 |     86.209 |        1154.08 |           8.303 |           40 |       95.21 |     93.23 |        93.76 |        98.22 |      84.96 |
| vit_b16_pretrained_s456        | vit_b16  | True         | id+triplet   | True             |    456 |     86.209 |        1144.81 |           8.303 |           40 |       96.29 |     93.74 |        93.71 |        98.25 |      84.65 |
| ablation_loss_id_only_s42      | osnet    | True         | id_only      | True             |     42 |      2.478 |         717.53 |          23.08  |           40 |       91.96 |     85.01 |        88.27 |        96.14 |      70.98 |
| ablation_loss_triplet_only_s42 | osnet    | True         | triplet_only | True             |     42 |      2.478 |         719.49 |          23.08  |           40 |       92.43 |     87.14 |        87.02 |        95.55 |      71.45 |
| ablation_aug_no_re_s42         | osnet    | True         | id+triplet   | False            |     42 |      2.478 |         688.72 |          23.08  |           40 |       92.58 |     85.67 |        85.72 |        94.6  |      67.52 |

## Cosine Similarity Separation
{
  "Scratch OSNet": {
    "pos_mean": 0.4576,
    "neg_mean": 0.0132,
    "gap": 0.4444
  },
  "Pretrained OSNet": {
    "pos_mean": 0.5394,
    "neg_mean": 0.015,
    "gap": 0.5244
  },
  "Pretrained ViT-B/16": {
    "pos_mean": 0.5306,
    "neg_mean": 0.0137,
    "gap": 0.5169
  }
}

## Failure Category Breakdown (OSNet Test Rank-1 Errors)
{
  "Background / Crop Ambiguity": 212,
  "Similar Clothing": 70,
  "Occlusion / Viewpoint Change": 54,
  "Illumination / Camera Shift": 53,
  "Low-Res / Blur": 18
}

## Hypothesis H1 (Occlusion & Blur)
{
  "occlusion": {
    "OSNet-x1.0": [
      {
        "frac": 0.0,
        "rank1": 87.8,
        "mAP": 71.73
      },
      {
        "frac": 0.2,
        "rank1": 77.38,
        "mAP": 58.84
      },
      {
        "frac": 0.35,
        "rank1": 63.21,
        "mAP": 44.88
      },
      {
        "frac": 0.5,
        "rank1": 29.63,
        "mAP": 20.22
      }
    ],
    "ResNet-50": [
      {
        "frac": 0.0,
        "rank1": 80.4,
        "mAP": 59.11
      },
      {
        "frac": 0.2,
        "rank1": 70.1,
        "mAP": 47.75
      },
      {
        "frac": 0.35,
        "rank1": 60.36,
        "mAP": 38.96
      },
      {
        "frac": 0.5,
        "rank1": 40.41,
        "mAP": 23.22
      }
    ],
    "ViT-B/16": [
      {
        "frac": 0.0,
        "rank1": 93.85,
        "mAP": 84.77
      },
      {
        "frac": 0.2,
        "rank1": 89.22,
        "mAP": 76.58
      },
      {
        "frac": 0.35,
        "rank1": 82.66,
        "mAP": 67.57
      },
      {
        "frac": 0.5,
        "rank1": 58.4,
        "mAP": 43.44
      }
    ]
  },
  "blur": {
    "OSNet-x1.0": [
      {
        "radius": 0.0,
        "rank1": 87.8,
        "mAP": 71.73
      },
      {
        "radius": 1.0,
        "rank1": 87.47,
        "mAP": 72.04
      },
      {
        "radius": 2.0,
        "rank1": 84.32,
        "mAP": 67.76
      },
      {
        "radius": 3.0,
        "rank1": 73.43,
        "mAP": 56.24
      }
    ],
    "ResNet-50": [
      {
        "radius": 0.0,
        "rank1": 80.4,
        "mAP": 59.11
      },
      {
        "radius": 1.0,
        "rank1": 80.73,
        "mAP": 59.86
      },
      {
        "radius": 2.0,
        "rank1": 74.58,
        "mAP": 53.68
      },
      {
        "radius": 3.0,
        "rank1": 54.04,
        "mAP": 37.13
      }
    ],
    "ViT-B/16": [
      {
        "radius": 0.0,
        "rank1": 93.85,
        "mAP": 84.77
      },
      {
        "radius": 1.0,
        "rank1": 93.79,
        "mAP": 84.87
      },
      {
        "radius": 2.0,
        "rank1": 92.73,
        "mAP": 82.73
      },
      {
        "radius": 3.0,
        "rank1": 88.87,
        "mAP": 75.92
      }
    ]
  }
}

## Hypothesis H2 (Tracklet Pooling & Quality Gating)
{
  "OSNet-x1.0": {
    "single_frame": {
      "rank1": 85.69,
      "mAP": 74.71
    },
    "mean_pool": {
      "rank1": 93.32,
      "mAP": 87.8
    },
    "quality_gated": {
      "rank1": 90.85,
      "mAP": 83.71
    }
  },
  "ResNet-50": {
    "single_frame": {
      "rank1": 75.94,
      "mAP": 62.58
    },
    "mean_pool": {
      "rank1": 88.22,
      "mAP": 80.63
    },
    "quality_gated": {
      "rank1": 85.09,
      "mAP": 74.89
    }
  },
  "ViT-B/16": {
    "single_frame": {
      "rank1": 92.7,
      "mAP": 85.73
    },
    "mean_pool": {
      "rank1": 96.57,
      "mAP": 93.54
    },
    "quality_gated": {
      "rank1": 95.77,
      "mAP": 91.33
    }
  }
}