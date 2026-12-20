# Notebook 2 — FlowReID MOT17 Extension Results Summary
- **GPU:** NVIDIA L4

## Detection Resolution & Size Ablation (MOT17-02, 04, 09)
| model             |   resolution |   params_M |   ms_p50 |   ms_p95 |   fps_equiv |     ap |   best_thr |   best_prec |   best_rec |   best_f1 |
|:------------------|-------------:|-----------:|---------:|---------:|------------:|-------:|-----------:|------------:|-----------:|----------:|
| rfdetr_small_512  |          512 |      32.11 |    19.69 |    21.52 |        50.8 | 0.5644 |        0.2 |      0.7661 |     0.5344 |    0.6296 |
| rfdetr_small_768  |          768 |      32.6  |    22.7  |    23.72 |        44.1 | 0.6173 |        0.2 |      0.7947 |     0.5722 |    0.6654 |
| rfdetr_medium_512 |          576 |      33.69 |    21.43 |    23.17 |        46.7 | 0.5812 |        0.2 |      0.7876 |     0.539  |    0.64   |

## Tracker & Gate-Counting Ablation (67 GT Crossings)
| config                     | detector          | tracker   |   HOTA |   DetA |   AssA |   IDF1 |   MOTA |   IDSW |   gate_err_no_filter_% |   gate_err_sizejump_% |   gate_prec |   gate_rec |   gate_f1 |
|:---------------------------|:------------------|:----------|-------:|-------:|-------:|-------:|-------:|-------:|-----------------------:|----------------------:|------------:|-----------:|----------:|
| rfdetr_small_512_bytetrack | rfdetr_small_512  | bytetrack |  36.66 |  32.06 |  42.26 |  40.86 |  31.73 |    244 |                   22.4 |                  17.9 |       0.633 |      0.746 |     0.685 |
| rfdetr_small_512_ocsort    | rfdetr_small_512  | ocsort    |  38.06 |  31.32 |  46.43 |  42.92 |  33.46 |    219 |                    0   |                   7.5 |       0.839 |      0.776 |     0.806 |
| rfdetr_small_512_botsort   | rfdetr_small_512  | botsort   |  39.24 |  30.46 |  50.72 |  44.93 |  32.47 |    127 |                   23.9 |                  23.9 |       0.902 |      0.687 |     0.78  |
| rfdetr_small_768_botsort   | rfdetr_small_768  | botsort   |  40.1  |  31.98 |  50.47 |  45.15 |  34.09 |    130 |                   13.4 |                  19.4 |       0.889 |      0.716 |     0.793 |
| rfdetr_medium_512_botsort  | rfdetr_medium_512 | botsort   |  38.88 |  29.68 |  51.16 |  43.58 |  31.1  |    112 |                   35.8 |                  35.8 |       0.977 |      0.627 |     0.764 |

## Cross-Notebook Re-ID Tracklet Stitching (OSNet-x1.0)
{
  "merges": 22,
  "HOTA": 40.6,
  "IDF1": 46.05,
  "MOTA": 34.1,
  "IDSW": 119,
  "gate_err_pct": 16.4,
  "gate_f1": 0.813
}

## Camera-Shift Benchmark (MOT17-09 + 25 px Shift)
- ORB + RANSAC MAE: 0.09 px
- Phase Correlation MAE: 0.07 px