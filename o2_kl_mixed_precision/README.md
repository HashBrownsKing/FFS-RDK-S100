# RDK S100 Pure-4D + 6-Block INT16 Mixed-Precision (`O2 + KL`) Release

## Contents
- `rdk_s100_tierC_O2_kl_hbm.tar.gz` — Tier C (`256x320, K=8`): 4 `.hbm` models (`M1`, `M2_fast_notail`, `M3_core`, `M4`)
- `rdk_s100_tierB_O2_kl_hbm.tar.gz` — Tier B (`384x512, K=6`): 4 `.hbm` models (`M1`, `M2_fast_notail`, `M3_core`, `M4`)
- `rdk_s100_tierA_O2_kl_hbm.tar.gz` — Tier A (`480x736, K=6`): 4 `.hbm` models (`M1`, `M2_fast_notail`, `M3_core`, `M4`)
- `SHA256SUMS.txt` — SHA-256 verification sums for all three tier archives
- `runtime/` — Updated C++ zero-copy UCP/DNN engine (`ffs_l1_engine.cpp`, supporting FP32 `notail` `geo_vol_raw` & `geo_feat`) + Python runner & live web viewer

## Key Properties
- **100% 6-block Phase-3 T1 INT16 region protection preserved** (`R1_B01`, `R2_B17`, `R3_B19/B21/B22/B24`, zero downgrade to INT8)
- **Cross-domain `n_calib=8 KL + asymmetric` calibration on `M2`** (`geo_vol_raw` cosine `0.9872-0.9901`)
- **`O2` zero-loss compilation** across all 12 subgraphs, **100.0% BPU coverage / 0 CPU fallback**
