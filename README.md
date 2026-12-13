# RDK S100 (.hbm) 部署整理包说明

本目录整理自 `FFS_Deploy/outputs/outputs_phase4_3/s100_hbm_release/`（OpenExplorer v3.7.0 / HBDK 4.7.5，`--march nash-e`，12/12 全量 0 CPU 回退），已剔除板端运行不需要的 `.html`/`.json` 离线分析报告（约 91 MB），仅保留板端推理必需的 `.hbm` 模型、量化/编译配置、校验清单及一键测速脚本。

## 目录结构

- `tierC/`：Tier C (`256×320`) 4 个 `.hbm`（未压缩 74.65 MB）+ `configs/`（**首选实时上板包**，离线 1.5× 预估 17.24 FPS）
- `tierB/`：Tier B (`384×512`) 4 个 `.hbm`（未压缩 158.09 MB）+ `configs/`（主力高清包）
- `tierA/`：Tier A (`480×736`) 4 个 `.hbm`（未压缩 215.53 MB）+ `configs/`（高分测速包）
- `manifest.json`：12 个 `.hbm` 文件的体积与 SHA-256 清单
- `SHA256SUMS.txt`：Linux `sha256sum -c` 标准校验文件
- `run_perf.sh`：板端 `hrt_model_exec perf` 一键校验与测速脚本
- `archives/`：已压缩的 `.tar.gz` 发布包（Linux 板端 `tar -xzf` 直接解压）：
  - `rdk_s100_tierC_hbm.tar.gz` — **15.36 MB**
  - `rdk_s100_tierB_hbm.tar.gz` — **18.15 MB**
  - `rdk_s100_tierA_hbm.tar.gz` — **24.53 MB**
  - `rdk_s100_all_tiers_hbm.tar.gz` — **58.04 MB**（三档全套）

## 板端运行步骤（建议存放于 `/root/ffs_hbm`，`/` 剩余 33 GB）

```bash
mkdir -p /root/ffs_hbm && cd /root/ffs_hbm
tar -xzf rdk_s100_tierC_hbm.tar.gz   # 或 rdk_s100_all_tiers_hbm.tar.gz
chmod +x run_perf.sh
./run_perf.sh tierC 100              # 自动校验 SHA256 并运行 hrt_model_exec perf
```
