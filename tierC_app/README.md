# Fast-FoundationStereo Tier C (`256×320`) RDK S100 端到端部署工程

本目录为地瓜派 RDK S100（Nash-e BPU，`UCP 3.13.6` / `4.7.5 HBRT`）可直接运行的 Tier C 端到端立体匹配推理程序，串联全部 4 个 `.hbm` 模型（`M1_featurenet → M2_costnet → 8×M3_refine_E2_step → M4_upsample`）。

## 目录结构（板端路径 `/root/ffs_tierC_deploy`）
- `ffs_tierC_runtime.py`：核心 BPU 推理类 `FFSTierCS100` 与命令行工具
- `run_tierC_demo.sh`：一键端到端推理 + 帧率与精度验收脚本
- `models/`：软链接指向 `/root/ffs_hbm/tierC/` 下的 4 个 Tier C `.hbm` 模型
- `samples/`：3 组 Middlebury-Q 真实双目测试样本（`Adirondack`、`ArtL`、`Teddy`）
- `outputs/`：推理产出的视差 `.npy`、双目彩色视差可视化图 `*_vis.png` 及指标汇总 `tierC_e2e_results.json`

## 快速运行

### 1. 一键跑通 3 组内置双目样本（含耗时与精度统计）
```bash
cd /root/ffs_tierC_deploy
./run_tierC_demo.sh
```

### 2. 单对自定义双目图像推理
```bash
python3 /root/ffs_tierC_deploy/ffs_tierC_runtime.py \
  --model-dir /root/ffs_tierC_deploy/models \
  --left /path/to/left.png \
  --right /path/to/right.png \
  --out /root/ffs_tierC_deploy/outputs
```

### 3. Python 代码集成示例（接入双目相机 / ROS2）
```python
import cv2
from ffs_tierC_runtime import FFSTierCS100

engine = FFSTierCS100(model_dir="/root/ffs_tierC_deploy/models", iters=8)
left_bgr = cv2.imread("left.png")
right_bgr = cv2.imread("right.png")
disp_orig, disp_256x320, timings = engine.infer_images(left_bgr, right_bgr)
print(f"BPU E2E: {timings['bpu_e2e_ms']:.2f} ms ({timings['bpu_fps']:.2f} FPS)")
```
