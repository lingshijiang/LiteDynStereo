# 🚀 LiteDynStereo

LiteDynStereo is an efficient dual-branch stereo matching network with dynamic iteration skipping. It is designed to reduce redundant recurrent computation in simple scenes while preserving the accuracy advantage of monocular-prior-guided stereo matching in challenging regions.

The method builds on a dual-branch framework that combines monocular structural priors from DepthAnythingV2 with stereo geometric cost representations. During inference, LiteDynStereo monitors disparity convergence and scene complexity, then adaptively skips redundant basic stereo updates and switches to error-guided cross-modal refinement.

## 🤗 Highlights

1. LiteDynStereo introduces dynamic iteration skipping for stereo matching.
2. Error-guided cross-modal fusion strengthens refinement in ambiguous regions.
3. Adaptive threshold calibration adjusts early exit to scene complexity.
4. The model reduces FLOPs by about 21% compared with MonSter.
5. It achieves 0.370 EPE on SceneFlow and 1.54% D1-all on KITTI 2015.

## 🏆 Main Results

Scene Flow Things-Test:

| Method | EPE (px) | Inference Time (ms) |
| --- | ---: | ---: |
| GwcNet | 0.815 | 320 |
| LEAStereo | 0.792 | 300 |
| IGEV-Stereo | 0.443 | 370 |
| MonSter | 0.377 | 781 |
| LiteDynStereo | 0.370 | 678 |

KITTI 2012/2015:

| Method | KITTI 2012 Out-3 All (%) | KITTI 2015 D1-all (%) | FLOPs (T) | Time (ms) | HPES |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonSter | 1.09 | 1.41 | 9.518 | 702 | 27.44 |
| MoCha-Stereo | 1.36 | 1.53 | 6.844 | 2132 | 17.11 |
| UniTT-Stereo | 1.25 | 1.47 | 12.772 | 1149 | 17.76 |
| DEFOM-Stereo | 1.18 | 1.41 | 9.241 | 618 | 29.68 |
| LiteDynStereo | 1.22 | 1.54 | 7.490 | 629 | 29.92 |

Compared with MonSter, LiteDynStereo reduces FLOPs by about 21% while maintaining competitive disparity accuracy.

## 🌈 Method Overview

LiteDynStereo follows a two-stage inference pipeline.

<p align="center">
  <img src="assets/Figure_2.png" width="95%" alt="LiteDynStereo Framework">
</p>

First, it performs dual-branch representation initialization. The monocular branch extracts relative depth priors and multi-scale structural features using a frozen DepthAnythingV2 backbone. The stereo branch constructs geometric cost representations from binocular correspondence and regresses an initial disparity estimate. A global scale-shift alignment maps monocular depth into a disparity-consistent space before refinement.

Second, LiteDynStereo performs dynamic mutual-guidance refinement. After a minimum number of basic stereo updates, the model measures the global disparity convergence speed. If the prediction has converged under an adaptive threshold, the remaining redundant basic updates are skipped and the model enters cross-modal refinement. The refinement stage uses reprojection-error-guided feature interaction to improve difficult regions such as occlusions, weak textures, repetitive patterns, and thin structures.

## ⚙️ Installation

The experiments in the paper were conducted with PyTorch and HuggingFace Accelerate on NVIDIA RTX 3090 GPUs.

```bash
conda create -n litedynstereo python=3.8
conda activate litedynstereo

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install tqdm scipy opencv-python scikit-image tensorboard matplotlib
pip install timm==0.6.13
pip install accelerate==1.0.1
pip install gradio_imageslider gradio==4.29.0
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
```

## ✈️ Pretrained Weights

LiteDynStereo uses DepthAnythingV2 as the monocular prior extractor. Download the corresponding DepthAnythingV2 checkpoint and place it under `pretrained/`.

Expected path for the default ViT-Large encoder:

```text
pretrained/depth_anything_v2_vitl.pth
```

LiteDynStereo model checkpoints will be released separately. When available, place them under `pretrained/` or pass their path with `--restore_ckpt`.

## 📝 Datasets

The experiments use the following public stereo benchmarks:

- Scene Flow FlyingThings3D, Monkaa, and Driving subsets
- KITTI 2012
- KITTI 2015

Dataset paths are configured in `core/stereo_datasets.py` and the YAML files under `config/`. Please update these paths according to your local directory layout before training or evaluation.

## 🎬 Evaluation

Evaluate a checkpoint on Scene Flow:

```bash
python evaluate_stereo.py \
  --restore_ckpt ./pretrained/litedynstereo_sceneflow.pth \
  --dataset sceneflow \
  --valid_iters 32 \
  --encoder vitl
```

Evaluate on KITTI:

```bash
python evaluate_stereo.py \
  --restore_ckpt ./pretrained/litedynstereo_kitti.pth \
  --dataset kitti \
  --valid_iters 32 \
  --encoder vitl
```

Useful dynamic inference options:

```bash
--fixed_mix_iters 7
--min_basic_iters 10
--base_convergence_thresh 0.05
--baseline_var 71.47
```

## ✏️ Training

Pretrain on Scene Flow:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch train_sceneflow.py
```

Fine-tune on KITTI:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch train_kitti.py
```

## 📤 Submission / Saving Disparities

Generate disparity maps for submission or visualization:

```bash
python save_disp.py \
  --restore_ckpt ./pretrained/litedynstereo_kitti.pth \
  --left_imgs "path/to/left/*.png" \
  --right_imgs "path/to/right/*.png" \
  --output_directory ./outputs/kitti
```

## 🔬 Ablation Summary

| Variant | Dynamic Scheduling | Error-Guided Fusion | Adaptive Calibration | EPE (px) | FLOPs (T) | Runtime (s) |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| Baseline (MonSter) | No | No | No | 0.377 | 10.373 | 0.781 |
| + Error-guided fusion | No | Yes | No | 0.366 | 10.373 | 0.779 |
| + Fixed-threshold early exit | Yes | Yes | No | 0.372 | 8.110 | 0.662 |
| Full LiteDynStereo | Yes | Yes | Yes | 0.370 | 8.177 | 0.678 |

These results show that error-guided fusion improves matching accuracy, dynamic scheduling removes redundant recurrent computation, and adaptive calibration improves the balance between early exit and reliable refinement.

## 📚 Citation

If you find this project useful, please consider citing:

```bibtex
@article{yan2026litedynstereo,
  title   = {LiteDynStereo: Efficient Stereo Matching Network with Dynamic Iteration Skipping},
  author  = {Yan, RongHuan and Tian, Weixin and Matthew, Kaggwa},
  journal = {Manuscript},
  year    = {2026}
}
```

## 🙏 Acknowledgements

This project is developed based on the strong foundation of MonSter and related stereo matching works, including RAFT-Stereo, IGEV, and DepthAnythingV2. We thank the authors of these projects and the creators of the Scene Flow and KITTI datasets for making their resources publicly available.
