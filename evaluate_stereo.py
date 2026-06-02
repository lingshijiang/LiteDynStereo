from __future__ import print_function, division
import sys
sys.path.append('core')
import os
import argparse
import time
import logging
import csv
import numpy as np
import torch
from tqdm import tqdm
from itertools import product
from core.litedynstereo import LiteDynStereo
try:
    from thop import profile as thop_profile, clever_format
    HAS_THOP = True
except ImportError:
    HAS_THOP = False
try:
    from torch.cuda.amp import autocast
except:
    # dummy autocast for PyTorch < 1.6
    class autocast:
        def __init__(self, enabled):
            pass
        def __enter__(self):
            pass
        def __exit__(self, *args):
            pass

import core.stereo_datasets as datasets
from core.utils.utils import InputPadder
from PIL import Image
import torch.nn.functional as F

class NormalizeTensor(object):
    """Normalize a tensor by given mean and std."""
    
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean)
        self.std = torch.tensor(std)
    
    def __call__(self, tensor):
        """
        Args:
            tensor (Tensor): Tensor image of size (C, H, W) to be normalized.
            
        Returns:
            Tensor: Normalized Tensor image.
        """
        # Ensure mean and std have the same number of channels as the input tensor
        Device = tensor.device
        self.mean = self.mean.to(Device)
        self.std = self.std.to(Device)

        # Normalize the tensor
        if self.mean.ndimension() == 1:
            self.mean = self.mean[:, None, None]
        if self.std.ndimension() == 1:
            self.std = self.std[:, None, None]

        return (tensor - self.mean) / self.std
    

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class _ForwardWrapper(torch.nn.Module):
    """把 model(left, right, **kwargs) 包成只接受 (left, right) 的形式，供 thop 使用。"""
    def __init__(self, model, **fixed_kwargs):
        super().__init__()
        self.model = model
        self.fixed_kwargs = fixed_kwargs

    def forward(self, left, right):
        return self.model(left, right, **self.fixed_kwargs)


def _get_base_model(model):
    return model.module if hasattr(model, 'module') else model


def set_dynamic_hparams(model, min_basic_iters, base_convergence_thresh, baseline_var=None):
    base_model = _get_base_model(model)
    base_model.args.min_basic_iters = int(min_basic_iters)
    base_model.args.base_convergence_thresh = float(base_convergence_thresh)
    if baseline_var is not None:
        base_model.args.baseline_var = float(baseline_var)
        if hasattr(base_model, 'set_baseline_var'):
            base_model.set_baseline_var(baseline_var)


def run_validation_by_name(model, dataset_name, iters=32, mixed_prec=False):
    if dataset_name == 'eth3d':
        return validate_eth3d(model, iters=iters, mixed_prec=mixed_prec)
    if dataset_name == 'kitti':
        return validate_kitti(model, iters=iters, mixed_prec=mixed_prec)
    if dataset_name in [f"middlebury_{s}" for s in 'FHQ']:
        return validate_middlebury(model, iters=iters, split=dataset_name[-1], mixed_prec=mixed_prec)
    if dataset_name == 'sceneflow':
        return validate_sceneflow(model, iters=iters, mixed_prec=mixed_prec)
    if dataset_name == 'vkitti':
        return validate_vkitti(model, iters=iters, mixed_prec=mixed_prec)
    if dataset_name == 'driving':
        return validate_driving(model, iters=iters, mixed_prec=mixed_prec)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_eval_dataset_by_name(dataset_name):
    aug_params = {}
    if dataset_name == 'eth3d':
        return datasets.ETH3D(aug_params)
    if dataset_name == 'kitti':
        return datasets.KITTI(aug_params, image_set='training')
    if dataset_name in [f"middlebury_{s}" for s in 'FHQ']:
        return datasets.Middlebury(aug_params, split=dataset_name[-1])
    if dataset_name == 'sceneflow':
        return datasets.SceneFlowDatasets(dstype='frames_finalpass', things_test=True)
    if dataset_name == 'vkitti':
        return datasets.VKITTI2(aug_params)
    if dataset_name == 'driving':
        return datasets.DrivingStereo(aug_params, image_set='cloudy')
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_fixed_mix_iters(model):
    return int(getattr(_get_base_model(model).args, 'fixed_mix_iters', 7))


@torch.no_grad()
def collect_runtime_flops_stats(model, dataset, iters=32, max_samples=None, convergence_thresh=0.05, min_basic_iters=10, fixed_mix_iters=7, verbose=True):
    model.eval()
    base = _get_base_model(model)

    sample_img = dataset[0][1]
    C, H, W = sample_img.shape
    H_pad = (H + 31) // 32 * 32
    W_pad = (W + 31) // 32 * 32
    input_size = (1, C, H_pad, W_pad)

    if verbose:
        print(f"\n[FLOPs on Dataset]  分辨率={H}×{W}（pad→{H_pad}×{W_pad}）  iters={iters}")
        print(f"  数据集大小: {len(dataset)} 张"
              + (f"，本次只跑前 {max_samples} 张" if max_samples else "，全量测量"))
        print(f"  复杂度信号: mean(|delta_disp|)  阈值: {convergence_thresh:.4f} px  最少basic轮次: {min_basic_iters}")

    thop_flops_g = None
    thop_params_str = None
    if HAS_THOP:
        import copy
        rand_left = torch.randint(0, 256, input_size, dtype=torch.float32).cuda()
        rand_right = torch.randint(0, 256, input_size, dtype=torch.float32).cuda()
        model_copy = copy.deepcopy(base).cuda()
        try:
            wrapper = _ForwardWrapper(model_copy, iters=iters, test_mode=True)
            macs, params = thop_profile(wrapper, inputs=(rand_left, rand_right), verbose=False)
            flops = macs * 2
            flops_str, params_str = clever_format([flops, params], "%.3f")
            thop_flops_g = flops / 1e9
            thop_params_str = params_str
            if verbose:
                print(f"  thop参考(单次前向)              FLOPs={flops_str} ({thop_flops_g:.6f} GFlops)  Params={params_str}")
        except Exception as e:
            if verbose:
                print(f"  当前动态前向                    测量出错: {e}")
        finally:
            del model_copy
            torch.cuda.empty_cache()

    max_basic_calls = max(iters - fixed_mix_iters, 0)
    runtime_counter = {"flops": 0.0}
    flop_handles = _attach_runtime_flop_hooks(base, runtime_counter)
    stats = {
        "disp_speeds": [],
        "triggered_samples": 0,
        "trigger_steps": [],
        "sample_basic_calls": [],
        "saved_basic_calls": [],
        "total_basic_calls": 0,
        "sample_runtime_flops": [],
    }
    sample_state = {
        "basic_calls": 0,
        "triggered": False,
        "trigger_step": None,
    }

    def _basic_hook(module, args, output):
        delta_disp = output[2]
        speed = torch.abs(delta_disp).mean().item()
        sample_state["basic_calls"] += 1
        stats["total_basic_calls"] += 1
        stats["disp_speeds"].append(speed)

    handle = base.update_block.register_forward_hook(_basic_hook)
    n_samples = min(max_samples, len(dataset)) if max_samples else len(dataset)
    if verbose:
        print(f"\n  正在推理 {n_samples} 张图片统计提前切换情况...")

    for idx in range(n_samples):
        sample_state["basic_calls"] = 0
        sample_state["triggered"] = False
        sample_state["trigger_step"] = None

        item = dataset[idx]
        image1 = item[1][None].cuda()
        image2 = item[2][None].cuda()
        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)
        runtime_counter["flops"] = 0.0
        model(image1, image2, iters=iters, test_mode=True)
        stats["sample_runtime_flops"].append(runtime_counter["flops"])

        actual_basic_calls = sample_state["basic_calls"]
        stats["sample_basic_calls"].append(actual_basic_calls)
        saved_calls = max(max_basic_calls - actual_basic_calls, 0)
        stats["saved_basic_calls"].append(saved_calls)

        if actual_basic_calls < max_basic_calls:
            stats["triggered_samples"] += 1
            stats["trigger_steps"].append(actual_basic_calls)

        if verbose and ((idx + 1) % 50 == 0 or idx == n_samples - 1):
            print(
                f"    [{idx+1}/{n_samples}]  当前提前切换样本占比: "
                f"{stats['triggered_samples']}/{idx+1} = {stats['triggered_samples']/(idx+1)*100:.1f}%"
            )

    handle.remove()
    for h in flop_handles:
        h.remove()

    speeds = np.array(stats["disp_speeds"], dtype=np.float64)
    basic_calls = np.array(stats["sample_basic_calls"], dtype=np.float64)
    saved_calls = np.array(stats["saved_basic_calls"], dtype=np.float64)
    runtime_flops = np.array(stats["sample_runtime_flops"], dtype=np.float64)
    trigger_rate = stats["triggered_samples"] / max(n_samples, 1)

    summary = {
        "n_samples": int(n_samples),
        "runtime_flops_g": float(runtime_flops.mean() / 1e9) if len(runtime_flops) > 0 else 0.0,
        "trigger_rate": float(trigger_rate),
        "avg_basic_calls": float(basic_calls.mean()) if len(basic_calls) > 0 else 0.0,
        "avg_saved_basic_calls": float(saved_calls.mean()) if len(saved_calls) > 0 else 0.0,
        "avg_trigger_step": float(np.mean(stats["trigger_steps"])) if stats["trigger_steps"] else None,
        "thop_flops_g": float(thop_flops_g) if thop_flops_g is not None else None,
        "thop_params_str": thop_params_str,
    }

    if verbose:
        print(f"\n  disp_speed 统计（共 {len(speeds)} 次 basic 调用）:")
        if len(speeds) > 0:
            print(
                f"    均值={speeds.mean():.4f}  p30={np.percentile(speeds, 30):.4f}  "
                f"p50={np.percentile(speeds, 50):.4f}  p70={np.percentile(speeds, 70):.4f}"
            )

        print(f"\n  ┌──────────────────────────────────────────────────────────────┐")
        print(f"  │  New FLOPs(运行时均值)   : {summary['runtime_flops_g']:14.6f} GFlops        │")
        print(f"  │  提前切换样本数         : {stats['triggered_samples']:5d} / {n_samples:5d} ({trigger_rate*100:.1f}%) │")
        print(f"  │  平均 basic 调用次数    : {summary['avg_basic_calls']:14.4f} / {max_basic_calls:<2d}           │")
        print(f"  │  平均节省 basic 调用数  : {summary['avg_saved_basic_calls']:14.4f}                  │")
        print(f"  │  basic 调用节省比例     : {(summary['avg_saved_basic_calls']/max(max_basic_calls,1))*100:14.4f}%              │")
        if summary["avg_trigger_step"] is not None:
            print(f"  │  触发切换平均发生在第   : {summary['avg_trigger_step']:14.4f} 次 basic 调用 │")
        else:
            print(f"  │  触发切换平均发生在第   : {'未触发':>14s}              │")
        print(f"  └──────────────────────────────────────────────────────────────┘")

    return summary


@torch.no_grad()
def run_iteration_convergence_sweep(model, dataset_name, iters_list, mixed_prec=False, csv_path=None, flops_max_samples=50):
    """
    扫描不同迭代轮数下的验证集指标，用于绘制 iteration-EPE 收敛曲线。
    """
    results = []

    print("\n[Iteration-EPE Convergence Sweep]")
    print(f"  dataset={dataset_name}")
    print(f"  iteration candidates={iters_list}")
    flop_dataset = get_eval_dataset_by_name(dataset_name)

    for iters in iters_list:
        print("\n" + "=" * 80)
        print(f"[Convergence] validating with iters={iters}")
        start = time.time()
        metrics = run_validation_by_name(model, dataset_name, iters=iters, mixed_prec=mixed_prec)
        elapsed = time.time() - start
        flop_stats = collect_runtime_flops_stats(
            model,
            flop_dataset,
            iters=iters,
            max_samples=flops_max_samples,
            convergence_thresh=getattr(_get_base_model(model).args, 'base_convergence_thresh', 0.05),
            min_basic_iters=getattr(_get_base_model(model).args, 'min_basic_iters', 10),
            fixed_mix_iters=get_fixed_mix_iters(model),
            verbose=False,
        )

        metric_items = list(metrics.items())
        primary_metric_name, primary_metric_value = metric_items[0]
        secondary_metric_name, secondary_metric_value = metric_items[1]

        result = {
            "iters": int(iters),
            primary_metric_name: float(primary_metric_value),
            secondary_metric_name: float(secondary_metric_value),
            "runtime_flops_g": float(flop_stats["runtime_flops_g"]),
            "wall_time_sec": float(elapsed),
        }
        results.append(result)

    print("\n[Convergence Summary]")
    header = f"{'Iters':>6} | {primary_metric_name:>16} | {secondary_metric_name:>16} | {'FLOPs(G)':>10} | {'WallTime(s)':>12}"
    print(header)
    print("-" * len(header))
    for item in results:
        print(
            f"{item['iters']:6d} | "
            f"{item[primary_metric_name]:16.6f} | "
            f"{item[secondary_metric_name]:16.6f} | "
            f"{item['runtime_flops_g']:10.4f} | "
            f"{item['wall_time_sec']:12.2f}"
        )

    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[Convergence CSV] Saved to: {csv_path}")

    best_result = min(results, key=lambda x: x[primary_metric_name])
    print(
        "\n[Best Iteration] "
        f"iters={best_result['iters']}, "
        f"{primary_metric_name}={best_result[primary_metric_name]:.6f}, "
        f"{secondary_metric_name}={best_result[secondary_metric_name]:.6f}"
    )
    return results


@torch.no_grad()
def run_base_stage_convergence_sweep(model, dataset_name, base_iters_list, mixed_prec=False, csv_path=None, flops_max_samples=50):
    """
    严格按照“base 阶段实际执行轮数”来扫验证集指标。
    对于每个 base_iters，自动设置：
      total_iters = base_iters + fixed_mix_iters
      min_basic_iters = base_iters
    这样可以保证 base 阶段至少、且在当前实现下恰好执行指定轮数。
    """
    results = []
    flop_dataset = get_eval_dataset_by_name(dataset_name)
    fixed_mix_iters = get_fixed_mix_iters(model)
    base_model = _get_base_model(model)
    base_thresh = getattr(base_model.args, 'base_convergence_thresh', 0.05)
    baseline_var = getattr(base_model.args, 'baseline_var', 71.47)

    print("\n[Base-Stage Convergence Sweep]")
    print(f"  dataset={dataset_name}")
    print(f"  base iteration candidates={base_iters_list}")
    print(f"  fixed mix iterations={fixed_mix_iters}")

    for base_iters in base_iters_list:
        total_iters = int(base_iters) + fixed_mix_iters
        print("\n" + "=" * 80)
        print(f"[Base Curve] base_iters={base_iters}, total_iters={total_iters}")

        set_dynamic_hparams(
            model,
            min_basic_iters=base_iters,
            base_convergence_thresh=base_thresh,
            baseline_var=baseline_var,
        )

        start = time.time()
        metrics = run_validation_by_name(model, dataset_name, iters=total_iters, mixed_prec=mixed_prec)
        elapsed = time.time() - start
        flop_stats = collect_runtime_flops_stats(
            model,
            flop_dataset,
            iters=total_iters,
            max_samples=flops_max_samples,
            convergence_thresh=base_thresh,
            min_basic_iters=base_iters,
            fixed_mix_iters=fixed_mix_iters,
            verbose=False,
        )

        metric_items = list(metrics.items())
        primary_metric_name, primary_metric_value = metric_items[0]
        secondary_metric_name, secondary_metric_value = metric_items[1]

        result = {
            "base_iters": int(base_iters),
            "total_iters": int(total_iters),
            primary_metric_name: float(primary_metric_value),
            secondary_metric_name: float(secondary_metric_value),
            "runtime_flops_g": float(flop_stats["runtime_flops_g"]),
            "wall_time_sec": float(elapsed),
        }
        results.append(result)

    print("\n[Base-Stage Summary]")
    header = f"{'Base':>6} | {'Total':>6} | {primary_metric_name:>16} | {secondary_metric_name:>16} | {'FLOPs(G)':>10} | {'WallTime(s)':>12}"
    print(header)
    print("-" * len(header))
    for item in results:
        print(
            f"{item['base_iters']:6d} | "
            f"{item['total_iters']:6d} | "
            f"{item[primary_metric_name]:16.6f} | "
            f"{item[secondary_metric_name]:16.6f} | "
            f"{item['runtime_flops_g']:10.4f} | "
            f"{item['wall_time_sec']:12.2f}"
        )

    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[Base Curve CSV] Saved to: {csv_path}")

    best_result = min(results, key=lambda x: x[primary_metric_name])
    print(
        "\n[Best Base Iteration] "
        f"base_iters={best_result['base_iters']}, "
        f"total_iters={best_result['total_iters']}, "
        f"{primary_metric_name}={best_result[primary_metric_name]:.6f}, "
        f"{secondary_metric_name}={best_result[secondary_metric_name]:.6f}"
    )
    return results


@torch.no_grad()
def run_dynamic_hparam_ablation(model, dataset_name, iters, mixed_prec, kmins, thresholds, baseline_var=None, csv_path=None, flops_max_samples=50):
    """
    在验证集上对动态推理的两个关键超参做网格消融：
      1. min_basic_iters (Kmin)
      2. base_convergence_thresh
    """
    results = []
    best_result = None

    print("\n[Dynamic Hyperparameter Ablation]")
    print(f"  dataset={dataset_name}  iters={iters}")
    print(f"  Kmin candidates={kmins}")
    print(f"  threshold candidates={thresholds}")
    flop_dataset = get_eval_dataset_by_name(dataset_name)

    for kmin, threshold in product(kmins, thresholds):
        print("\n" + "=" * 80)
        print(f"[Ablation] Kmin={kmin}, base_thresh={threshold:.4f}")
        set_dynamic_hparams(model, min_basic_iters=kmin, base_convergence_thresh=threshold, baseline_var=baseline_var)

        start = time.time()
        metrics = run_validation_by_name(model, dataset_name, iters=iters, mixed_prec=mixed_prec)
        elapsed = time.time() - start
        flop_stats = collect_runtime_flops_stats(
            model,
            flop_dataset,
            iters=iters,
            max_samples=flops_max_samples,
            convergence_thresh=threshold,
            min_basic_iters=kmin,
            fixed_mix_iters=get_fixed_mix_iters(model),
            verbose=False,
        )

        metric_items = list(metrics.items())
        primary_metric_name, primary_metric_value = metric_items[0]
        secondary_metric_name, secondary_metric_value = metric_items[1]

        result = {
            "kmin": int(kmin),
            "base_thresh": float(threshold),
            primary_metric_name: float(primary_metric_value),
            secondary_metric_name: float(secondary_metric_value),
            "runtime_flops_g": float(flop_stats["runtime_flops_g"]),
            "wall_time_sec": float(elapsed),
        }
        results.append(result)

        if best_result is None or result[primary_metric_name] < best_result[primary_metric_name]:
            best_result = result

    print("\n[Ablation Summary]")
    header = f"{'Kmin':>6} | {'Thresh':>8} | {primary_metric_name:>16} | {secondary_metric_name:>16} | {'FLOPs(G)':>10} | {'WallTime(s)':>12}"
    print(header)
    print("-" * len(header))
    for item in sorted(results, key=lambda x: (x[primary_metric_name], x["wall_time_sec"])):
        print(
            f"{item['kmin']:6d} | "
            f"{item['base_thresh']:8.4f} | "
            f"{item[primary_metric_name]:16.6f} | "
            f"{item[secondary_metric_name]:16.6f} | "
            f"{item['runtime_flops_g']:10.4f} | "
            f"{item['wall_time_sec']:12.2f}"
        )

    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\n[Ablation CSV] Saved to: {csv_path}")

    print(
        "\n[Best Config] "
        f"Kmin={best_result['kmin']}, "
        f"base_thresh={best_result['base_thresh']:.4f}, "
        f"{primary_metric_name}={best_result[primary_metric_name]:.6f}, "
        f"{secondary_metric_name}={best_result[secondary_metric_name]:.6f}"
    )
    return results


def _attach_runtime_flop_hooks(model, counter):
    """
    给常见算子挂 forward hook，统计“真实执行路径”的 FLOPs。
    只统计执行到的模块，因此能反映阈值分支带来的动态节省。
    """
    handles = []

    def _prod(shape):
        p = 1
        for s in shape:
            p *= int(s)
        return p

    def _conv2d_hook(m, inp, out):
        x = inp[0]
        y = out if isinstance(out, torch.Tensor) else out[0]
        b, cout, hout, wout = y.shape
        cin_per_group = m.in_channels // m.groups
        k_ops = m.kernel_size[0] * m.kernel_size[1] * cin_per_group
        # multiply + add 记为 2 FLOPs
        ops = b * cout * hout * wout * k_ops * 2
        counter["flops"] += float(ops)

    def _conv3d_hook(m, inp, out):
        y = out if isinstance(out, torch.Tensor) else out[0]
        b, cout, dout, hout, wout = y.shape
        cin_per_group = m.in_channels // m.groups
        kd, kh, kw = m.kernel_size
        k_ops = kd * kh * kw * cin_per_group
        ops = b * cout * dout * hout * wout * k_ops * 2
        counter["flops"] += float(ops)

    def _deconv2d_hook(m, inp, out):
        y = out if isinstance(out, torch.Tensor) else out[0]
        b, cout, hout, wout = y.shape
        cin_per_group = m.in_channels // m.groups
        k_ops = m.kernel_size[0] * m.kernel_size[1] * cin_per_group
        ops = b * cout * hout * wout * k_ops * 2
        counter["flops"] += float(ops)

    def _linear_hook(m, inp, out):
        y = out if isinstance(out, torch.Tensor) else out[0]
        out_elems = _prod(y.shape)
        ops = out_elems * m.in_features * 2
        counter["flops"] += float(ops)

    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            handles.append(mod.register_forward_hook(_conv2d_hook))
        elif isinstance(mod, torch.nn.Conv3d):
            handles.append(mod.register_forward_hook(_conv3d_hook))
        elif isinstance(mod, torch.nn.ConvTranspose2d):
            handles.append(mod.register_forward_hook(_deconv2d_hook))
        elif isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_hook(_linear_hook))

    return handles


def compute_flops(model, input_size=(1, 3, 384, 1248), iters=32, convergence_thresh=0.05, min_basic_iters=10):
    """
    统计当前“视差收敛速度触发提前切换到 mix 阶段”逻辑下的单次前向 FLOPs。
    这里不再区分旧版 gru16 ON/OFF 上下界，只测当前真实 forward 路径。
    """
    if not HAS_THOP:
        print("[FLOPs] 未安装 thop，跳过 FLOPs 统计。请运行: pip install thop")
        return

    H, W = input_size[2], input_size[3]
    print("\n[动态推理]")
    print("  前半段复杂度信号: 本轮视差收敛速度 mean(|delta_disp|)")
    print(f"  提前切换条件: mean(|delta_disp|) < {convergence_thresh:.4f} px 且已运行满 {min_basic_iters} 轮 basic")

    rand_left = torch.randint(0, 256, input_size, dtype=torch.float32).cuda()
    rand_right = torch.randint(0, 256, input_size, dtype=torch.float32).cuda()

    import copy
    base = _get_base_model(model)
    model_copy = copy.deepcopy(base).cuda()
    try:
        wrapper = _ForwardWrapper(model_copy, iters=iters, test_mode=True)
        macs, params = thop_profile(wrapper, inputs=(rand_left, rand_right), verbose=False)
        flops = macs * 2
        flops_str, params_str = clever_format([flops, params], "%.3f")
        print(f"\n[FLOPs 测量]  分辨率={H}×{W}  iters={iters}")
        print(f"  当前动态前向                    FLOPs={flops_str} ({flops/1e9:.6f} GFlops)  Params={params_str}")
    except Exception as e:
        print(f"\n[FLOPs 测量]  分辨率={H}×{W}  iters={iters}")
        print(f"  当前动态前向                    测量出错: {e}")
    finally:
        del model_copy
        torch.cuda.empty_cache()


@torch.no_grad()
def compute_flops_on_dataset(model, dataset, iters=32, max_samples=None, convergence_thresh=0.05, min_basic_iters=10):
    """
    基于真实数据集统计“视差收敛速度触发提前切换到 mix 阶段”的行为。

    输出内容包括：
      1. 运行时 hook 统计得到的真实 New FLOPs（均值）
      2. 前半段 basic update_block 的实际调用次数
      3. 由 mean(|delta_disp|) < threshold 触发提前切换的样本比例
      4. 平均节省了多少个 basic 迭代
    """
    model.eval()
    base = _get_base_model(model)

    sample_img = dataset[0][1]
    C, H, W = sample_img.shape
    H_pad = (H + 31) // 32 * 32
    W_pad = (W + 31) // 32 * 32
    input_size = (1, C, H_pad, W_pad)

    print(f"\n[FLOPs on Dataset]  分辨率={H}×{W}（pad→{H_pad}×{W_pad}）  iters={iters}")
    print(f"  数据集大小: {len(dataset)} 张"
          + (f"，本次只跑前 {max_samples} 张" if max_samples else "，全量测量"))
    print(f"  复杂度信号: mean(|delta_disp|)  阈值: {convergence_thresh:.4f} px  最少basic轮次: {min_basic_iters}")

    if HAS_THOP:
        import copy
        rand_left = torch.randint(0, 256, input_size, dtype=torch.float32).cuda()
        rand_right = torch.randint(0, 256, input_size, dtype=torch.float32).cuda()
        model_copy = copy.deepcopy(base).cuda()
        try:
            wrapper = _ForwardWrapper(model_copy, iters=iters, test_mode=True)
            macs, params = thop_profile(wrapper, inputs=(rand_left, rand_right), verbose=False)
            flops = macs * 2
            flops_str, params_str = clever_format([flops, params], "%.3f")
            print(f"  thop参考(单次前向)              FLOPs={flops_str} ({flops/1e9:.6f} GFlops)  Params={params_str}")
        except Exception as e:
            print(f"  当前动态前向                    测量出错: {e}")
        finally:
            del model_copy
            torch.cuda.empty_cache()

    max_basic_calls = max(iters - 7, 0)
    runtime_counter = {"flops": 0.0}
    flop_handles = _attach_runtime_flop_hooks(base, runtime_counter)
    stats = {
        "disp_speeds": [],
        "triggered_samples": 0,
        "trigger_steps": [],
        "sample_basic_calls": [],
        "saved_basic_calls": [],
        "total_basic_calls": 0,
        "sample_runtime_flops": [],
    }
    sample_state = {
        "basic_calls": 0,
        "triggered": False,
        "trigger_step": None,
    }

    def _basic_hook(module, args, output):
        delta_disp = output[2]
        speed = torch.abs(delta_disp).mean().item()
        sample_state["basic_calls"] += 1
        stats["total_basic_calls"] += 1
        stats["disp_speeds"].append(speed)
    handle = base.update_block.register_forward_hook(_basic_hook)

    n_samples = min(max_samples, len(dataset)) if max_samples else len(dataset)
    print(f"\n  正在推理 {n_samples} 张图片统计提前切换情况...")

    for idx in range(n_samples):
        sample_state["basic_calls"] = 0
        sample_state["triggered"] = False
        sample_state["trigger_step"] = None

        item = dataset[idx]
        image1 = item[1][None].cuda()
        image2 = item[2][None].cuda()
        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)
        runtime_counter["flops"] = 0.0
        model(image1, image2, iters=iters, test_mode=True)
        stats["sample_runtime_flops"].append(runtime_counter["flops"])

        # ==================== 新的统计逻辑 ====================
        actual_basic_calls = sample_state["basic_calls"]
        stats["sample_basic_calls"].append(actual_basic_calls)
        
        saved_calls = max(max_basic_calls - actual_basic_calls, 0)
        stats["saved_basic_calls"].append(saved_calls)
        
        # 如果实际跑的基础迭代次数 < 满载基础迭代次数(max_basic_calls通常是25)
        # 说明模型内部的自适应机制成功触发了提前退出！
        if actual_basic_calls < max_basic_calls:
            stats["triggered_samples"] += 1
            stats["trigger_steps"].append(actual_basic_calls)
        # ======================================================

        if (idx + 1) % 50 == 0 or idx == n_samples - 1:
            print(
                f"    [{idx+1}/{n_samples}]  当前提前切换样本占比: "
                f"{stats['triggered_samples']}/{idx+1} = {stats['triggered_samples']/(idx+1)*100:.1f}%"
            )

    handle.remove()
    for h in flop_handles:
        h.remove()

    speeds = np.array(stats["disp_speeds"], dtype=np.float64)
    basic_calls = np.array(stats["sample_basic_calls"], dtype=np.float64)
    saved_calls = np.array(stats["saved_basic_calls"], dtype=np.float64)
    runtime_flops = np.array(stats["sample_runtime_flops"], dtype=np.float64)
    trigger_rate = stats["triggered_samples"] / max(n_samples, 1)

    print(f"\n  disp_speed 统计（共 {len(speeds)} 次 basic 调用）:")
    if len(speeds) > 0:
        print(
            f"    均值={speeds.mean():.4f}  p30={np.percentile(speeds, 30):.4f}  "
            f"p50={np.percentile(speeds, 50):.4f}  p70={np.percentile(speeds, 70):.4f}"
        )

    print(f"\n  ┌──────────────────────────────────────────────────────────────┐")
    if len(runtime_flops) > 0:
        print(f"  │  New FLOPs(运行时均值)   : {runtime_flops.mean()/1e9:14.6f} GFlops        │")
    print(f"  │  提前切换样本数         : {stats['triggered_samples']:5d} / {n_samples:5d} ({trigger_rate*100:.1f}%) │")
    print(f"  │  平均 basic 调用次数    : {basic_calls.mean():14.4f} / {max_basic_calls:<2d}           │")
    print(f"  │  平均节省 basic 调用数  : {saved_calls.mean():14.4f}                  │")
    print(f"  │  basic 调用节省比例     : {(saved_calls.mean()/max(max_basic_calls,1))*100:14.4f}%              │")
    if stats["trigger_steps"]:
        print(f"  │  触发切换平均发生在第   : {np.mean(stats['trigger_steps']):14.4f} 次 basic 调用 │")
    else:
        print(f"  │  触发切换平均发生在第   : {'未触发':>14s}              │")
    print(f"  └──────────────────────────────────────────────────────────────┘")
@torch.no_grad()
def compute_gt_variance_on_dataset(dataset, max_samples=200):
    """
    离线统计数据集的真实视差方差，用于指导自适应 Early-Exit 机制的 baseline_var 设置。
    """
    print(f"\n[GT Variance Analysis] 正在统计真实场景的基准方差 (baseline_var)...")
    n_samples = min(max_samples, len(dataset)) if max_samples else len(dataset)
    gt_variances = []

    for val_id in range(n_samples):
        # 绝大多数 dataset 返回的 tuple 中，倒数第二个是 flow_gt，最后一个是 valid_gt
        data_tuple = dataset[val_id]
        flow_gt = data_tuple[-2]
        valid_gt = data_tuple[-1]

        # 展平
        flow_gt_flat = flow_gt.flatten()
        valid_gt_flat = valid_gt.flatten()

        # 过滤无效像素：只计算有效值且绝对值小于 192 的区域 (和你在 evaluate 里的掩码逻辑一致)
        val_mask = (valid_gt_flat >= 0.5) & (flow_gt_flat.abs() < 192)
        valid_disp = flow_gt_flat[val_mask]

        if len(valid_disp) < 100: # 容错：如果有效像素太少就跳过
            continue

        # 1. 计算原图分辨率下的方差
        var_original = torch.var(valid_disp).item()

        # 2. 转化为 1/4 分辨率下的方差 (因为模型的 disp 是在 1/4 尺度下进行的，所以方差要除以 16)
        var_4x = var_original / 16.0
        gt_variances.append(var_4x)

    if len(gt_variances) > 0:
        mean_var = np.mean(gt_variances)
        print(f"  --> 统计了 {len(gt_variances)} 张图片的 GT 视差方差。")
        print(f"  --> 【重要】推荐您将代码中的 baseline_var 设为: {mean_var:.2f} \n")
    else:
        print("  --> 未能提取到有效的 GT 视差。\n")

@torch.no_grad()
def validate_eth3d(model, iters=32, mixed_prec=False):
    """ Peform validation using the ETH3D (train) split """
    model.eval()
    aug_params = {}
    val_dataset = datasets.ETH3D(aug_params)

    out_list, epe_list = [], []
    for val_id in range(len(val_dataset)):
        (imageL_file, imageR_file, GT_file), image1, image2, flow_gt, valid_gt = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)
        with torch.no_grad():
            with autocast(enabled=mixed_prec):
                flow_pr = model(image1, image2, iters=iters, test_mode=True)

        flow_pr = padder.unpad(flow_pr.float()).cpu().squeeze(0)
        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)
        epe = torch.sum((flow_pr - flow_gt)**2, dim=0).sqrt()

        epe_flattened = epe.flatten()

        occ_mask = Image.open(GT_file.replace('disp0GT.pfm', 'mask0nocc.png'))

        occ_mask = np.ascontiguousarray(occ_mask).flatten()

        val = (valid_gt.flatten() >= 0.5) & (occ_mask == 255)
        # val = (valid_gt.flatten() >= 0.5)
        out = (epe_flattened > 1.0)
        image_out = out[val].float().mean().item()
        image_epe = epe_flattened[val].mean().item()
        logging.info(f"ETH3D {val_id+1} out of {len(val_dataset)}. EPE {round(image_epe,4)} D1 {round(image_out,4)}")
        epe_list.append(image_epe)
        out_list.append(image_out)

    epe_list = np.array(epe_list)
    out_list = np.array(out_list)

    epe = np.mean(epe_list)
    d1 = 100 * np.mean(out_list)

    print("Validation ETH3D: EPE %f, D1 %f" % (epe, d1))
    return {'eth3d-epe': epe, 'eth3d-d1': d1}
          
@torch.no_grad()
def validate_kitti(model, iters=32, mixed_prec=False):
    """ Peform validation using the KITTI-2015 (train) split """
    model.eval()
    # aug_params = {'crop_size': list([540, 960])}
    aug_params = {}
    val_dataset = datasets.KITTI(aug_params, image_set='training')
    torch.backends.cudnn.benchmark = True

    out_list, epe_list, elapsed_list = [], [], []
    for val_id in range(len(val_dataset)):
        (imageL_file, _, _), image1, image2, flow_gt, valid_gt = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()
    
        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        with torch.no_grad():
            with autocast(enabled=mixed_prec):
                start = time.time()
                flow_pr = model(image1, image2, iters=iters, test_mode=True)
                end = time.time()

        if val_id > 50:
            elapsed_list.append(end-start)
        flow_pr = padder.unpad(flow_pr).cpu().squeeze(0)

        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)
        epe = torch.sum((flow_pr - flow_gt)**2, dim=0).sqrt()

        epe_flattened = epe.flatten()
        val = (valid_gt.flatten() >= 0.5) & (flow_gt.abs().flatten() < 192)
        # val = valid_gt.flatten() >= 0.5

        out = (epe_flattened > 3.0)
        image_out = out[val].float().mean().item()
        image_epe = epe_flattened[val].mean().item()
        if val_id < 9 or (val_id+1)%10 == 0:
            logging.info(f"KITTI Iter {val_id+1} out of {len(val_dataset)}. EPE {round(image_epe,4)} D1 {round(image_out,4)}. Runtime: {format(end-start, '.3f')}s ({format(1/(end-start), '.2f')}-FPS)")
        epe_list.append(epe_flattened[val].mean().item())
        out_list.append(out[val].cpu().numpy())

        # if val_id > 20:
        #     break

    epe_list = np.array(epe_list)
    out_list = np.concatenate(out_list)

    epe = np.mean(epe_list)
    d1 = 100 * np.mean(out_list)

    avg_runtime = np.mean(elapsed_list)

    print(f"Validation KITTI: EPE {epe}, D1 {d1}, {format(1/avg_runtime, '.2f')}-FPS ({format(avg_runtime, '.3f')}s)")
    return {'kitti-epe': epe, 'kitti-d1': d1}


@torch.no_grad()
def validate_vkitti(model, iters=32, mixed_prec=False):
    """ Peform validation using the vkitti (train) split """
    model.eval()
    aug_params = {}
    val_dataset = datasets.VKITTI2(aug_params)
    torch.backends.cudnn.benchmark = True

    out_list, epe_list, elapsed_list = [], [], []
    for val_id in range(len(val_dataset)):
        _, image1, image2, flow_gt, valid_gt = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        with autocast(enabled=mixed_prec):
            start = time.time()
            flow_pr = model(image1, image2, iters=iters, test_mode=True)
            end = time.time()

        if val_id > 50:
            elapsed_list.append(end - start)
        flow_pr = padder.unpad(flow_pr).cpu().squeeze(0)

        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)
        epe = torch.sum((flow_pr - flow_gt) ** 2, dim=0).sqrt()

        epe_flattened = epe.flatten()
        val = (valid_gt.flatten() >= 0.5) & (flow_gt.abs().flatten() < 192)
        # val = valid_gt.flatten() >= 0.5

        out = (epe_flattened > 3.0)
        image_out = out[val].float().mean().item()
        image_epe = epe_flattened[val].mean().item()
        if val_id < 9 or (val_id + 1) % 10 == 0:
            logging.info(
                f"VKITTI Iter {val_id + 1} out of {len(val_dataset)}. EPE {round(image_epe, 4)} D1 {round(image_out, 4)}. Runtime: {format(end - start, '.3f')}s ({format(1 / (end - start), '.2f')}-FPS)")
        epe_list.append(epe_flattened[val].mean().item())
        out_list.append(out[val].cpu().numpy())

        # if val_id > 20:
        #     break

    epe_list = np.array(epe_list)
    out_list = np.concatenate(out_list)

    epe = np.mean(epe_list)
    d1 = 100 * np.mean(out_list)

    avg_runtime = np.mean(elapsed_list)

    print(f"Validation VKITTI: EPE {epe}, D1 {d1}, {format(1 / avg_runtime, '.2f')}-FPS ({format(avg_runtime, '.3f')}s)")
    return {'vkitti-epe': epe, 'vkitti-d1': d1}



@torch.no_grad()
def validate_sceneflow(model, iters=32, mixed_prec=False):
    """ Peform validation using the Scene Flow (TEST) split """
    model.eval()
    val_dataset = datasets.SceneFlowDatasets(dstype='frames_finalpass', things_test=True)
    torch.backends.cudnn.benchmark = True

    out_list, epe_list, elapsed_list = [], [], []
    for val_id in tqdm(range(len(val_dataset))):
        _, image1, image2, flow_gt, valid_gt = val_dataset[val_id]

        image1 = image1[None].cuda()
        image2 = image2[None].cuda()

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        with autocast(enabled=mixed_prec):
            start = time.time()
            flow_pr = model(image1, image2, iters=iters, test_mode=True)
            end = time.time()
        # print(torch.cuda.memory_summary(device=None, abbreviated=False))
        if val_id > 50:
            elapsed_list.append(end-start)

        flow_pr = padder.unpad(flow_pr).cpu().squeeze(0)
        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)

        # epe = torch.sum((flow_pr - flow_gt)**2, dim=0).sqrt()
        epe = torch.abs(flow_pr - flow_gt)

        epe = epe.flatten()
        val = (valid_gt.flatten() >= 0.5) & (flow_gt.abs().flatten() < 192)

        if(np.isnan(epe[val].mean().item())):
            continue

        out = (epe > 3.0)
        image_out = out[val].float().mean().item()
        image_epe = epe[val].mean().item()
        if val_id < 9 or (val_id + 1) % 10 == 0:
            logging.info(
                f"Scene Flow Iter {val_id + 1} out of {len(val_dataset)}. EPE {round(image_epe, 4)} D1 {round(image_out, 4)}. Runtime: {format(end - start, '.3f')}s ({format(1 / (end - start), '.2f')}-FPS)")

        print('epe', epe[val].mean().item())
        epe_list.append(epe[val].mean().item())
        out_list.append(out[val].cpu().numpy())

    epe_list = np.array(epe_list)
    out_list = np.concatenate(out_list)

    epe = np.mean(epe_list)
    d1 = 100 * np.mean(out_list)

    avg_runtime = np.mean(elapsed_list)
    # f = open('test.txt', 'a')
    # f.write("Validation Scene Flow: %f, %f\n" % (epe, d1))

    print(f"Validation Scene Flow: EPE {epe}, D1 {d1}, {format(1/avg_runtime, '.2f')}-FPS ({format(avg_runtime, '.3f')}s)" )
    return {'scene-disp-epe': epe, 'scene-disp-d1': d1}

@torch.no_grad()
def validate_driving(model, iters=32, mixed_prec=False):
    """ Peform validation using the DrivingStereo (test) split """
    model.eval()
    aug_params = {}
    # val_dataset = datasets.DrivingStereo(aug_params, image_set='test')
    val_dataset = datasets.DrivingStereo(aug_params, image_set='cloudy')
    print(len(val_dataset))
    torch.backends.cudnn.benchmark = True

    out_list, epe_list, elapsed_list = [], [], []
    out1_list, out2_list = [], []
    for val_id in range(len(val_dataset)):
        _, image1, image2, flow_gt, valid_gt = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        with torch.autocast(device_type='cuda', enabled=mixed_prec):
            start = time.time()
            flow_pr = model(image1, image2, iters=iters, test_mode=True)
            end = time.time()

        if val_id > 50:
            elapsed_list.append(end-start)
        flow_pr = padder.unpad(flow_pr).cpu().squeeze(0)

        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)
        epe = torch.sum((flow_pr - flow_gt)**2, dim=0).sqrt()

        epe_flattened = epe.flatten()
        val = (valid_gt.flatten() >= 0.5) & (flow_gt.abs().flatten() < 192)
        # val = valid_gt.flatten() >= 0.5

        out = (epe_flattened > 3.0)
        out1 = (epe_flattened > 1.0)
        out2 = (epe_flattened > 2.0)
        image_out = out[val].float().mean().item()
        image_epe = epe_flattened[val].mean().item()
        if val_id < 9 or (val_id+1)%10 == 0:
            logging.info(f"Driving Iter {val_id+1} out of {len(val_dataset)}. EPE {round(image_epe,4)} D1 {round(image_out,4)}. Runtime: {format(end-start, '.3f')}s ({format(1/(end-start), '.2f')}-FPS)")
        epe_list.append(epe_flattened[val].mean().item())
        out_list.append(out[val].cpu().numpy())
        out1_list.append(out1[val].cpu().numpy())
        out2_list.append(out2[val].cpu().numpy())

    epe_list = np.array(epe_list)
    out_list = np.concatenate(out_list)
    out1_list = np.concatenate(out1_list)
    out2_list = np.concatenate(out2_list)

    epe = np.mean(epe_list)
    d1 = 100 * np.mean(out_list)
    bad_2 = 100 * np.mean(out2_list)
    bad_1 = 100 * np.mean(out1_list)
    avg_runtime = np.mean(elapsed_list)

    print(f"Validation DrivingStereo: EPE {epe}, bad1 {bad_1}, bad2 {bad_2}, bad3 {d1}, {format(1/avg_runtime, '.2f')}-FPS ({format(avg_runtime, '.3f')}s)")
    return {'driving-epe': epe, 'driving-d1': d1}


@torch.no_grad()
def validate_middlebury(model, iters=32, split='F', mixed_prec=False):
    """ Peform validation using the Middlebury-V3 dataset """
    model.eval()
    aug_params = {}
    val_dataset = datasets.Middlebury(aug_params, split=split)

    out_list, epe_list = [], []
    for val_id in range(len(val_dataset)):
        (imageL_file, _, _), image1, image2, flow_gt, valid_gt = val_dataset[val_id]
        image1 = image1[None].cuda()
        image2 = image2[None].cuda()

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        with autocast(enabled=mixed_prec):
            flow_pr = model(image1, image2, iters=iters, test_mode=True)
        flow_pr = padder.unpad(flow_pr).cpu().squeeze(0)
        a = input('input something')
        print(a)

        assert flow_pr.shape == flow_gt.shape, (flow_pr.shape, flow_gt.shape)
        epe = torch.sum((flow_pr - flow_gt)**2, dim=0).sqrt()

        epe_flattened = epe.flatten()

        occ_mask = Image.open(imageL_file.replace('im0.png', 'mask0nocc.png')).convert('L')
        occ_mask = np.ascontiguousarray(occ_mask, dtype=np.float32).flatten()

        val = (valid_gt.reshape(-1) >= 0.5) & (flow_gt[0].reshape(-1) < 192) & (occ_mask==255)
        out = (epe_flattened > 2.0)
        image_out = out[val].float().mean().item()
        image_epe = epe_flattened[val].mean().item()
        logging.info(f"Middlebury Iter {val_id+1} out of {len(val_dataset)}. EPE {round(image_epe,4)} D1 {round(image_out,4)}")
        epe_list.append(image_epe)
        out_list.append(image_out)

    epe_list = np.array(epe_list)
    out_list = np.array(out_list)

    epe = np.mean(epe_list)
    d1 = 100 * np.mean(out_list)

    print(f"Validation Middlebury{split}: EPE {epe}, D1 {d1}")
    return {f'middlebury{split}-epe': epe, f'middlebury{split}-d1': d1}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore_ckpt', help="restore checkpoint", default="/data2/cjd/mono_fusion/checkpoints/sceneflow.pth")

    parser.add_argument('--dataset', help="dataset for evaluation", default='sceneflow', choices=["eth3d", "kitti", "sceneflow", "vkitti", "driving"] + [f"middlebury_{s}" for s in 'FHQ'])
    parser.add_argument('--mixed_precision', default=False, action='store_true', help='use mixed precision')
    parser.add_argument('--valid_iters', type=int, default=32, help='number of flow-field updates during forward pass')

    # Architecure choices
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3, help="hidden state and context dimensions")
    parser.add_argument('--corr_implementation', choices=["reg", "alt", "reg_cuda", "alt_cuda"], default="reg", help="correlation volume implementation")
    parser.add_argument('--shared_backbone', action='store_true', help="use a single backbone for the context and feature encoders")
    parser.add_argument('--corr_levels', type=int, default=2, help="number of levels in the correlation pyramid")
    parser.add_argument('--corr_radius', type=int, default=4, help="width of the correlation pyramid")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    parser.add_argument('--slow_fast_gru', action='store_true', help="iterate the low-res GRUs more frequently")
    parser.add_argument('--n_gru_layers', type=int, default=3, help="number of hidden GRU levels")
    parser.add_argument('--max_disp', type=int, default=192, help="max disp of geometry encoding volume")
    parser.add_argument('--fixed_mix_iters', type=int, default=7, help='fixed number of iterations reserved for mix stage')
    parser.add_argument('--min_basic_iters', type=int, default=10, help='minimum guaranteed basic iterations before switching to mix stage')
    parser.add_argument('--base_convergence_thresh', type=float, default=0.05, help='base convergence threshold for dynamic switching')
    parser.add_argument('--baseline_var', type=float, default=71.47, help='baseline variance used in adaptive threshold scaling')
    parser.add_argument('--ablate_dynamic_params', action='store_true', help='run validation-set ablation over Kmin and base threshold')
    parser.add_argument('--ablation_kmins', nargs='+', type=int, default=[8, 10, 12], help='candidate Kmin values for ablation')
    parser.add_argument('--ablation_thresholds', nargs='+', type=float, default=[0.03, 0.05, 0.07], help='candidate base threshold values for ablation')
    parser.add_argument('--ablation_csv', type=str, default='', help='optional path to save ablation results as csv')
    parser.add_argument('--sweep_base_curve', action='store_true', help='run strict base-stage convergence sweep')
    parser.add_argument('--base_curve_iters', nargs='+', type=int, default=[10, 12, 14, 16, 20, 24, 25], help='base-stage iteration candidates for strict convergence sweep')
    parser.add_argument('--base_curve_csv', type=str, default='', help='optional path to save strict base-stage convergence results as csv')
    parser.add_argument('--sweep_convergence_curve', action='store_true', help='run validation-set iteration sweep for convergence curve')
    parser.add_argument('--curve_iters', nargs='+', type=int, default=[10, 12, 14, 16, 20, 24, 28, 32], help='iteration candidates for convergence sweep')
    parser.add_argument('--curve_csv', type=str, default='', help='optional path to save convergence sweep results as csv')
    parser.add_argument('--csv_flops_max_samples', type=int, default=50, help='number of samples used to estimate runtime FLOPs for CSV outputs')
    args = parser.parse_args()

    model = torch.nn.DataParallel(LiteDynStereo(args), device_ids=[0])

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Total number of parameters: {total_params:.2f}M")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Total number of trainable parameters: {trainable_params:.2f}M")

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')

    if args.restore_ckpt is not None:
        assert args.restore_ckpt.endswith(".pth")
        logging.info("Loading checkpoint...")
        logging.info(args.restore_ckpt)
        assert os.path.exists(args.restore_ckpt)
        checkpoint = torch.load(args.restore_ckpt, map_location='cpu', weights_only=True)
        ckpt = dict()
        if 'state_dict' in checkpoint.keys():
            checkpoint = checkpoint['state_dict']
        for key in checkpoint:
            # ckpt['module.' + key] = checkpoint[key]
            if key.startswith("module."):
                ckpt[key] = checkpoint[key]  # 保持原样
            else:
                ckpt["module." + key] = checkpoint[key]  # 添加 "module."

        model.load_state_dict(ckpt, strict=False)
        del ckpt, checkpoint

        logging.info(f"Done loading checkpoint")

    model.cuda()
    model.eval()
    set_dynamic_hparams(model, args.min_basic_iters, args.base_convergence_thresh, args.baseline_var)

    print(f"The model has {format(count_parameters(model)/1e6, '.2f')}M learnable parameters.")
    use_mixed_precision = args.corr_implementation.endswith("_cuda")
    if args.sweep_base_curve:
        run_base_stage_convergence_sweep(
            model,
            dataset_name=args.dataset,
            base_iters_list=args.base_curve_iters,
            mixed_prec=use_mixed_precision,
            csv_path=args.base_curve_csv or None,
            flops_max_samples=args.csv_flops_max_samples,
        )
    elif args.sweep_convergence_curve:
        run_iteration_convergence_sweep(
            model,
            dataset_name=args.dataset,
            iters_list=args.curve_iters,
            mixed_prec=use_mixed_precision,
            csv_path=args.curve_csv or None,
            flops_max_samples=args.csv_flops_max_samples,
        )
    elif args.ablate_dynamic_params:
        run_dynamic_hparam_ablation(
            model,
            dataset_name=args.dataset,
            iters=args.valid_iters,
            mixed_prec=use_mixed_precision,
            kmins=args.ablation_kmins,
            thresholds=args.ablation_thresholds,
            baseline_var=args.baseline_var,
            csv_path=args.ablation_csv or None,
            flops_max_samples=args.csv_flops_max_samples,
        )
    else:
        compute_flops(
            model,
            iters=args.valid_iters,
            convergence_thresh=args.base_convergence_thresh,
            min_basic_iters=args.min_basic_iters,
        )

        # 基于真实数据集的有效 FLOPs（反映动态推理实际节省的算力）
        aug_params = {}
        if args.dataset == 'eth3d':
            flops_dataset = datasets.ETH3D(aug_params)
        elif args.dataset == 'kitti':
            flops_dataset = datasets.KITTI(aug_params, image_set='training')
        elif args.dataset in [f"middlebury_{s}" for s in 'FHQ']:
            flops_dataset = datasets.Middlebury(aug_params, split=args.dataset[-1])
        elif args.dataset == 'sceneflow':
            flops_dataset = datasets.SceneFlowDatasets(dstype='frames_finalpass', things_test=True)
        elif args.dataset == 'vkitti':
            flops_dataset = datasets.VKITTI2(aug_params)
        elif args.dataset == 'driving':
            flops_dataset = datasets.DrivingStereo(aug_params, image_set='cloudy')
        else:
            flops_dataset = None

        if flops_dataset is not None:
            compute_gt_variance_on_dataset(flops_dataset, max_samples=200)
            compute_flops_on_dataset(
                model,
                flops_dataset,
                iters=args.valid_iters,
                max_samples=200,
                convergence_thresh=args.base_convergence_thresh,
                min_basic_iters=args.min_basic_iters,
            )

        run_validation_by_name(model, args.dataset, iters=args.valid_iters, mixed_prec=use_mixed_precision)
