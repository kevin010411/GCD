"""Shared model-space tiled CAM core for UI and batch benchmarks.

The default matches xai_hw's raw patch CAM protocol; cam_protocol can select
tile-local targets, summed logits and post-fusion rectification instead.
Normalize once over the complete volume. This module accepts GCD models with 3-D
feature layers and does not depend on UI display resampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from ..cam_protocol import resolve_cam_protocol, target_score


FAMILIES = ("gradcam", "hirescam", "layercam", "scorecam")
CONTROLS = ("prediction_logits_minmax", "prediction_mask_binary", "prediction_distance_prior")
MULTILAYER_METHODS = tuple(f"multilayer_{family}" for family in FAMILIES[:3])


def config_value(cfg, key, default=None):
    getter = getattr(cfg, "get", None)
    return getter(key, default) if callable(getter) else getattr(cfg, key, default)


def resolve_layer_names(cfg, requested=None):
    """明確優先序：呼叫端 layers、cfg benchmark.layers、cfg default_layer。"""
    names = requested
    if names is None:
        names = config_value(config_value(cfg, "benchmark", {}), "layers")
    if names is None:
        names = config_value(cfg, "default_layer")
    if isinstance(names, str):
        names = (names,)
    if not names:
        raise ValueError("請指定 --layers、cfg benchmark.layers 或 cfg default_layer；不再自動選取最後三層。")
    names = tuple(names)
    if any(not isinstance(name, str) or not name.strip() or "@" in name for name in names):
        raise ValueError("Layer 名稱必須是非空字串，且不可包含 @。")
    if len(names) != len(set(names)):
        raise ValueError("Layer 名稱不可重複。")
    return names


def expand_methods(requested, layer_names):
    """all 僅展開四種 CAM × 全部選定層；融合方法及對照組需明確指定。"""
    result = []
    for method in requested:
        if method == "all":
            result.extend(f"{family}@{name}" for family in FAMILIES for name in layer_names)
        elif method in FAMILIES:
            result.extend(f"{method}@{name}" for name in layer_names)
        elif "@" in method:
            family, name = method.split("@", 1)
            if family not in FAMILIES or name not in layer_names:
                raise ValueError(f"Unknown method/layer: {method}")
            result.append(method)
        elif method in CONTROLS or method in MULTILAYER_METHODS:
            result.append(method)
        else:
            raise ValueError(f"Unknown method: {method}；舊版 L1/L2/L3 已停用，請改用 方法@實際層名稱。")
    if not result or len(result) != len(set(result)):
        raise ValueError("methods must be nonempty and unique")
    return tuple(result)


@dataclass(frozen=True)
class LayerTap:
    module: torch.nn.Module
    capture_input: bool = False


def feature_layers(model: torch.nn.Module, names: tuple[str, ...] | None = None):
    """Resolve exact module paths or the xai_hw last-three-Conv3d convention."""
    if names:
        targets = getattr(model, "xai_layer_targets", {})
        layers = []
        missing = []
        for name in names:
            base, suffix = (name[:-6], ":input") if name.endswith(":input") else (name, "")
            try:
                module = model.get_submodule(targets.get(base, base))
            except AttributeError:
                missing.append(name)
                continue
            layers.append((name, LayerTap(module, bool(suffix))))
        if missing:
            available = dict(targets) or {
                path: path for path, _ in model.named_modules() if path
            }
            options = "\n".join(f"  {alias} -> {path}" for alias, path in available.items())
            raise ValueError(
                f"模型 {type(model).__name__} 找不到以下 layer：{', '.join(missing)}\n"
                f"可用 layer（別名 -> 模組路徑）：\n{options}\n"
                "請同步修改腳本的 ModelConfig 與 LayerNames；"
                "也可指定完整模組路徑，或在層名稱後加 :input 擷取輸入。"
            )
    else:
        convolutions = [(name, module) for name, module in model.named_modules()
                        if isinstance(module, torch.nn.Conv3d)]
        if len(convolutions) < 4:
            raise ValueError("Auto layer selection requires at least four Conv3d modules")
        layers = [(name, LayerTap(module)) for name, module in convolutions[-4:-1]]
    if not layers or len({(id(tap.module), tap.capture_input) for _, tap in layers}) != len(layers):
        raise ValueError("Specify distinct feature layers")
    return layers


def window_slices(shape: tuple[int, ...], roi: tuple[int, ...], overlap: float):
    starts = []
    for length, size in zip(shape, roi):
        if length < size:
            raise ValueError(f"Pad model input to ROI first: {shape} versus {roi}")
        stride = max(1, int(size * (1.0 - overlap)))
        positions = list(range(0, length - size + 1, stride))
        if positions[-1] != length - size:
            positions.append(length - size)
        starts.append(positions)
    for origin in product(*starts):
        yield tuple(slice(start, start + size) for start, size in zip(origin, roi))


def gaussian_importance(roi: tuple[int, ...], device: torch.device, sigma_scale=0.125):
    axes = [torch.arange(size, device=device, dtype=torch.float32) for size in roi]
    grids = torch.meshgrid(*axes, indexing="ij")
    result = torch.ones(roi, device=device, dtype=torch.float32)
    scales = (sigma_scale,) * len(roi) if isinstance(sigma_scale, (int, float)) else sigma_scale
    for grid, size, scale in zip(grids, roi, scales):
        center = (size - 1.0) / 2.0
        result *= torch.exp(-0.5 * ((grid - center) / (scale * size)) ** 2)
    return (result / result.max()).clamp_min(1e-3)


def _logits(output):
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 5:
        raise ValueError("CAM requires logits shaped [batch, class, x, y, z]")
    return output


def _capture(model, layer, window, *, gradient: bool, class_id: int, target, reduction="mean"):
    captured = {}
    gradient_handles = []

    def hook(_module, _inputs, output):
        activation = _inputs[0] if layer.capture_input else output
        if not isinstance(activation, torch.Tensor):
            raise ValueError("Selected feature layer must output a tensor")
        captured["activation"] = activation
        if gradient:
            gradient_handles.append(activation.register_hook(
                lambda value: captured.setdefault("gradient", value)))

    handle = layer.module.register_forward_hook(hook)
    try:
        if gradient:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = _logits(model(window))
                target_score(logits, class_id, target[None], reduction).backward()
            return captured["activation"].detach(), captured["gradient"].detach()
        with torch.inference_mode():
            _logits(model(window))
        return captured["activation"].detach(), None
    finally:
        handle.remove()
        # The tensor hook closes over captured, which itself owns the activation.
        # Remove it after backward to break that cycle and release each tile promptly.
        for gradient_handle in gradient_handles:
            gradient_handle.remove()
        if gradient:
            model.zero_grad(set_to_none=True)


def patch_cam(model, layer, window, class_id: int, target, family: str,
              score_batch_size: int = 16, cam_protocol=None, *, show_progress=False):
    protocol = resolve_cam_protocol(cam_protocol)
    if not bool(target.any()):
        return torch.zeros(window.shape[-3:], device=window.device)
    activation, gradient = _capture(model, layer, window, gradient=family != "scorecam",
                                    class_id=class_id, target=target, reduction=protocol["reduction"])
    if family in FAMILIES[:3]:
        cam = raw_gradient_cam(activation, gradient, family, rectify=protocol["relu_stage"] == "per_tile")[0, 0]
    elif family == "scorecam":
        activated = activation[0].relu()
        resized = F.interpolate(activated[None], size=window.shape[-3:],
                                mode="trilinear", align_corners=False)[0]
        flat = resized.flatten(start_dim=1)
        minimum = flat.min(dim=1).values[:, None, None, None]
        maximum = flat.max(dim=1).values[:, None, None, None]
        masks = (resized - minimum) / (maximum - minimum).clamp_min(1e-8)
        target_float = target.to(dtype=window.dtype)
        count = target_float.sum().clamp_min(1.0)
        scores = []
        with torch.inference_mode():
            batches = (window * masks[:, None]).split(score_batch_size)
            for masked in tqdm(batches, desc="ScoreCAM channel batches", unit="batch",
                               position=3, leave=False, disable=not show_progress):
                logits = _logits(model(masked))
                scores.append((logits[:, class_id] * target_float).sum(dim=(-3, -2, -1)) /
                              (count if protocol["reduction"] == "mean" else 1.0))
        weights = torch.softmax(torch.cat(scores), dim=0)
        cam = (weights[:, None, None, None] * activated).sum(dim=0).relu()
    else:
        raise ValueError(f"Unknown CAM family: {family}")
    return F.interpolate(cam[None, None], size=window.shape[-3:],
                         mode="trilinear", align_corners=False)[0, 0].detach()


def raw_gradient_cam(activation, gradient, family, rectify=True):
    """Unnormalized CAM, optionally signed; preserve magnitude before fusion."""
    if family == "gradcam":
        value = (activation * gradient.mean(dim=(-3, -2, -1), keepdim=True)).sum(dim=1, keepdim=True)
    elif family == "hirescam":
        value = (activation * gradient).sum(dim=1, keepdim=True)
    elif family == "layercam":
        value = (activation * gradient.relu()).sum(dim=1, keepdim=True)
    else:
        raise ValueError(f"Unknown gradient CAM: {family}")
    return value.relu() if rectify else value


def normalize(array):
    array = np.asarray(array, dtype=np.float32)
    low, high = float(array.min()), float(array.max())
    if high - low <= np.finfo(np.float32).eps:
        return np.zeros_like(array)
    return np.clip((array - low) / (high - low), 0.0, 1.0).astype(np.float32)


def generate(model, image: torch.Tensor, full_logits: torch.Tensor, class_id: int,
             method: str, layers, roi: tuple[int, ...], overlap: float,
             score_batch_size: int = 16, spacing: tuple[float, ...] = (1., 1., 1.),
             blend_mode: str = "gaussian", sigma_scale=0.125, cam_protocol=None,
             show_progress=False, target_mask=None):
    """Return a normalized map in the exact model input grid."""
    if method == "prediction_logits_minmax":
        return normalize(full_logits[0, class_id].detach().cpu().numpy())
    protocol = resolve_cam_protocol(cam_protocol)
    prediction = full_logits.argmax(dim=1)[0]
    if method == "prediction_mask_binary":
        return (prediction == class_id).cpu().numpy().astype(np.float32)
    if method == "prediction_distance_prior":
        from scipy.ndimage import distance_transform_edt
        return normalize(distance_transform_edt((prediction == class_id).cpu().numpy(),
                                                sampling=spacing))
    if method.startswith("multilayer_"):
        family = method.removeprefix("multilayer_")
        if family not in FAMILIES[:3]:
            raise ValueError(f"Unsupported multi-layer method: {method}")
        selected = [layer for _, layer in layers]
    elif "@" in method:
        family, layer_name = method.split("@", 1)
        if family not in FAMILIES:
            raise ValueError(f"Unknown method: {method}")
        selected = [tap for name, tap in layers if name == layer_name]
        if len(selected) != 1:
            raise ValueError(f"Unknown or ambiguous layer: {layer_name}")
    else:
        raise ValueError(f"Unknown method: {method}; use family@layer instead of L1/L2/L3")
    shape = tuple(image.shape[-3:])
    if target_mask is not None:
        target_mask = torch.as_tensor(target_mask, device=image.device, dtype=torch.bool)
        if tuple(target_mask.shape) != shape:
            raise ValueError("Fixed target mask must match the model input grid")
    accum = torch.zeros(shape, device=image.device, dtype=torch.float32)
    coverage = torch.zeros_like(accum)
    if blend_mode not in {"constant", "gaussian"}:
        raise ValueError(f"Unsupported blend mode: {blend_mode}")
    importance = (gaussian_importance(roi, image.device, sigma_scale)
                  if blend_mode == "gaussian" else torch.ones(roi, device=image.device))
    windows = list(window_slices(shape, roi, overlap))
    for spatial in tqdm(windows, desc="CAM windows", unit="window", position=2,
                        leave=False, disable=not show_progress):
        window = image[(slice(None), slice(None), *spatial)]
        target = prediction[spatial] == class_id
        if target_mask is not None:
            target = target_mask[spatial]
        elif protocol["target_region"] == "tile_prediction":
            with torch.inference_mode():
                target = _logits(model(window)).argmax(dim=1)[0] == class_id
        progress_options = {"show_progress": True} if show_progress else {}
        local = torch.stack([patch_cam(model, layer, window, class_id, target, family,
                                       score_batch_size, protocol, **progress_options)
                             for layer in selected]).mean(dim=0)
        accum[spatial] += local.float() * importance
        coverage[spatial] += importance
    return normalize((accum / coverage.clamp_min(1e-8)).relu().detach().cpu().numpy())
