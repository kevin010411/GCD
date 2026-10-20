"""Reproducible checkpoint/random CAM experiment, with a fixed-target control."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from mmengine import Config

from src.gcd.infrastructure.xai.evaluation import ConfiguredPredictor, load_case, export_prediction
from src.gcd.infrastructure.xai.methods.benchmark_cam import feature_layers, generate, window_slices
from src.gcd.infrastructure.xai.benchmark_metrics import overlap
from src.gcd.infrastructure.xai.sanity_metrics import map_similarity
from experiments.src.benchmark_runner import _export_heatmap


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def plot_case(output, model, case, class_id, seeds, families):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base = output / model / case
    data = np.load(base / 'case.npz')
    volume, label = data['image'], data['label']
    target = label == class_id
    z = int(np.argmax(target.sum(axis=(0, 1))))
    for protocol in ('legacy_ui', 'fixed_trained_target'):
        fig, axes = plt.subplots(len(families), len(seeds) + 2, figsize=(17, 12), squeeze=False)
        for r, family in enumerate(families):
            ax = axes[r, 0]
            ax.imshow(volume[:, :, z].T, cmap='gray', origin='lower', vmin=0, vmax=1)
            if target[:, :, z].any():
                ax.contour(target[:, :, z].T, levels=[.5], colors=['cyan'], linewidths=.6)
            ax.set_title(f'{family}: CT / GT')
            for c, state in enumerate(['checkpoint'] + [f'random_{seed}' for seed in seeds], 1):
                cam = np.load(base / state / protocol / f'{family}.npy')
                axes[r, c].imshow(volume[:, :, z].T, cmap='gray', origin='lower', vmin=0, vmax=1)
                heat = axes[r, c].imshow(cam[:, :, z].T, cmap='turbo', origin='lower', vmin=0, vmax=1, alpha=.65)
                axes[r, c].set_title(state + (' [ZERO]' if np.ptp(cam) <= 1e-7 else ''))
            for ax in axes[r]:
                ax.axis('off')
        fig.suptitle(f'{model} / {case} / class {class_id} / {protocol} / same slice z={z}\nGlobal volume min-max per map; cyan=GT; common 0..1 color scale')
        fig.colorbar(heat, ax=axes.ravel().tolist(), fraction=.015, pad=.01)
        fig.savefig(base / f'{protocol}.png', dpi=140, bbox_inches='tight')
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['patient0041', 'patient0001'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--models', nargs='+', default=['unet_3d', 'unetcnx'])
    parser.add_argument('--methods', nargs='+', default=['gradcam', 'hirescam', 'layercam', 'scorecam'])
    parser.add_argument('--class-id', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path('output/cam_sanity_20261007_v2'))
    parser.add_argument('--score-batch-size', type=int, default=2)
    args = parser.parse_args(argv)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    import subprocess
    revision = subprocess.check_output(['git', '-c', 'safe.directory=D:/KevinFu/GCD', 'rev-parse', 'HEAD'], text=True).strip()
    sources = [Path(__file__), Path('src/gcd/infrastructure/xai/methods/benchmark_cam.py'),
               Path('src/gcd/infrastructure/xai/runtime/model_runtime_loader.py'),
               Path('src/gcd/infrastructure/xai/evaluation.py'), Path('src/gcd/infrastructure/preprocessing.py'),
               Path('src/gcd/infrastructure/xai/sanity_metrics.py')]
    record = dict(arguments={**vars(args), 'output': str(output.resolve())}, revision=revision,
                  sources={str(p): digest(p) for p in sources},
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0), precision='FP32 TF32 disabled',
                  fixed_target='checkpoint full-volume argmax class mask, held fixed across all states',
                  legacy_target='each state uses its own tile argmax class mask',
                  similarity='seeded sample <=200000 voxels; full grid and image>0 separately; ties included',
                  xrescam='Current GCD XResCAM aliases HiResCAM; no separate algorithm', models={})
    for model_name in args.models:
        cfg = Config.fromfile(f'config/model/{model_name}_legacy_ui.py')
        record['models'][model_name] = dict(config=cfg.pretty_text, checkpoint=str(Path(cfg.ckpt).resolve()),
                                           checkpoint_sha256=digest(cfg.ckpt))
    protocol_path = output / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != record:
        raise ValueError('Existing output has a different protocol; choose a new --output')
    write_json(protocol_path, record)
    similarities, predictions = [], []
    for model_name in args.models:
        cfg = Config.fromfile(f'config/model/{model_name}_legacy_ui.py')
        cfg.inference.device = 'cuda'
        roi = tuple(cfg.inference.roi_size)
        for case in args.cases:
            print(f'CASE {model_name} {case}', flush=True)
            image_path, label_path = Path(f'data/chgh/{case}.nii.gz'), Path(f'data/chgh/{case}_gt.nii.gz')
            image_meta, label_meta = load_case(image_path, label_path, cfg, roi=roi)
            image = image_meta.as_tensor().unsqueeze(0).to('cuda', dtype=torch.float32)
            volume = image[0, 0].cpu().numpy()
            label = label_meta.as_tensor()[0].cpu().numpy().astype(np.uint8)
            base = output / model_name / case
            base.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(base / 'case.npz', image=volume, label=label, affine=np.asarray(image_meta.affine))
            write_json(base / 'inputs.json', dict(image_sha256=digest(image_path), label_sha256=digest(label_path),
                       shape=list(volume.shape), affine=np.asarray(image_meta.affine).tolist(),
                       tiles=len(list(window_slices(volume.shape, roi, cfg.inference.overlap)))))
            fixed_target = None
            trained_maps = {}
            for state, seed in [('checkpoint', None)] + [(f'random_{s}', s) for s in args.seeds]:
                state_cfg = cfg.copy()
                if seed is not None:
                    state_cfg.ckpt = None
                    state_cfg.initialization = dict(mode='random', seed=seed)
                predictor = ConfiguredPredictor(state_cfg)
                logits = predictor.logits(image)
                pred, prob = predictor.readout(logits, args.class_id)
                if seed is None:
                    fixed_target = pred == args.class_id
                    np.save(base / 'fixed_target.npy', fixed_target)
                state_dir = base / state
                state_dir.mkdir(exist_ok=True)
                export_prediction(pred, np.asarray(image_meta.affine), image_path, state_dir / 'prediction.nii.gz')
                np.save(state_dir / 'prediction.npy', pred.astype(np.uint8))
                row = dict(model=model_name, case=case, state=state,
                           class1_dice=overlap(pred == args.class_id, label == args.class_id)[0],
                           predicted_target_voxels=int((pred == args.class_id).sum()),
                           fixed_target_voxels=int(fixed_target.sum()),
                           probability_in_fixed_target=float(prob[fixed_target].mean()) if fixed_target.any() else None)
                row['foreground_macro_dice'] = float(np.mean([overlap(pred == c, label == c)[0] for c in (1, 2, 3)]))
                predictions.append(row)
                print('PRED ' + json.dumps(row), flush=True)
                layers = feature_layers(predictor.runtime.model, (cfg.default_layer,))
                for protocol in ('legacy_ui', 'fixed_trained_target'):
                    for family in args.methods:
                        directory = state_dir / protocol
                        directory.mkdir(exist_ok=True)
                        path = directory / f'{family}.npy'
                        started = time.monotonic()
                        if path.exists():
                            cam = np.load(path)
                        else:
                            cam = generate(predictor.runtime.model, image, logits, args.class_id,
                                           f'{family}@{cfg.default_layer}', layers, roi, cfg.inference.overlap,
                                           args.score_batch_size, tuple(cfg.preprocessing.spacing),
                                           blend_mode=cfg.inference.blend_mode, sigma_scale=cfg.inference.sigma_scale,
                                           cam_protocol=cfg.cam_protocol,
                                           target_mask=fixed_target if protocol == 'fixed_trained_target' else None)
                            if cam.shape != volume.shape or not np.isfinite(cam).all():
                                raise ValueError('Invalid CAM')
                            np.save(path, cam)
                            _export_heatmap(cam, np.asarray(image_meta.affine), image_path, directory / f'{family}.nii.gz')
                        key = (protocol, family)
                        if seed is None:
                            trained_maps[key] = cam
                        else:
                            comparison = dict(model=model_name, case=case, state=state, protocol=protocol, method=family,
                                              reference_constant=bool(np.ptp(trained_maps[key]) <= 1e-7),
                                              candidate_constant=bool(np.ptp(cam) <= 1e-7))
                            for domain, mask in [('full', np.ones(volume.shape, bool)), ('body', volume > 0)]:
                                comparison.update({f'{domain}_{k}': v for k, v in map_similarity(trained_maps[key], cam, mask).items()})
                            similarities.append(comparison)
                        print(f'MAP {model_name} {case} {state} {protocol} {family} {time.monotonic()-started:.1f}s constant={np.ptp(cam)<=1e-7}', flush=True)
                        save_csv(output / 'similarities.csv', similarities) if similarities else None
                        save_csv(output / 'predictions.csv', predictions)
                del logits, predictor, layers
                gc.collect()
                torch.cuda.empty_cache()
            plot_case(output, model_name, case, args.class_id, args.seeds, args.methods)
            del image, trained_maps
            gc.collect()
            torch.cuda.empty_cache()
    write_json(output / 'complete.json', dict(predictions=len(predictions), comparisons=len(similarities)))
    print('COMPLETE ' + str(output.resolve()), flush=True)
