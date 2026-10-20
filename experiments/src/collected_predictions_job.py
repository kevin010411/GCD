"""以共用推論服務產生原始空間預測，並整理到既有 collected 資料夾。"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--configs", nargs="+", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/mwhs"))
    parser.add_argument("--output", type=Path, default=Path("output/collected"))
    args = parser.parse_args()
    from experiments.src.runtime_cache import configure_runtime_cache
    configure_runtime_cache()
    import nibabel as nib
    import numpy as np
    import torch
    from mmengine import Config
    from tqdm.auto import tqdm
    from src.gcd.infrastructure.preprocessing import load_image
    from src.gcd.infrastructure.xai.evaluation import ConfiguredPredictor, export_prediction

    images = {case: (args.data / f"{case}.nii.gz").resolve() for case in args.cases}
    for path in [*images.values(), *args.configs]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # 先檢查既有原始檔，避免覆寫不同內容。
    for case, source in images.items():
        target = args.output / case / f"{case}_original.nii.gz"
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError(f"原始檔已存在且內容不同：{target}")
    for case, source in tqdm(images.items(), desc="複製原始影像", unit="case"):
        target = args.output / case / f"{case}_original.nii.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        if sha256(target) != sha256(source):
            raise ValueError(f"原始影像複製驗證失敗：{target}")

    records = []
    manifest = args.output / "prediction_manifest.json"
    with tqdm(total=len(args.configs) * len(images), desc="模型預測", unit="case") as progress:
        for config_path in args.configs:
            cfg = Config.fromfile(str(config_path))
            predictor = ConfiguredPredictor(cfg)
            model_name = config_path.stem.removesuffix("_legacy_ui")
            for case, source in images.items():
                progress.set_postfix_str(f"{case} | {config_path.stem}")
                started = time.perf_counter()
                image_meta = load_image(source, cfg, roi=tuple(cfg.inference.roi_size))
                batch = image_meta.as_tensor().unsqueeze(0).to(predictor.runtime.device, dtype=torch.float32)
                logits = predictor.logits(batch)
                predicted, probability = predictor.readout(logits, 1)
                target = args.output / case / model_name / f"{case}_{config_path.stem}_prediction.nii.gz"
                export_prediction(predicted, np.asarray(image_meta.affine), source, target)
                original, result = nib.load(str(source)), nib.load(str(target))
                if result.shape != original.shape or not np.allclose(result.affine, original.affine, atol=1e-6, rtol=0):
                    raise ValueError(f"預測影像幾何驗證失敗：{target}")
                labels, counts = np.unique(np.asarray(result.dataobj), return_counts=True)
                if not set(labels.tolist()).issubset({0, 1, 2, 3}):
                    raise ValueError(f"預測類別驗證失敗：{target}")
                record = dict(case=case, model_config=str(config_path.resolve()),
                              resolved_config=cfg.pretty_text, checkpoint=str(Path(cfg.ckpt).resolve()),
                              checkpoint_sha256=sha256(cfg.ckpt), source=str(source),
                              source_sha256=sha256(source), output=str(target.resolve()),
                              output_sha256=sha256(target), shape=list(result.shape), affine=result.affine.tolist(),
                              dtype=str(result.get_data_dtype()), class_voxels=dict(zip(map(str, labels), map(int, counts))),
                              seconds=time.perf_counter() - started)
                records.append(record)
                manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
                del image_meta, batch, logits, predicted, probability, original, result
                progress.update(1)
            del predictor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f"完成 {len(records)} 份預測與 {len(images)} 份原始影像：{args.output.resolve()}")


if __name__ == "__main__":
    main()
