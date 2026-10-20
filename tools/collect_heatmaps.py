"""收集 benchmark 的原始空間熱圖，以完整實驗資訊重新命名。

範例:python tools/collect_heatmaps.py --input output/my_run --output output/collected
預設保留上層分類：run/case/method/heatmap_original_space.nii.gz
會輸出為 run/case/重新命名.nii.gz。使用 --flat 可恢復舊版平鋪輸出。
使用 --workers 8 指定執行緒數量，--workers 1 可循序處理。
只預覽：加入 --dry-run。工具只複製檔案，不修改來源或 NIfTI 內容。
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import shutil
from pathlib import Path
from tqdm.auto import tqdm


def slug(value):
    """產生可在 Windows 使用的檔名片段。"""
    result = re.sub(r"[^\w.\-]+", "_", str(value)).strip("_.")
    if not result:
        raise ValueError(f"無法產生檔名：{value!r}")
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


DEFAULT_WORKERS = min(8, (os.cpu_count() or 1) + 4)


def parallel_rows(function, items, workers, description, show_progress):
    """維持輸入順序，進度列只由主執行緒更新。"""
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(tqdm(
            executor.map(function, items), total=len(items), desc=description,
            unit="file", dynamic_ncols=True, disable=not show_progress,
        ))


def plan_collection(input_root, output_root, show_progress=True,
                    workers=DEFAULT_WORKERS, flat=False):
    sources = sorted(input_root.rglob("heatmap_original_space.nii.gz"))
    sources = [source for source in sources if not source.is_relative_to(output_root)]

    def plan_row(source):
        summary_path = source.parent / "summary.json"
        if not summary_path.is_file():
            raise ValueError(f"缺少 summary.json，無法可靠命名：{source}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        protocol_path = next(
            (
                parent / "protocol.json"
                for parent in source.parents
                if (parent / "protocol.json").is_file()
            ),
            None,
        )
        if protocol_path is None:
            raise ValueError(f"缺少 protocol.json：{source}")
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        method = summary["method"]
        layers = summary.get("layers") or protocol.get("layers")
        if "@" in method:
            family, layer = method.split("@", 1)
        elif re.fullmatch(r".+_L[123]", method):
            family, position = method.rsplit("_L", 1)
            if not isinstance(layers, list) or len(layers) < int(position):
                raise ValueError(f"無法還原舊版層名稱：{source}")
            layer = layers[int(position) - 1]
        elif method.startswith("multilayer_"):
            family = method
            if not isinstance(layers, list) or not layers:
                raise ValueError(f"缺少多層資訊：{source}")
            layer = "__".join(layers)
        elif method.startswith("prediction_"):
            family, layer = method, "output"
        else:
            raise ValueError(f"不支援的方法標記：{method}")
        # GCD 的 HiResCAM 是本實驗所稱的 XResCAM。
        family = family.replace("hirescam", "xrescam")
        if layer == "model.1.submodule.1.submodule.1.submodule":
            layer = "bottleneck"
        config_path = protocol["model_config"]["path"]
        # 同時支援 Windows 與 POSIX 紀錄中的 cfg 路徑。
        model = config_path.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".py")
        # 提取時不要求同一輪實驗；run ID 僅記錄來源，不作為通過條件。
        run_id = summary.get("run_id") or protocol.get("run_id")
        metadata = dict(
            case=summary["case"],
            model=model,
            class_id=protocol["class_id"],
            method=family,
            layer=layer,
            run_id=run_id,
            protocol_run_id=protocol.get("run_id"),
        )
        filename = (
            "_".join(
                slug(part)
                for part in (
                    metadata["case"],
                    model,
                    f"class{metadata['class_id']}",
                    family,
                    layer,
                )
            )
            + ".nii.gz"
        )
        # 最末層的方法資料夾由原有命名的熱圖取代，保留其餘來源層級。
        relative_parent = source.parent.relative_to(input_root)
        category = Path() if flat else relative_parent.parent
        destination = output_root / category / filename
        if len(filename) > 240:
            raise ValueError(f"檔名過長，請縮短層名稱：{filename}")
        return dict(
            source=str(source),
            destination=str(destination),
            protocol=str(protocol_path),
            **metadata,
        )

    rows = parallel_rows(plan_row, sources, workers, "讀取熱圖資訊", show_progress)
    if not rows:
        raise ValueError(f"未找到 heatmap_original_space.nii.gz：{input_root}")
    names = [row["destination"].casefold() for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("多個來源產生相同目標路徑；請保留分類（勿用 --flat），或縮小輸入目錄。")
    return rows


def check_row(row):
    target = Path(row["destination"])
    row["sha256"] = digest(Path(row["source"]))
    if target.exists() and (
        not target.is_file() or digest(target) != row["sha256"]
    ):
        raise ValueError(f"目標已存在且內容不同：{target}")
    return row


def copy_row(row):
    target = Path(row["destination"])
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(row["source"], target)
        if digest(target) != row["sha256"]:
            raise RuntimeError(f"複製後 SHA256 不符：{target}")
    return row


def collect(input_root, output_root, dry_run=False, show_progress=True,
            workers=DEFAULT_WORKERS, flat=False):
    if workers < 1:
        raise ValueError("workers 必須大於或等於 1。")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if not input_root.is_dir():
        raise ValueError(f"輸入資料夾不存在：{input_root}")
    if input_root == output_root or input_root.is_relative_to(output_root):
        raise ValueError("輸出資料夾不可等於或包含輸入資料夾。")
    rows = plan_collection(input_root, output_root, show_progress, workers, flat)
    # 先檢查全部目標，再開始複製；同內容可續跑，不覆寫不同內容。
    if dry_run:
        for row in rows:
            tqdm.write(str(Path(row["destination"]).relative_to(output_root)))
    else:
        rows = parallel_rows(check_row, rows, workers, "檢查檔案", show_progress)
        parallel_rows(copy_row, rows, workers, "提取熱圖", show_progress)
    if not dry_run:
        manifest = output_root / "heatmap_manifest.json"
        manifest.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        f"{'預覽' if dry_run else '收集完成'}：{len(rows)} 張熱圖；輸出：{output_root}"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="遞迴搜尋的實驗資料夾"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="集中存放重新命名熱圖的資料夾"
    )
    parser.add_argument("--dry-run", action="store_true", help="只顯示預計檔名，不複製")
    parser.add_argument("--no-progress", action="store_true", help="關閉 tqdm 進度列")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"平行執行緒數量（預設 {DEFAULT_WORKERS}，設為 1 可循序處理）",
    )
    parser.add_argument("--flat", action="store_true", help="舊版平鋪輸出，不保留上層分類")
    args = parser.parse_args()
    try:
        collect(args.input, args.output, args.dry_run, not args.no_progress,
                args.workers, args.flat)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"錯誤：{error}\n")


if __name__ == "__main__":
    main()
