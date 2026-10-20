"""Audit every resolved model cfg against its checkpoint on CPU.

Run from the project root: uv run python tools/audit_checkpoints.py
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/checkpoint_audit.json')
    args = parser.parse_args()
    os.chdir(ROOT)
    # mmengine/YAPF must not use a cache outside this checkout.
    import platformdirs
    cache = ROOT / 'output/checkpoint_audit_cache'
    cache.mkdir(parents=True, exist_ok=True)
    platformdirs.user_cache_dir = lambda *a, **kw: str(cache)
    import tempfile
    tempfile.tempdir = str(cache)
    import torch
    torch.set_num_threads(2)
    from mmengine import Config
    import src.model  # register model constructors
    print('Model registry loaded', flush=True)
    from src.utils import build_model

    catalog = json.loads((ROOT / 'config/model_catalog.json').read_text(encoding='utf-8'))
    entries = {item['config']: item for item in catalog['models']}
    rows = []
    for path in sorted((ROOT / 'config/model').glob('*.py')):
        print(f'Checking {path.name}', flush=True)
        entry = entries.get('model/' + path.name)
        row = dict(config=path.relative_to(ROOT).as_posix(),
                   enabled=entry['enabled'] if entry else None)
        model = payload = state = None
        try:
            cfg = Config.fromfile(str(path))
            checkpoint = Path(cfg.ckpt)
            checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
            row.update(checkpoint=str(checkpoint), model_type=cfg.model.type,
                       output_classes=cfg.model.get('out_channels', cfg.model.get('num_classes')))
            if not checkpoint.is_file():
                row['status'] = 'missing'
            else:
                payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
                state = payload.get('state_dict', payload)
                if state and all(str(key).startswith('module.') for key in state):
                    state = {key.removeprefix('module.'): value for key, value in state.items()}
                model = build_model(cfg.model)
                model.load_state_dict(state, strict=True)
                row.update(status='compatible', runtime_class=type(model).__name__,
                           state_keys=len(state), epoch=payload.get('epoch'))
                if entry and entry['output_classes'] != row['output_classes']:
                    raise ValueError('Catalog output_classes differs from model config')
        except Exception as exc:
            row.update(status='error', error=str(exc))
        finally:
            del model, payload, state
            gc.collect()
        rows.append(row)
        print(f"{row['status']:10} {path.name}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    print(f'Report: {args.output}', flush=True)
    return int(any(row['enabled'] is not False and row['status'] != 'compatible' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
