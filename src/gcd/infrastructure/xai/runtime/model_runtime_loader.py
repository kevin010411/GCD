from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class ModelLoadStateDictError(RuntimeError):
    def __init__(self, message: str, *, error_file: str) -> None:
        super().__init__(message)
        self.error_file = error_file
        self.skip_error_store = True


@dataclass(frozen=True)
class ModelRuntime:
    model: Any
    device: Any
    checkpoint_path: str


class ModelRuntimeLoader:
    def __init__(
        self,
        *,
        build_model: Callable[[object], Any],
        error_store: object | None = None,
    ) -> None:
        self._build_model = build_model
        self.error_store = error_store

    def load(self, cfg) -> ModelRuntime:
        import torch

        getter = getattr(cfg, "get", None)
        inference = getter("inference", {}) if callable(getter) else getattr(cfg, "inference", {})
        configured_device = str(inference.get("device", "auto"))
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                              if configured_device == "auto" else configured_device)
        initialization = getter("initialization", {}) if callable(getter) else {}
        if initialization.get("mode") == "random":
            # An explicit opt-in, never a fallback for an invalid checkpoint.
            if cfg.ckpt is not None:
                raise ValueError("Random initialization requires ckpt=None")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(initialization["seed"]))
                model = self._build_model(cfg.model)
            return ModelRuntime(model=model.to(device).eval(), device=device,
                                checkpoint_path="")
        model = self._build_model(cfg.model).to(device)
        checkpoint_path = str(cfg.ckpt)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        pth = torch.load(checkpoint_path, map_location="cpu")
        state_dict = pth["state_dict"].copy() if "state_dict" in pth else pth.copy()
        if state_dict and all(str(key).startswith("module.") for key in state_dict):
            state_dict = {str(key).removeprefix("module."): value for key, value in state_dict.items()}
        load_error = None
        try:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
        except RuntimeError as exc:
            # PyTorch includes layer names and checkpoint/model shapes here.
            load_error = exc
            model_keys = model.state_dict().keys()
            missing = [key for key in model_keys if key not in state_dict]
            unexpected = [key for key in state_dict if key not in model_keys]
        if missing or unexpected or load_error is not None:
            details = [
                "Model load failed because checkpoint parameters do not match the model.",
                f"Checkpoint: {checkpoint_path}",
                f"Model: {type(model).__name__}",
                f"Config: {getattr(cfg, 'filename', None)}",
                f"Missing keys ({len(missing)}): expected by model, absent from checkpoint",
                *[f"  - {key}" for key in missing],
                f"Unexpected keys ({len(unexpected)}): present in checkpoint, absent from model",
                *[f"  - {key}" for key in unexpected],
            ]
            if load_error is not None:
                details.append(f"PyTorch load_state_dict details:\n{load_error}")
            message = "\n".join(details)
            error_path = self._save_model_load_error(
                cfg=cfg,
                checkpoint_path=checkpoint_path,
                missing=missing,
                unexpected=unexpected,
                details=message,
            )
            raise ModelLoadStateDictError(
                (
                    message
                    + (
                        f"\nError details saved to: {error_path}"
                        if error_path
                        else ""
                    )
                ),
                error_file=str(error_path) if error_path else "",
            ) from load_error
        model.eval()
        return ModelRuntime(
            model=model,
            device=device,
            checkpoint_path=checkpoint_path,
        )

    def _save_model_load_error(
        self,
        *,
        cfg,
        checkpoint_path: str,
        missing,
        unexpected,
        details: str,
    ) -> str | None:
        if self.error_store is None:
            return None
        return self.error_store.save_json(
            {
                "error_type": "model_load_error",
                "config_path": getattr(cfg, "filename", None),
                "checkpoint_path": checkpoint_path,
                "details": details,
                "missing_count": len(missing),
                "missing_keys": list(missing),
                "unexpected_count": len(unexpected),
                "unexpected_keys": list(unexpected),
            },
            suffix="model_load_error",
        )
