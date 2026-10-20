import unittest
from unittest.mock import patch

import torch

from src.gcd.infrastructure.xai.runtime.model_runtime_loader import (
    ModelLoadStateDictError,
    ModelRuntimeLoader,
)


class _Cfg:
    model = object()
    ckpt = "checkpoint.pt"
    filename = "config.py"


class _Model(torch.nn.Module):
    def __init__(self, *, missing=None, unexpected=None) -> None:
        super().__init__()
        self.missing = list(missing or [])
        self.unexpected = list(unexpected or [])
        self.loaded = False

    def load_state_dict(self, _state_dict, strict=False):
        self.loaded = True
        return self.missing, self.unexpected


class _ErrorStore:
    def __init__(self) -> None:
        self.payloads = []

    def save_json(self, payload, suffix):
        self.payloads.append((payload, suffix))
        return "model_load_error.json"


class ModelRuntimeLoaderTests(unittest.TestCase):
    def test_explicit_cpu_device_and_dataparallel_keys_match_benchmark(self) -> None:
        model = _Model()
        cfg = _Cfg()
        cfg.inference = {"device": "cpu"}
        loader = ModelRuntimeLoader(build_model=lambda _cfg: model)
        with (
            patch("src.gcd.infrastructure.xai.runtime.model_runtime_loader.os.path.exists", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.load", return_value={"state_dict": {"module.weight": torch.ones(1)}}),
            patch.object(model, "load_state_dict", wraps=model.load_state_dict) as load,
        ):
            runtime = loader.load(cfg)
        self.assertEqual(str(runtime.device), "cpu")
        self.assertEqual(list(load.call_args.args[0]), ["weight"])

    def test_load_builds_model_loads_checkpoint_and_sets_eval(self) -> None:
        model = _Model()
        loader = ModelRuntimeLoader(build_model=lambda _cfg: model)

        with (
            patch(
                "src.gcd.infrastructure.xai.runtime.model_runtime_loader.os.path.exists",
                return_value=True,
            ),
            patch("torch.load", return_value={"state_dict": {"weight": torch.ones(1)}}),
        ):
            runtime = loader.load(_Cfg())

        self.assertIs(runtime.model, model)
        self.assertEqual(str(runtime.device), "cuda" if torch.cuda.is_available() else "cpu")
        self.assertEqual(runtime.checkpoint_path, "checkpoint.pt")
        self.assertTrue(model.loaded)
        self.assertFalse(model.training)

    def test_load_raises_when_checkpoint_is_missing(self) -> None:
        loader = ModelRuntimeLoader(build_model=lambda _cfg: _Model())

        with (
            patch(
                "src.gcd.infrastructure.xai.runtime.model_runtime_loader.os.path.exists",
                return_value=False,
            ),
            self.assertRaises(FileNotFoundError),
        ):
            loader.load(_Cfg())

    def test_load_state_dict_mismatch_is_saved_to_error_store(self) -> None:
        error_store = _ErrorStore()
        loader = ModelRuntimeLoader(
            build_model=lambda _cfg: _Model(missing=["a"], unexpected=["b"]),
            error_store=error_store,
        )

        with (
            patch(
                "src.gcd.infrastructure.xai.runtime.model_runtime_loader.os.path.exists",
                return_value=True,
            ),
            patch("torch.load", return_value={}),
            self.assertRaises(ModelLoadStateDictError) as raised,
        ):
            loader.load(_Cfg())

        self.assertEqual(raised.exception.error_file, "model_load_error.json")
        self.assertEqual(len(error_store.payloads), 1)
        payload, suffix = error_store.payloads[0]
        self.assertEqual(suffix, "model_load_error")
        self.assertEqual(payload["missing_keys"], ["a"])
        self.assertEqual(payload["unexpected_keys"], ["b"])
        self.assertIn("Missing keys (1)", str(raised.exception))
        self.assertIn("  - a", str(raised.exception))
        self.assertIn("Unexpected keys (1)", str(raised.exception))
        self.assertIn("  - b", str(raised.exception))
        self.assertIn("Checkpoint: checkpoint.pt", payload["details"])

    def test_mismatch_without_error_store_lists_layers_and_shapes(self) -> None:
        cfg = _Cfg()
        cfg.inference = {"device": "cpu"}
        for checkpoint, expected in [
            ({"extra.weight": torch.ones(1)}, ["Missing keys (2)", "  - weight", "  - bias",
                                                   "Unexpected keys (1)", "  - extra.weight"]),
            ({"weight": torch.ones(3, 1), "extra.weight": torch.ones(1)},
             ["Missing keys (1)", "  - bias", "Unexpected keys (1)", "  - extra.weight",
              "size mismatch for weight", "torch.Size([3, 1])", "torch.Size([2, 1])"]),
        ]:
            with (
                self.subTest(expected=expected),
                patch("src.gcd.infrastructure.xai.runtime.model_runtime_loader.os.path.exists", return_value=True),
                patch("torch.load", return_value={"state_dict": checkpoint}),
                self.assertRaises(ModelLoadStateDictError) as raised,
            ):
                ModelRuntimeLoader(build_model=lambda _: torch.nn.Linear(1, 2)).load(cfg)
            message = str(raised.exception)
            for detail in ["Checkpoint: checkpoint.pt", "Model: Linear", "Config: config.py", *expected]:
                self.assertIn(detail, message)
            self.assertEqual(raised.exception.error_file, "")


if __name__ == "__main__":
    unittest.main()
