import unittest
from types import SimpleNamespace
import numpy as np
import torch

from src.gcd.infrastructure.xai.runtime.model_runtime_loader import ModelRuntimeLoader
from src.gcd.infrastructure.xai.methods.benchmark_cam import feature_layers, generate
from src.gcd.infrastructure.xai.sanity_metrics import map_similarity


class SanityTests(unittest.TestCase):
    def test_random_state_is_reproducible_and_does_not_read_checkpoint(self):
        loader = ModelRuntimeLoader(build_model=lambda cfg: torch.nn.Conv3d(1, 2, 1))
        cfg = dict(model={}, ckpt=None, inference={'device': 'cpu'}, initialization={'mode': 'random', 'seed': 7})
        from mmengine import Config
        before = torch.random.get_rng_state().clone()
        first = loader.load(Config(cfg)).model
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        second = loader.load(Config(cfg)).model
        self.assertTrue(torch.equal(first.weight, second.weight))
        from src.gcd.infrastructure.xai.runtime.model_identity import model_identity
        identity = model_identity(cfg)
        cfg['initialization']['seed'] = 8
        self.assertFalse(torch.equal(first.weight, loader.load(Config(cfg)).model.weight))
        self.assertNotEqual(identity, model_identity(cfg))
        cfg['ckpt'] = 'missing.pth'
        with self.assertRaises(ValueError):
            loader.load(Config(cfg))

    def test_fixed_mask_prevents_empty_predicted_class_from_zeroing_cam(self):
        model = torch.nn.Sequential(torch.nn.Conv3d(1, 2, 1)).eval()
        with torch.no_grad():
            model[0].weight[:] = 1
            model[0].bias[:] = torch.tensor([10., 0.])
        image = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2)
        logits = model(image)
        layers = feature_layers(model, ('0',))
        protocol = dict(target_region='tile_prediction', reduction='sum', relu_stage='after_fusion')
        legacy = generate(model, image, logits, 1, 'gradcam@0', layers, (2, 2, 2), 0, cam_protocol=protocol)
        fixed = generate(model, image, logits, 1, 'gradcam@0', layers, (2, 2, 2), 0, cam_protocol=protocol,
                         target_mask=np.ones((2, 2, 2), bool))
        self.assertEqual(float(legacy.max()), 0)
        self.assertGreater(float(fixed.max()), 0)

    def test_constant_maps_have_undefined_similarity(self):
        values = np.arange(10, dtype=np.float32)
        self.assertIsNone(map_similarity(values, np.zeros(10), np.ones(10, bool))['spearman'])
        self.assertAlmostEqual(map_similarity(values, values, np.ones(10, bool))['spearman'], 1)

    def test_retained_ui_logits_preserve_prediction_and_display_permutation(self):
        from dataclasses import replace
        from src.gcd.infrastructure.xai.methods import XaiMethodRegistry
        from src.gcd.infrastructure.xai.engine.core_engine import GradCamEngine
        from src.gcd.infrastructure.xai.tiling.tile_strategy import SlidingWindowTileStrategy
        from src.gcd.infrastructure.xai.tiling.tile_collector import TileCollector, TileCollectionRequest
        from src.gcd.infrastructure.xai.runners.xai_cam_runner import XaiCamRunner, XaiCamRunRequest
        model = torch.nn.Sequential(torch.nn.Conv3d(1, 2, 1)).eval()
        model.xai_layer_targets = {'0': '0'}
        image = torch.linspace(0, 1, 24).reshape(1, 2, 3, 4)
        plan = SlidingWindowTileStrategy().plan(input_shape=(2, 3, 4), patch_size=(2, 3, 4), stride=1)
        objective = GradCamEngine._predicted_target_mask_objective
        method = XaiMethodRegistry.default(objective).resolve('gradcam')
        params = dict(_selected_layer='0', _objective_id='predicted_target_mask', _blend_mode='constant')
        collected = TileCollector().collect(TileCollectionRequest(model=model, device=torch.device('cpu'),
            model_input=image, method=method, objective=objective, target_class=1,
            tile_plan=plan, method_params=params))
        request = XaiCamRunRequest(method=method, patches=collected.patches, layers=collected.layers,
            img1=image, size=4, stride=1, permute=(2, 0, 1), default_layer='0', layer='0',
            tile_plan=plan, method_params=params, retain_fused_logits=True)
        result = XaiCamRunner().run(request)
        with torch.no_grad():
            expected = model(image[None])[0].permute(0, 3, 1, 2)
        torch.testing.assert_close(result.fused_logits, expected)
        torch.testing.assert_close(result.fused_logits.argmax(0).to(torch.uint8), result.model_output)
        default_result = XaiCamRunner().run(replace(request, retain_fused_logits=False))
        self.assertIsNone(default_result.fused_logits)
        torch.testing.assert_close(default_result.cam, result.cam)
        torch.testing.assert_close(default_result.model_output, result.model_output)


if __name__ == '__main__':
    unittest.main()
