from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..domain import (
    ControlPoint,
    DataRange,
    DatasetInput,
    TransferFunction,
    VolumeRecord,
    XaiComputeRequest,
    XaiComputeResult,
    OrganIntervention,
    OrganMaskRecord,
    OrganOcclusionResult,
    OrganOcclusionSpec,
)
from ..presentation.qt.workspace_models import (
    AnnotationMode,
    AnnotationState,
    Box2DAnnotation,
    Box3DAnnotation,
    PointAnnotation,
    SliceOrientation,
)
from ..infrastructure.volume_loading import VolumeLoadingService
from ..infrastructure.model_catalog import load_model_catalog
from ..infrastructure.organ_occlusion import (
    TotalSegmentatorOrganService,
    apply_organ_occlusion,
    prediction_metrics,
    result_metadata,
)


class TransferFunctionAppService:
    def serialize(
        self,
        transfer_function: TransferFunction,
        data_range: DataRange,
        canvas_width: float,
        canvas_height: float,
        *,
        include_alpha: bool = False,
    ) -> dict[str, Any]:
        control_points = []
        for point in transfer_function.control_points:
            x = point.position * canvas_width
            color = point.color
            if include_alpha and len(color) == 7:
                color = f"{color}FF"
            control_points.append(
                {
                    "x": float(x),
                    "color": color,
                    "opacity": float(point.opacity),
                }
            )
        return {
            "version": 1,
            "canvas": {"width": float(canvas_width), "height": float(canvas_height)},
            "data_range": {
                "min": float(data_range.min_value),
                "max": float(data_range.max_value),
            },
            "control_points": control_points,
        }

    def deserialize(
        self, payload: dict[str, Any], *, canvas_width: float, canvas_height: float
    ) -> tuple[TransferFunction, DataRange]:
        if int(payload.get("version", 1)) != 1:
            raise ValueError("Unsupported transfer function version.")
        source_canvas = payload.get("canvas", {})
        source_width = float(source_canvas.get("width", 400.0) or 400.0)
        data_range_payload = payload.get("data_range", {})
        data_range = DataRange(
            float(data_range_payload.get("min", 0.0)),
            float(data_range_payload.get("max", 1.0)),
        )
        control_points = []
        for item in payload.get("control_points", []):
            x = float(item.get("x", 0.0))
            opacity = float(item.get("opacity", 1.0))
            position = (x / max(source_width, 1.0)) if source_width else 0.0
            color = str(item.get("color", "#808080")).strip()
            if len(color) == 9:
                color = color[:7]
            if not color.startswith("#"):
                color = f"#{color}"
            control_points.append(ControlPoint(position, color.upper(), opacity))
        if not control_points:
            raise ValueError("Transfer function JSON does not contain control points.")
        return TransferFunction.from_iterable(control_points), data_range

    def load(
        self, path: str, *, canvas_width: float, canvas_height: float
    ) -> tuple[TransferFunction, DataRange]:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return self.deserialize(
            payload, canvas_width=canvas_width, canvas_height=canvas_height
        )

    def save(
        self,
        path: str,
        transfer_function: TransferFunction,
        data_range: DataRange,
        *,
        canvas_width: float,
        canvas_height: float,
    ) -> None:
        payload = self.serialize(
            transfer_function,
            data_range,
            canvas_width,
            canvas_height,
        )
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)


class VolumePersistenceService:
    def save(self, volume: VolumeRecord, path: str) -> str:
        import numpy as np
        import torch
        import torch.nn.functional as F
        import nibabel as nib

        target = str(path)
        if not target.lower().endswith((".nii", ".nii.gz")):
            target = f"{target}.nii.gz"

        data = torch.as_tensor(volume.data).detach().to(torch.float32)
        permute = volume.metadata.get("display_permute", (0, 1, 2))
        if data.ndim == 3 and len(permute) == 3:
            inverse = [0, 0, 0]
            for index, permute_index in enumerate(tuple(int(v) for v in permute)):
                inverse[permute_index] = index
            data = data.permute(*inverse)

        source_shape = tuple(int(v) for v in volume.source_shape)
        if data.ndim == 3 and source_shape and tuple(data.shape) != source_shape:
            data = F.interpolate(
                data.unsqueeze(0).unsqueeze(0),
                size=source_shape,
                mode="trilinear",
                align_corners=False,
            )[0, 0]

        affine = volume.source_affine
        if affine is None:
            affine = volume.metadata.get("source_affine", volume.metadata.get("affine"))
        if affine is None:
            spacing = tuple(float(v) for v in (volume.source_spacing or volume.spacing))
            affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype("float32")
        nii = nib.Nifti1Image(data.cpu().numpy().astype("float32"), affine=np.asarray(affine))
        nib.save(nii, target)
        return target


class WorkflowService:
    def __init__(
        self,
        engine,
        volume_loader: VolumeLoadingService | None = None,
        organ_service: TotalSegmentatorOrganService | None = None,
    ) -> None:
        self.engine = engine
        self.transfer_function_service = TransferFunctionAppService()
        self.volume_loader = volume_loader or getattr(engine, "volume_loader", None)
        self.organ_service = organ_service or TotalSegmentatorOrganService()

    def segment_organs(
        self, file_name: str, *, force: bool = False, device: str = "gpu"
    ) -> list[OrganMaskRecord]:
        return self.organ_service.run(file_name, force=force, device=device, task="total")

    def preview_organ_occlusion(
        self,
        dataset_input: DatasetInput,
        organ_masks: list[OrganMaskRecord],
        spec: OrganOcclusionSpec,
    ) -> tuple[object, object]:
        import torch

        source = torch.as_tensor(dataset_input.img0)[0].detach().cpu().numpy()
        spacing = self._source_spacing(dataset_input)
        occluded, modified = apply_organ_occlusion(
            source,
            {record.id: record for record in organ_masks},
            spec,
            spacing=spacing,
        )
        permute = tuple(int(v) for v in getattr(self.engine, "PERMUTE", (0, 1, 2)))
        return (
            torch.from_numpy(occluded).permute(*permute),
            torch.from_numpy(modified.astype("float32")).permute(*permute),
        )

    def compute_organ_occlusion(
        self,
        dataset_input: DatasetInput,
        *,
        organ_masks: list[OrganMaskRecord],
        spec: OrganOcclusionSpec,
        target_class: int,
        ground_truth=None,
        model_name: str = "",
        progress_callback=None,
    ) -> dict[str, Any]:
        import torch

        source_tensor = torch.as_tensor(dataset_input.img0)
        if source_tensor.ndim != 4 or int(source_tensor.shape[0]) != 1:
            raise ValueError("Organ Occlusion requires a channel-first 3D CT input.")
        source = source_tensor[0].detach().cpu().numpy()
        affine = dataset_input.origin_meta.get("affine")
        enabled_ids = {item.organ_id for item in spec.enabled()}
        for record in organ_masks:
            if record.id not in enabled_ids:
                continue
            from ..infrastructure.organ_occlusion import validate_mask_geometry

            validate_mask_geometry(source, affine, record.mask, record.affine)
        if callable(progress_callback):
            progress_callback({"current": 0, "total": 3})
        occluded, modified = apply_organ_occlusion(
            source,
            {record.id: record for record in organ_masks},
            spec,
            spacing=self._source_spacing(dataset_input),
        )
        if callable(progress_callback):
            progress_callback({"current": 1, "total": 3})

        original_prediction = self._predict_dataset(dataset_input, target_class)
        modified_img0 = dataset_input.img0.clone()
        modified_img0[0] = torch.as_tensor(
            occluded, dtype=modified_img0.dtype, device=modified_img0.device
        )
        perturbed_input = replace(
            dataset_input,
            img0=modified_img0,
            raw_display_data=torch.from_numpy(occluded).permute(
                *tuple(int(v) for v in getattr(self.engine, "PERMUTE", (0, 1, 2)))
            ),
            active_method_id="organ_occlusion",
            xai_cache_key="",
        )
        if callable(progress_callback):
            progress_callback({"current": 2, "total": 3})
        perturbed_prediction = self._predict_dataset(perturbed_input, target_class)
        permute = tuple(int(v) for v in getattr(self.engine, "PERMUTE", (0, 1, 2)))
        modified_display = torch.from_numpy(modified).permute(*permute)
        source_display = torch.from_numpy(source).permute(*permute)
        occluded_display = torch.from_numpy(occluded).permute(*permute)
        truth = ground_truth
        difference, metrics = prediction_metrics(
            original_prediction,
            perturbed_prediction,
            target_class,
            modified_display,
            valid_mask=torch.isfinite(source_display),
            ground_truth=truth,
        )
        metadata = dict(dataset_input.raw_display_metadata or dataset_input.display_metadata)
        result = OrganOcclusionResult(
            occluded_ct=occluded_display,
            original_prediction=original_prediction,
            perturbed_prediction=perturbed_prediction,
            difference=torch.from_numpy(difference),
            modified_mask=modified_display,
            metrics=metrics,
            spec=spec,
            metadata={
                "model_name": model_name,
                "target_class": int(target_class),
                "method": "organ_occlusion",
            },
        )
        if callable(progress_callback):
            progress_callback({"current": 3, "total": 3})
        common_metadata = {**metadata, **result_metadata(result)}
        spacing = tuple(float(v) for v in metadata.get("spacing", dataset_input.img1_spacing))
        return {
            "result": result,
            "dataset_input": perturbed_input,
            "renderable_items": [
                self._organ_renderable("Original prediction", "organ_occlusion_original_prediction", result.original_prediction, spacing, common_metadata, TransferFunction.label_preset()),
                self._organ_renderable("Occluded CT", "organ_occlusion_ct", result.occluded_ct, spacing, common_metadata, TransferFunction.base_preset()),
                self._organ_renderable("Perturbed prediction", "organ_occlusion_prediction", result.perturbed_prediction, spacing, common_metadata, TransferFunction.label_preset()),
                self._organ_renderable("Prediction difference", "organ_occlusion_difference", result.difference, spacing, common_metadata, TransferFunction.difference_preset()),
            ],
        }

    def _predict_dataset(self, dataset_input: DatasetInput, target_class: int):
        import torch
        import torch.nn.functional as F

        self.engine.load_dataset_input(dataset_input)
        self.engine.set_target_class(target_class)
        self.engine.prepare_xai_inputs(
            method="organ_occlusion",
            objective_id="predicted_mask_dice",
            method_params={},
        )
        self.engine.run_xai_method(
            layer="input", n1=0, n2=1, method="organ_occlusion", method_params={}
        )
        model_output = self.engine.model_output
        model_space = self.engine._inv_permute(model_output)
        source_shape = tuple(int(v) for v in tuple(dataset_input.origin_shape or ())[1:])
        restored = model_space
        if source_shape and tuple(restored.shape) != source_shape:
            restored = F.interpolate(
                restored.to(torch.float32).unsqueeze(0).unsqueeze(0),
                size=source_shape,
                mode="nearest",
            )[0, 0]
        permute = tuple(int(v) for v in getattr(self.engine, "PERMUTE", (0, 1, 2)))
        return restored.permute(*permute).round().to(dtype=torch.int16)

    @staticmethod
    def _source_spacing(dataset_input: DatasetInput) -> tuple[float, float, float]:
        import numpy as np

        affine = dataset_input.origin_meta.get("affine")
        if affine is None:
            return (1.0, 1.0, 1.0)
        spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
        return tuple(float(value if value > 0 else 1.0) for value in spacing)

    @staticmethod
    def _organ_renderable(
        name: str, method_id: str, data, spacing, metadata, transfer_function
    ) -> dict[str, object]:
        return {
            "name": name,
            "source": "organ_occlusion",
            "method_id": method_id,
            "data": data,
            "data_range": DataRange.from_data([data], method="minmax"),
            "transfer_function": transfer_function,
            "spacing": spacing,
            "metadata": dict(metadata),
            "shape": tuple(int(v) for v in data.shape),
        }

    def list_model_configs(self) -> list[dict[str, Any]]:
        return load_model_catalog()

    def set_config(self, config_path: str) -> None:
        self.engine.set_config(config_path)

    def list_current_model_layers(self) -> dict[str, Any]:
        return self.engine.model_layer_metadata()

    def list_cam_methods(self) -> list[dict[str, object]]:
        return self.engine.available_cam_methods("grad")

    def list_xai_method_families(self) -> list[dict[str, object]]:
        if hasattr(self.engine, "available_xai_method_families"):
            return self.engine.available_xai_method_families()
        return [
            {"id": "gradient", "title": "Gradient XAI", "button_label": "Gradient"},
            {
                "id": "perturbation",
                "title": "Perturbation XAI",
                "button_label": "Perturb",
            },
        ]

    def list_xai_methods(self, family: str | None = None) -> list[dict[str, object]]:
        if hasattr(self.engine, "available_xai_methods"):
            return self.engine.available_xai_methods(family)
        if family == "perturbation":
            return self.list_perturbation_methods()
        return self.list_cam_methods()

    def list_objectives(self, family: str | None = None) -> list[dict[str, object]]:
        return self.engine.available_objectives(family)

    def list_perturbation_methods(self) -> list[dict[str, object]]:
        return self.engine.available_cam_methods("perturbation")

    def load_input(
        self, file_name: str, target_class: int, method: str | None = None
    ) -> dict[str, Any]:
        self.engine.set_target_class(target_class)
        if self.volume_loader is not None and hasattr(self.engine, "_volume_load_config"):
            return self._load_input_with_volume_loader(file_name, target_class, method)
        messages = self.engine.load_volume(file_name)
        display_metadata = dict(self.engine.display_metadata)
        display_spacing = tuple(
            float(v)
            for v in display_metadata.get("spacing", self.engine.img1_spacing)
        )
        return {
            "file_name": file_name,
            "dataset_input": self.engine.dataset_input(),
            "layer_names": [],
            "selected_layer": "",
            "method_options": self.list_cam_methods(),
            "selected_method": method or self.engine.active_method_id,
            "objective_options": self.list_objectives("gradient"),
            "selected_objective": self.engine.active_objective_id,
            "feature_size": 0,
            "volume_data": self.engine.volume_data,
            "spacing": display_spacing,
            "display_metadata": display_metadata,
            "volume_data_range": DataRange.from_data(
                [self.engine.volume_data], method="minmax", expand_unit_interval=True
            ),
            "volume_transfer_function": TransferFunction.base_preset(),
            "messages": messages,
        }

    def _load_input_with_volume_loader(
        self, file_name: str, target_class: int, method: str | None
    ) -> dict[str, Any]:
        loaded = self.volume_loader.load(file_name, self.engine._volume_load_config())
        selected_method = method or self.engine.active_method_id
        dataset_input = DatasetInput(
            img0=loaded.img0,
            img1=None,
            origin_img=loaded.origin_img,
            origin_meta=dict(loaded.origin_meta),
            origin_shape=loaded.origin_shape,
            img1_spacing=loaded.display_spacing,
            display_metadata=dict(loaded.display_metadata),
            layers=dict(loaded.default_layers),
            file_name=file_name,
            target_class=target_class,
            active_method_id=selected_method,
            active_objective_id=getattr(
                self.engine, "active_objective_id", "predicted_target_mask"
            ),
            xai_cache_key="",
            raw_display_data=loaded.display_volume,
            raw_spacing=loaded.display_spacing,
            raw_display_metadata=dict(loaded.display_metadata),
        )
        return {
            "file_name": file_name,
            "dataset_input": dataset_input,
            "layer_names": [],
            "selected_layer": "",
            "method_options": self.list_cam_methods(),
            "selected_method": selected_method,
            "objective_options": self.list_objectives("gradient"),
            "selected_objective": dataset_input.active_objective_id,
            "feature_size": 0,
            "volume_data": loaded.display_volume,
            "spacing": loaded.display_spacing,
            "display_metadata": dict(loaded.display_metadata),
            "volume_data_range": DataRange.from_data(
                [loaded.display_volume], method="minmax", expand_unit_interval=True
            ),
            "volume_transfer_function": TransferFunction.base_preset(),
            "messages": list(loaded.messages),
        }

    def compute_dataset_result(
        self,
        dataset_input: DatasetInput,
        *,
        target_class: int,
        layer: str | None,
        n1: int,
        n2: int,
        method: str,
        result_name: str,
        objective_id: str = "predicted_target_mask",
        method_params: dict[str, object] | None = None,
    ) -> dict[str, Any]:
        effective_objective_id = (
            "predicted_mask_dice"
            if method.startswith("perturb") and objective_id == "predicted_target_mask"
            else objective_id
        )
        result = self.compute_xai(
            dataset_input,
            XaiComputeRequest(
                target_class=target_class,
                layer=layer,
                n1=n1,
                n2=n2,
                method=method,
                objective_id=effective_objective_id,
                result_name=result_name,
                method_params=method_params,
            ),
        )
        return {
            "dataset_input": result.dataset_input,
            "layer_names": list(result.layer_names),
            "selected_layer": result.selected_layer,
            "method_options": list(result.method_options),
            "selected_method": result.selected_method,
            "objective_options": list(result.objective_options),
            "selected_objective": result.selected_objective,
            "feature_size": result.feature_size,
            "volume_data_range": result.volume_data_range,
            "renderable_item": {
                "name": result.volume.display_name,
                "source": result.volume.source,
                "method_id": result.volume.method_id,
                "data": result.volume.data,
                "data_range": result.volume.data_range,
                "transfer_function": result.volume.transfer_function,
                "spacing": result.volume.spacing,
                "metadata": result.volume.metadata,
                "shape": result.volume.shape,
            },
        }

    def compute_xai(
        self, dataset_input: DatasetInput, request: XaiComputeRequest
    ) -> XaiComputeResult:
        self.engine.load_dataset_input(dataset_input)
        self.engine.set_target_class(request.target_class)
        preparation_params = dict(request.method_params or {})
        resolver = getattr(self.engine, "_resolve_cam_method", None)
        method_uses_layers = bool(
            callable(resolver) and resolver(request.method).uses_layer_controls
        )
        if request.layer and method_uses_layers:
            preparation_params["_selected_layer"] = request.layer
        if request.method == "scorecam":
            preparation_params.update(
                {
                    "_selected_layer": request.layer or "",
                    "_feature_start": int(request.n1),
                    "_feature_stop": int(request.n2),
                }
            )
        if not preparation_params:
            preparation_params = None
        self.engine.prepare_xai_inputs(
            method=request.method,
            objective_id=request.objective_id,
            method_params=preparation_params,
        )
        run_xai_method = getattr(self.engine, "run_xai_method", None)
        compute = run_xai_method if callable(run_xai_method) else self.engine.compute_cam
        selected_layer = compute(
            layer=request.layer,
            n1=request.n1,
            n2=request.n2,
            method=request.method,
            method_params=request.method_params,
        )
        display_cam = (
            self.engine.to_raw_display_space(self.engine.cam)
            if hasattr(self.engine, "to_raw_display_space")
            else self.engine.cam
        )
        display_metadata = dict(
            getattr(self.engine, "display_metadata", dataset_input.display_metadata)
        )
        display_spacing = tuple(
            float(v)
            for v in display_metadata.get(
                "spacing",
                getattr(self.engine, "img1_spacing", dataset_input.img1_spacing),
            )
        )
        cam_data_range = DataRange.from_data(
            [display_cam], method="minmax", expand_unit_interval=True
        )
        volume_data_range = DataRange.from_data([self.engine.volume_data], method="minmax")
        default_transfer = TransferFunction.heatmap_preset()
        family = "perturbation" if request.method.startswith("perturb") else "gradient"
        if hasattr(self.engine, "_resolve_cam_method"):
            family = getattr(self.engine._resolve_cam_method(request.method), "family", family)
        method_options = self.list_xai_methods(family)
        objective_options = self.engine.available_objectives(family)
        model_key = self.engine.model_identity() if hasattr(self.engine, "model_identity") else ""
        model_name = str(
            (request.method_params or {}).get("model_name")
            or Path(str(getattr(self.engine.cfg, "filename", "model"))).stem
        )
        dataset_name = Path(dataset_input.file_name).name.removesuffix(".nii.gz").removesuffix(".nii")
        prediction_volume = None
        if getattr(self.engine, "model_output", None) is not None:
            model_output = self.engine.model_output
            display_prediction = (
                self.engine.prediction_to_raw_display_space(model_output)
                if hasattr(self.engine, "prediction_to_raw_display_space")
                else model_output
            )
            prediction_range = DataRange.from_data([display_prediction], method="minmax")
            prediction_volume = VolumeRecord(
                id="",
                dataset_id="",
                display_name=f"{dataset_name}_{model_name}_prediction",
                source="prediction",
                method_id="model_prediction",
                data=display_prediction,
                data_range=prediction_range,
                transfer_function=TransferFunction.label_preset(),
                spacing=display_spacing,
                metadata=display_metadata,
                shape=tuple(int(v) for v in display_prediction.shape),
                source_base_item_id="",
                source_shape=tuple(int(v) for v in display_prediction.shape),
                source_spacing=display_spacing,
                source_affine=display_metadata.get("affine"),
                plugin_metadata={
                    "model_name": model_name,
                    "model_key": model_key,
                    "config_path": str(getattr(self.engine.cfg, "filename", "")),
                    "data_kind": "class_prediction",
                },
            )
        return XaiComputeResult(
            dataset_input=self.engine.dataset_input(),
            layer_names=tuple(
                getattr(self.engine, "available_layer_names", ())
                or self.engine.layers.keys()
            ),
            selected_layer=selected_layer,
            method_options=tuple(method_options),
            selected_method=self.engine.active_method_id,
            objective_options=tuple(objective_options),
            selected_objective=self.engine.active_objective_id,
            feature_size=int(self.engine.layers[selected_layer]),
            volume=VolumeRecord(
                id="",
                dataset_id="",
                display_name=request.result_name,
                source="xai",
                method_id=request.method,
                data=display_cam,
                data_range=cam_data_range,
                transfer_function=default_transfer,
                spacing=display_spacing,
                metadata=display_metadata,
                shape=tuple(int(v) for v in display_cam.shape),
                source_base_item_id="",
                source_shape=tuple(int(v) for v in display_cam.shape),
                source_spacing=display_spacing,
                source_affine=display_metadata.get("affine"),
                plugin_metadata={
                    "model_name": (request.method_params or {}).get("model_name"),
                    "requested_layer": request.layer,
                    "selected_layer": selected_layer,
                    "target_class": request.target_class,
                    "method_params": dict(request.method_params or {}),
                },
            ),
            volume_data_range=volume_data_range,
            prediction_volume=prediction_volume,
            model_key=model_key,
        )

    def compute_cam(
        self,
        *,
        layer: str | None,
        n1: int,
        n2: int,
        method: str | None = None,
        cam_transfer_function: TransferFunction | None = None,
        volume_transfer_function: TransferFunction | None = None,
    ) -> dict[str, Any]:
        selected_layer = self.engine.compute_cam(
            layer=layer,
            n1=n1,
            n2=n2,
            method=method,
        )
        cam_data_range = DataRange.from_data(
            [self.engine.cam], method="minmax", expand_unit_interval=True
        )
        volume_data_range = DataRange.from_data(
            [self.engine.volume_data], method="minmax"
        )
        return {
            "layer_names": list(
                getattr(self.engine, "available_layer_names", ())
                or self.engine.layers.keys()
            ),
            "selected_layer": selected_layer,
            "method_options": self.list_cam_methods(),
            "selected_method": self.engine.active_method_id,
            "objective_options": self.list_objectives("gradient"),
            "selected_objective": self.engine.active_objective_id,
            "feature_size": self.engine.layers[selected_layer],
            "render_request": {
                "volumes": [self.engine.volume_data, self.engine.cam],
                "spacing": [self.engine.img1_spacing, self.engine.img1_spacing],
                "metadata": [
                    self.engine.display_metadata,
                    self.engine.display_metadata,
                ],
            },
            "cam_data_range": cam_data_range,
            "volume_data_range": volume_data_range,
            "cam_transfer_function": cam_transfer_function
            or TransferFunction.heatmap_preset(),
            "volume_transfer_function": volume_transfer_function
            or TransferFunction.base_preset(),
        }


class AnnotationJsonService:
    def serialize(self, state: AnnotationState) -> dict[str, Any]:
        return {
            "version": 1,
            "mode": state.mode.value,
            "point_size": int(state.point_size),
            "active_roi_box_id": state.active_roi_box_id,
            "selected_annotation_id": state.selected_annotation_id,
            "points": [
                {
                    "id": item.id,
                    "space": item.space,
                    "position": [float(v) for v in item.position],
                    "size": int(item.size),
                    "source_viewer_id": item.source_viewer_id,
                }
                for item in state.points
            ],
            "boxes_2d": [
                {
                    "id": item.id,
                    "orientation": item.orientation.value,
                    "slice_index": int(item.slice_index),
                    "rect": [float(v) for v in item.rect],
                    "source_viewer_id": item.source_viewer_id,
                }
                for item in state.boxes_2d
            ],
            "boxes_3d": [
                {
                    "id": item.id,
                    "min_corner": [float(v) for v in item.min_corner],
                    "max_corner": [float(v) for v in item.max_corner],
                    "is_roi_target": bool(item.is_roi_target),
                }
                for item in state.boxes_3d
            ],
        }

    def deserialize(self, payload: dict[str, Any]) -> AnnotationState:
        if int(payload.get("version", 1)) != 1:
            raise ValueError("Unsupported annotation JSON version.")
        state = AnnotationState(
            mode=AnnotationMode(str(payload.get("mode", AnnotationMode.OFF.value))),
            point_size=max(1, int(payload.get("point_size", 8))),
            active_roi_box_id=payload.get("active_roi_box_id"),
            selected_annotation_id=payload.get("selected_annotation_id"),
            points=[
                PointAnnotation(
                    id=str(item["id"]),
                    space=str(item.get("space", "voxel")),
                    position=tuple(float(v) for v in item.get("position", [0, 0, 0])),
                    size=max(1, int(item.get("size", 8))),
                    source_viewer_id=str(item.get("source_viewer_id", "")),
                )
                for item in payload.get("points", [])
            ],
            boxes_2d=[
                Box2DAnnotation(
                    id=str(item["id"]),
                    orientation=SliceOrientation(
                        str(item.get("orientation", SliceOrientation.AXIAL.value))
                    ),
                    slice_index=int(item.get("slice_index", 0)),
                    rect=tuple(float(v) for v in item.get("rect", [0, 0, 0, 0])),
                    source_viewer_id=str(item.get("source_viewer_id", "")),
                )
                for item in payload.get("boxes_2d", [])
            ],
            boxes_3d=[
                Box3DAnnotation(
                    id=str(item["id"]),
                    min_corner=tuple(float(v) for v in item.get("min_corner", [0, 0, 0])),
                    max_corner=tuple(float(v) for v in item.get("max_corner", [0, 0, 0])),
                    is_roi_target=bool(item.get("is_roi_target", False)),
                )
                for item in payload.get("boxes_3d", [])
            ],
        )
        return state

    def load(self, path: str) -> AnnotationState:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return self.deserialize(payload)

    def save(self, path: str, state: AnnotationState) -> None:
        payload = self.serialize(state)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
