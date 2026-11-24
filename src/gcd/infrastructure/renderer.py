from __future__ import annotations

import numpy as np

from src.gcd.domain.volume_opacity import volume_array
from src.gcd.presentation.qt.annotation_geometry import has_meaningful_3d_box_drag
from src.utils.utils import timer


def _vtk_direction_matrix(metadata: dict[str, object]) -> np.ndarray | None:
    direction = metadata.get("vtk_direction")
    if direction is None:
        return None
    try:
        axes = np.asarray(direction, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if axes.shape != (3, 3):
        return None
    # Metadata stores one direction vector per VTK axis. VTK's direction matrix
    # maps voxel coordinates to physical space with those vectors as columns.
    return axes.T


def _direction_user_matrix(
    origin: tuple[float, float, float], direction_matrix: np.ndarray | None
):
    if direction_matrix is None:
        return None
    from vtkmodules.vtkCommonMath import vtkMatrix4x4

    matrix = vtkMatrix4x4()
    matrix.Identity()
    origin_vector = np.asarray(origin, dtype=np.float32)
    translation = origin_vector - direction_matrix @ origin_vector
    for row in range(3):
        for col in range(3):
            matrix.SetElement(row, col, float(direction_matrix[row, col]))
        matrix.SetElement(row, 3, float(translation[row]))
    return matrix


def _apply_vtk_direction(volume, origin, metadata: dict[str, object]) -> np.ndarray | None:
    direction_matrix = _vtk_direction_matrix(metadata)
    if direction_matrix is None:
        return direction_matrix
    matrix = _direction_user_matrix(origin, direction_matrix)
    if matrix is not None:
        volume.SetUserMatrix(matrix)
    return direction_matrix


_SOURCE_OPACITY_POINTS = [(0.0, 0.0), (1.0, 1.0)]


def _build_vtk_image_data(
    data, spacing, origin, metadata: dict[str, object], *, voxel_opacity=None
):
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.util import numpy_support

    source_array = volume_array(data)

    # GPU volume rendering supports these scalar types across the image and
    # label volumes used by GCD.  In particular, do not expand uint8/uint16
    # segmentation labels to float32.  Float64 and unsupported NumPy dtypes
    # are normalized to float32 because the VTK GPU mapper's float64 support
    # is inconsistent across drivers.
    supported_dtypes = {
        np.dtype(np.float32),
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.int16),
    }
    target_dtype = (
        source_array.dtype
        if source_array.dtype in supported_dtypes
        else np.float32
    )
    np_array = np.ascontiguousarray(source_array, dtype=target_dtype)
    vtk_source = np_array.reshape(-1)
    if voxel_opacity is not None:
        if voxel_opacity.shape != np_array.shape:
            raise ValueError("Voxel opacity must match the target volume shape.")
        vtk_source = np.empty((np_array.size, 2), dtype=np.float32)
        vtk_source[:, 0] = np_array.reshape(-1)
        vtk_source[:, 1] = voxel_opacity.ravel()

    vtk_array = numpy_support.numpy_to_vtk(
        vtk_source,
        deep=False,
        array_type=numpy_support.get_vtk_array_type(vtk_source.dtype),
    )
    image_data = vtkImageData()
    dims = (int(np_array.shape[2]), int(np_array.shape[1]), int(np_array.shape[0]))
    image_data.SetDimensions(*dims)
    vtk_spacing = tuple(metadata.get("vtk_spacing", spacing))
    vtk_origin = tuple(metadata.get("vtk_origin", origin))
    image_data.SetSpacing(*vtk_spacing)
    image_data.SetOrigin(*vtk_origin)
    image_data.GetPointData().SetScalars(vtk_array)
    # ``numpy_to_vtk(..., deep=False)`` does not own ``vtk_source``.  Keep a
    # Python reference on the vtkImageData as an additional lifetime guard;
    # renderer volume records also retain the 3-D backing array.
    image_data._numpy_backing_array = vtk_source
    return np_array, image_data, vtk_spacing, vtk_origin


def _abort_vtk_event(obj) -> None:
    abort = getattr(obj, "AbortFlagOn", None)
    if callable(abort):
        abort()


class Roi3DInteractionController:
    def __init__(self, renderer: "VtkVolumeRenderer") -> None:
        self.renderer = renderer
        self.mode = "off"

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.renderer._reset_annotation_interaction_state()

    def handles_left_mouse(self) -> bool:
        return self.mode in {"point", "box"}

    def on_left_button_press(self, obj) -> bool:
        if not self.handles_left_mouse():
            return False
        x, y = self.renderer.interactor.GetEventPosition()
        picked = self.renderer._pick_annotation_actor(x, y)
        if picked is not None:
            kind = picked[0]
            if kind == "box":
                self.renderer._emit_annotation_event(
                    "select_annotation", {"annotation_id": picked[1]}
                )
                if self.mode == "box":
                    world = self.renderer._pick_world(x, y)
                    if world is not None:
                        voxel = self.renderer._clamp_voxel(
                            self.renderer._world_to_voxel(world)
                        )
                        box = self.renderer._box_by_id(picked[1])
                        if box is not None:
                            self.renderer.dragging_box_id = picked[1]
                            self.renderer.dragging_box_anchor = voxel
                            self.renderer.dragging_box_initial_bounds = (
                                tuple(float(v) for v in box["min_corner"]),
                                tuple(float(v) for v in box["max_corner"]),
                            )
                _abort_vtk_event(obj)
                return True
            if kind == "point":
                self.renderer._emit_annotation_event(
                    "select_annotation", {"annotation_id": picked[1]}
                )
                _abort_vtk_event(obj)
                return True
            if kind == "handle":
                self.renderer._emit_annotation_event(
                    "select_annotation", {"annotation_id": picked[1]}
                )
                if self.mode == "box":
                    self.renderer.dragging_handle = picked
                    self.renderer.dragging_box_id = picked[1]
                    self.renderer.drag_box_corner_index = picked[2]
                _abort_vtk_event(obj)
                return True

        world = self.renderer._pick_world(x, y)
        if world is None:
            return False
        voxel = self.renderer._clamp_voxel(self.renderer._world_to_voxel(world))
        if self.mode == "point":
            self.renderer._emit_annotation_event("add_point_3d", {"position": voxel})
            _abort_vtk_event(obj)
            return True
        if self.mode == "box":
            self.renderer.box_creation_start = voxel
            self.renderer.box_creation_active = True
            self.renderer.preview_box = (voxel, voxel)
            self.renderer._update_preview_box()
            _abort_vtk_event(obj)
            return True
        return False

    def on_mouse_move(self, obj) -> bool:
        if not self.handles_left_mouse():
            return False
        x, y = self.renderer.interactor.GetEventPosition()
        world = self.renderer._pick_world(x, y)
        if world is None:
            return False
        voxel = self.renderer._clamp_voxel(self.renderer._world_to_voxel(world))
        if (
            self.renderer.dragging_handle is not None
            and self.renderer.dragging_box_id is not None
        ):
            self.renderer._emit_annotation_event(
                "resize_box_3d",
                {
                    "annotation_id": self.renderer.dragging_box_id,
                    "corner_index": self.renderer.drag_box_corner_index,
                    "position": voxel,
                },
            )
            _abort_vtk_event(obj)
            return True
        if (
            self.renderer.dragging_box_id is not None
            and self.renderer.dragging_box_anchor is not None
            and self.renderer.dragging_box_initial_bounds is not None
        ):
            start = self.renderer.dragging_box_anchor
            delta = tuple(float(voxel[i]) - float(start[i]) for i in range(3))
            self.renderer._emit_annotation_event(
                "move_box_3d",
                {
                    "annotation_id": self.renderer.dragging_box_id,
                    "delta": delta,
                    "initial_min_corner": self.renderer.dragging_box_initial_bounds[0],
                    "initial_max_corner": self.renderer.dragging_box_initial_bounds[1],
                },
            )
            _abort_vtk_event(obj)
            return True
        if (
            self.mode == "box"
            and self.renderer.box_creation_active
            and self.renderer.box_creation_start is not None
        ):
            self.renderer.preview_box = (self.renderer.box_creation_start, voxel)
            self.renderer._update_preview_box()
            _abort_vtk_event(obj)
            return True
        return False

    def on_left_button_release(self, obj) -> bool:
        if not self.handles_left_mouse():
            return False
        if self.renderer.dragging_handle is not None:
            self.renderer.dragging_handle = None
            self.renderer.dragging_box_id = None
            self.renderer.drag_box_corner_index = None
            self.renderer.dragging_box_anchor = None
            self.renderer.dragging_box_initial_bounds = None
            _abort_vtk_event(obj)
            return True
        if self.renderer.dragging_box_anchor is not None:
            self.renderer.dragging_box_id = None
            self.renderer.dragging_box_anchor = None
            self.renderer.dragging_box_initial_bounds = None
            _abort_vtk_event(obj)
            return True
        if (
            self.mode != "box"
            or not self.renderer.box_creation_active
            or self.renderer.box_creation_start is None
        ):
            return False
        x, y = self.renderer.interactor.GetEventPosition()
        world = self.renderer._pick_world(x, y)
        if world is None:
            self.renderer._reset_box_creation_state()
            self.renderer.render()
            return False
        voxel = self.renderer._clamp_voxel(self.renderer._world_to_voxel(world))
        if has_meaningful_3d_box_drag(self.renderer.box_creation_start, voxel):
            self.renderer._emit_annotation_event(
                "add_box_3d",
                {"min_corner": self.renderer.box_creation_start, "max_corner": voxel},
            )
        self.renderer._reset_box_creation_state()
        self.renderer.render()
        _abort_vtk_event(obj)
        return True


class VtkVolumeRenderer:
    def __init__(self, vtk_widget) -> None:
        from vtkmodules.vtkInteractionStyle import (
            vtkInteractorStyleTrackballCamera,
            vtkInteractorStyleUser,
        )
        from vtkmodules.vtkRenderingCore import vtkRenderer

        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        import vtkmodules.vtkRenderingVolumeOpenGL2  # noqa: F401

        self.vtk_widget = vtk_widget
        self._closed = False
        self.renderer = vtkRenderer()
        self.background_color = (0.0, 0.0, 0.0)
        self.renderer.SetBackground(*self.background_color)
        self.render_window = self.vtk_widget.GetRenderWindow()
        self.render_window.AddRenderer(self.renderer)
        self.render_window.SetNumberOfLayers(2)
        self.plane_overlay_renderer = vtkRenderer()
        self.plane_overlay_renderer.SetLayer(1)
        self.plane_overlay_renderer.SetBackgroundAlpha(0.0)
        self.plane_overlay_renderer.PreserveDepthBufferOff()
        self.plane_overlay_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self.render_window.AddRenderer(self.plane_overlay_renderer)
        self.interactor = self.render_window.GetInteractor()
        self.camera_interactor_style = vtkInteractorStyleTrackballCamera()
        # Use volume bounds when camera interaction updates the clipping range.
        self.camera_interactor_style.SetDefaultRenderer(self.renderer)
        self.annotation_interactor_style = vtkInteractorStyleUser()
        self.disabled_camera_interactor_style = vtkInteractorStyleUser()
        self.camera_interaction_enabled = True
        self.interactor.SetInteractorStyle(self.camera_interactor_style)

        self.volumes = []
        self.rotating = False
        self.timer_id = None
        self.rotation_speed = 0.5
        self.initial_camera = None
        self.observer_tag = None
        self.annotation_mode = "off"
        self.annotation_event_handler = None
        self.organ_pick_handler = None
        self.annotation_point_size = 8
        self.annotation_points = []
        self.annotation_boxes = []
        self.selected_annotation_id = None
        self.active_roi_box_id = None
        self.annotation_point_actors = {}
        self.annotation_box_actors = {}
        self.annotation_handle_actors = {}
        self.annotation_actor_map = {}
        self.preview_box = None
        self.preview_box_actor = None
        self.dragging_handle = None
        self.dragging_box_id = None
        self.drag_box_corner_index = None
        self.dragging_box_anchor = None
        self.dragging_box_initial_bounds = None
        self.box_creation_start = None
        self.box_creation_active = False
        self.volume_shape = (0, 0, 0)
        self.plane_state: dict[str, object] = {
            "enabled": False,
            "visible": False,
            "center": [0.0, 0.0, 0.0],
            "normal": [0.0, 0.0, 1.0],
            "rotation": [0.0, 0.0, 0.0],
            "show_rotation_axes": True,
            "show_translation_arrows": True,
            "size": 100.0,
            "clipping_enabled": False,
            "keep_side": "positive",
        }
        self.plane_actor = None
        self.plane_normal_actor = None
        self.plane_axis_actors = []
        self._vtk_clipping_plane = None
        self.plane_interaction_handler = None
        self.plane_widget = None
        self.plane_representation = None
        self.plane_orientation_widget = None
        self.plane_orientation_representation = None
        self.plane_translation_handles = []
        self.roi_interaction_controller = Roi3DInteractionController(self)
        self.add_axes_indicator()
        self.annotation_interactor_style.AddObserver(
            "LeftButtonPressEvent", self._on_left_button_press, 1.0
        )
        self.camera_interactor_style.AddObserver(
            "EndInteractionEvent", self._on_organ_interaction_finished
        )
        self.annotation_interactor_style.AddObserver(
            "MouseMoveEvent", self._on_mouse_move, 1.0
        )
        self.annotation_interactor_style.AddObserver(
            "LeftButtonReleaseEvent", self._on_left_button_release, 1.0
        )

    def set_background_color(self, color, *, render: bool = True) -> None:
        self.background_color = tuple(float(value) for value in color)
        self.renderer.SetBackground(*self.background_color)
        self.renderer.GradientBackgroundOff()
        self._update_axes_label_color()
        if render:
            self.render()

    def _update_axes_label_color(self) -> None:
        foreground = 0.0 if sum(self.background_color) > 1.5 else 1.0
        axes = self.orientation_widget.GetOrientationMarker()
        for caption in (
            axes.GetXAxisCaptionActor2D(),
            axes.GetYAxisCaptionActor2D(),
            axes.GetZAxisCaptionActor2D(),
        ):
            prop = caption.GetCaptionTextProperty()
            prop.SetColor(foreground, foreground, foreground)
            prop.ShadowOff()

    def add_axes_indicator(self) -> None:
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor

        axes = vtkAxesActor()
        axes.SetTotalLength(1.0, 1.0, 1.0)
        axes.SetShaftTypeToCylinder()
        axes.SetCylinderRadius(0.02)
        axes.SetConeRadius(0.1)
        axes.SetXAxisLabelText("X")
        axes.SetYAxisLabelText("Y")
        axes.SetZAxisLabelText("Z")

        self.orientation_widget = vtkOrientationMarkerWidget()
        self.orientation_widget.SetOrientationMarker(axes)
        self._update_axes_label_color()
        self.orientation_widget.SetInteractor(self.interactor)
        self.orientation_widget.SetViewport(0.8, 0.0, 1.0, 0.2)
        self.orientation_widget.SetEnabled(1)
        self.orientation_widget.InteractiveOff()

    def add_volume_data(
        self,
        data,
        spacing,
        color_settings=None,
        opacity_settings=None,
        visible: bool = True,
        origin=(0.0, 0.0, 0.0),
        metadata: dict[str, object] | None = None,
        render: bool = True,
        *,
        voxel_opacity=None,
    ) -> int:
        from vtkmodules.vtkRenderingCore import vtkVolume, vtkVolumeProperty
        from vtkmodules.vtkRenderingVolume import vtkGPUVolumeRayCastMapper

        metadata = metadata or {}
        np_array, image_data, vtk_spacing, vtk_origin = _build_vtk_image_data(
            data, spacing, origin, metadata, voxel_opacity=voxel_opacity
        )

        prop = vtkVolumeProperty()
        prop.ShadeOn()
        prop.SetInterpolationTypeToLinear()
        prop.SetAmbient(0.4)
        prop.SetDiffuse(0.6)
        prop.SetSpecular(0.4)

        mapper = vtkGPUVolumeRayCastMapper()
        mapper.SetInputData(image_data)

        volume = vtkVolume()
        volume.SetProperty(prop)
        volume.SetMapper(mapper)
        vtk_direction = _apply_vtk_direction(volume, vtk_origin, metadata)

        cset = color_settings if color_settings is not None else []
        oset = opacity_settings if opacity_settings is not None else []
        if voxel_opacity is not None:
            prop.IndependentComponentsOff()
        self._apply_transfer_functions_to_property(
            prop, cset, _SOURCE_OPACITY_POINTS if voxel_opacity is not None else oset
        )

        port = len(self.volumes)
        volume.SetVisibility(1 if visible else 0)
        self.renderer.AddVolume(volume)

        self.volumes.append(
            {
                "image": image_data,
                "numpy_backing": np_array,
                "mapper": mapper,
                "volume": volume,
                "prop": prop,
                "color": list(cset),
                "opacity": list(oset),
                "voxel_opacity": voxel_opacity,
                "affine": self._render_affine(
                    vtk_origin, vtk_spacing, vtk_direction
                ),
                "inverse_affine": None,
            }
        )
        self.volumes[-1]["inverse_affine"] = self._safe_inverse_affine(
            self.volumes[-1]["affine"]
        )

        self.volume_shape = tuple(int(v) for v in np_array.shape)
        self.renderer.ResetCameraClippingRange()
        self.store_initial_camera()
        self._rebuild_annotation_actors()
        if render:
            self.render()
        return port

    def update_volume_data(
        self,
        index: int,
        data,
        spacing,
        metadata: dict[str, object] | None = None,
        *,
        render: bool = True,
    ) -> bool:
        if not (0 <= int(index) < len(self.volumes)):
            return False
        metadata = metadata or {}
        volume_item = self.volumes[int(index)]
        np_array, image_data, vtk_spacing, vtk_origin = _build_vtk_image_data(
            data, spacing, (0.0, 0.0, 0.0), metadata,
            voxel_opacity=volume_item.get("voxel_opacity"),
        )
        volume_item["image"] = image_data
        volume_item["numpy_backing"] = np_array
        volume_item["mapper"].SetInputData(image_data)
        vtk_direction = _apply_vtk_direction(
            volume_item["volume"], vtk_origin, metadata
        )
        volume_item["affine"] = self._render_affine(
            vtk_origin, vtk_spacing, vtk_direction
        )
        volume_item["inverse_affine"] = self._safe_inverse_affine(
            volume_item["affine"]
        )
        self.volume_shape = tuple(int(v) for v in np_array.shape)
        volume_item["mapper"].Modified()
        volume_item["volume"].Modified()
        self.renderer.ResetCameraClippingRange()
        if render:
            self.render()
        return True

    def clear_volumes(self, *, render: bool = True) -> None:
        if self.plane_widget is not None:
            self.plane_widget.SetEnabled(0)
        if self.plane_orientation_widget is not None:
            self.plane_orientation_widget.SetEnabled(0)
        for record in self.plane_translation_handles:
            record["widget"].SetEnabled(0)
        self.renderer.RemoveAllViewProps()
        self.add_axes_indicator()
        self.volumes = []
        self.plane_actor = None
        self.plane_normal_actor = None
        self.annotation_point_actors = {}
        self.annotation_box_actors = {}
        self.annotation_handle_actors = {}
        self.annotation_actor_map = {}
        self._rebuild_plane_actor()
        self._sync_plane_widget()
        if render:
            self.render()

    def show_volumes(
        self,
        volumes: list[object],
        spacing: list[tuple[float, float, float]],
        metadata: list[dict[str, object] | None] | None = None,
        *,
        render_settings: list[dict[str, object]] | None = None,
    ) -> None:
        with timer("渲染"):
            self.clear_volumes(render=False)
            metadata_items = metadata if metadata is not None else [None] * len(volumes)
            setting_items = (
                render_settings
                if render_settings is not None
                else [{} for _ in volumes]
            )
            for data, space, meta, settings in zip(
                volumes, spacing, metadata_items, setting_items
            ):
                if data is not None and space is not None:
                    self.add_volume_data(
                        data,
                        space,
                        color_settings=settings.get("color"),
                        opacity_settings=settings.get("opacity"),
                        visible=bool(settings.get("visible", True)),
                        metadata=meta,
                        render=False,
                        voxel_opacity=settings.get("voxel_opacity"),
                    )
            self.render()

    def set_volume_transfer_functions(
        self,
        index,
        color_settings,
        opacity_settings,
        *,
        visible: bool | None = None,
        render: bool = True,
    ) -> None:
        if not (0 <= index < len(self.volumes)):
            return
        volume = self.volumes[index]
        volume["color"] = list(color_settings or [])
        volume["opacity"] = list(opacity_settings or [])
        if visible is not None:
            volume["volume"].SetVisibility(1 if visible else 0)
        self._apply_transfer_functions_to_property(
            volume["prop"], volume["color"],
            _SOURCE_OPACITY_POINTS
            if volume.get("voxel_opacity") is not None
            else volume["opacity"],
        )
        if render:
            self.render()

    def set_volume_opacities(self, updates: dict[int, np.ndarray | None]) -> None:
        changed_inputs = []
        for index, alpha in updates.items():
            volume = self.volumes[index]
            previous = volume.get("voxel_opacity")
            image = volume["image"]
            if alpha is not None and previous is not None:
                image._numpy_backing_array[:, 1] = alpha.ravel()
                image.GetPointData().GetScalars().Modified()
                image.Modified()
            elif (alpha is None) != (previous is None):
                _, image, _, _ = _build_vtk_image_data(
                    volume["numpy_backing"], image.GetSpacing(), image.GetOrigin(),
                    {}, voxel_opacity=alpha,
                )
                volume["image"] = image
                changed_inputs.append(volume)
            volume["voxel_opacity"] = alpha
        if changed_inputs:
            self._connect_opacity_inputs(changed_inputs)

    def _connect_opacity_inputs(self, volumes) -> None:
        for volume in volumes:
            alpha = volume["voxel_opacity"]
            volume["mapper"].SetInputData(volume["image"])
            prop = volume["prop"]
            prop.SetIndependentComponents(alpha is None)
            self._apply_transfer_functions_to_property(
                prop, volume["color"],
                _SOURCE_OPACITY_POINTS if alpha is not None else volume["opacity"],
            )

    def _apply_transfer_functions_to_property(
        self, prop, color_settings, opacity_settings
    ) -> None:
        from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
        from vtkmodules.vtkRenderingCore import vtkColorTransferFunction

        pwf = vtkPiecewiseFunction()
        for value, opacity in opacity_settings:
            pwf.AddPoint(float(value), float(opacity))
        prop.SetScalarOpacity(pwf)

        ctf = vtkColorTransferFunction()
        for value, red, green, blue in color_settings:
            ctf.AddRGBPoint(float(value), float(red), float(green), float(blue))
        prop.SetColor(ctf)

    def replace_camera(self) -> None:
        snapshot = self.camera_state_for_visible_volumes()
        if snapshot is None:
            return
        self.apply_camera_state(snapshot)
        self.store_initial_camera()

    def camera_state_for_visible_volumes(
        self,
    ) -> dict[str, tuple[float, float, float] | float] | None:
        if not self.volumes:
            return None
        xmin, xmax, ymin, ymax, zmin, zmax = [
            np.inf,
            -np.inf,
            np.inf,
            -np.inf,
            np.inf,
            -np.inf,
        ]
        visible_bounds_found = False
        for volume in self.volumes:
            if not self._volume_is_visible(volume):
                continue
            bounds = self._volume_bounds(volume)
            visible_bounds_found = True
            xmin = min(xmin, bounds[0])
            xmax = max(xmax, bounds[1])
            ymin = min(ymin, bounds[2])
            ymax = max(ymax, bounds[3])
            zmin = min(zmin, bounds[4])
            zmax = max(zmax, bounds[5])

        if not visible_bounds_found:
            for volume in self.volumes:
                bounds = self._volume_bounds(volume)
                xmin = min(xmin, bounds[0])
                xmax = max(xmax, bounds[1])
                ymin = min(ymin, bounds[2])
                ymax = max(ymax, bounds[3])
                zmin = min(zmin, bounds[4])
                zmax = max(zmax, bounds[5])

        if not np.isfinite([xmin, xmax, ymin, ymax, zmin, zmax]).all():
            return None

        center = ((xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5)
        distance = max(xmax - xmin, ymax - ymin, zmax - zmin) * 2.0
        if distance <= 0.0:
            distance = 1.0
        parallel_scale = max(ymax - ymin, xmax - xmin, zmax - zmin) * 0.5
        if parallel_scale <= 0.0:
            parallel_scale = 1.0
        return {
            "position": (center[0], center[1], center[2] + distance),
            "focal_point": center,
            "view_up": (0.0, 1.0, 0.0),
            "parallel_scale": float(parallel_scale),
        }

    @staticmethod
    def _volume_bounds(volume) -> tuple[float, float, float, float, float, float]:
        prop = volume.get("volume")
        if prop is not None and hasattr(prop, "GetBounds"):
            bounds = prop.GetBounds()
            if bounds is not None and VtkVolumeRenderer._bounds_are_valid(bounds):
                return tuple(float(v) for v in bounds)
        image_bounds = tuple(float(v) for v in volume["image"].GetBounds())
        if prop is not None and hasattr(prop, "GetUserMatrix"):
            matrix = prop.GetUserMatrix()
            if matrix is not None:
                return VtkVolumeRenderer._transform_bounds(image_bounds, matrix)
        return image_bounds

    @staticmethod
    def _transform_bounds(
        bounds: tuple[float, float, float, float, float, float], matrix
    ) -> tuple[float, float, float, float, float, float]:
        corners = np.array(
            [
                [x, y, z, 1.0]
                for x in (bounds[0], bounds[1])
                for y in (bounds[2], bounds[3])
                for z in (bounds[4], bounds[5])
            ],
            dtype=np.float64,
        )
        transform = np.array(
            [
                [float(matrix.GetElement(row, col)) for col in range(4)]
                for row in range(4)
            ],
            dtype=np.float64,
        )
        points = corners @ transform.T
        mins = np.min(points[:, :3], axis=0)
        maxs = np.max(points[:, :3], axis=0)
        return (
            float(mins[0]),
            float(maxs[0]),
            float(mins[1]),
            float(maxs[1]),
            float(mins[2]),
            float(maxs[2]),
        )

    @staticmethod
    def _volume_is_visible(volume) -> bool:
        if "visible" in volume:
            return bool(volume.get("visible", True))
        prop = volume.get("volume")
        if prop is not None and hasattr(prop, "GetVisibility"):
            return bool(prop.GetVisibility())
        return True

    @staticmethod
    def _bounds_are_valid(bounds) -> bool:
        return (
            bounds is not None
            and np.isfinite(bounds).all()
            and bounds[0] <= bounds[1]
            and bounds[2] <= bounds[3]
            and bounds[4] <= bounds[5]
        )

    def capture_camera_state(
        self,
    ) -> dict[str, tuple[float, float, float] | float] | None:
        if not self.volumes:
            return None
        camera = self.renderer.GetActiveCamera()
        return {
            "position": tuple(float(v) for v in camera.GetPosition()),
            "focal_point": tuple(float(v) for v in camera.GetFocalPoint()),
            "view_up": tuple(float(v) for v in camera.GetViewUp()),
            "parallel_scale": float(camera.GetParallelScale()),
        }

    def apply_camera_state(
        self, snapshot: dict[str, tuple[float, float, float] | float] | None
    ) -> None:
        if not snapshot or not self.volumes:
            return
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(*snapshot["position"])
        camera.SetFocalPoint(*snapshot["focal_point"])
        camera.SetViewUp(*snapshot["view_up"])
        if "parallel_scale" in snapshot:
            camera.SetParallelScale(float(snapshot["parallel_scale"]))
        self.renderer.ResetCameraClippingRange()
        self.render()

    @staticmethod
    def _plane_vector(value, fallback: tuple[float, float, float]) -> list[float]:
        try:
            vector = [float(item) for item in value]
        except (TypeError, ValueError):
            return list(fallback)
        if len(vector) != 3 or not np.isfinite(vector).all():
            return list(fallback)
        return vector

    def default_plane_state(self) -> dict[str, object]:
        """Return a plane centered on the currently rendered volume bounds."""
        center = [0.0, 0.0, 0.0]
        size = 100.0
        bounds = []
        for volume in self.volumes:
            if self._volume_is_visible(volume):
                bounds.append(self._volume_bounds(volume))
        if not bounds:
            bounds = [self._volume_bounds(volume) for volume in self.volumes]
        if bounds:
            mins = np.array([min(item[axis] for item in bounds) for axis in (0, 2, 4)])
            maxs = np.array([max(item[axis] for item in bounds) for axis in (1, 3, 5)])
            center = [float(value) for value in (mins + maxs) * 0.5]
            size = max(1.0, float(np.max(maxs - mins)))
        return {
            "enabled": False,
            "visible": False,
            "center": center,
            "normal": [0.0, 0.0, 1.0],
            "rotation": [0.0, 0.0, 0.0],
            "show_rotation_axes": True,
            "show_translation_arrows": True,
            "size": size,
            "clipping_enabled": False,
            "keep_side": "positive",
        }

    def set_plane_state(self, state: dict[str, object] | None, *, render: bool = True) -> None:
        """Update the viewport plane and optional mapper clipping planes."""
        incoming = state if isinstance(state, dict) else {}
        center = self._plane_vector(incoming.get("center", (0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
        rotation = self._plane_vector(
            incoming.get("rotation", (0.0, 0.0, 0.0)), (0.0, 0.0, 0.0)
        )
        if "rotation" in incoming:
            normal = self._normal_from_plane_rotation(rotation)
        else:
            normal = self._plane_vector(incoming.get("normal", (0.0, 0.0, 1.0)), (0.0, 0.0, 1.0))
            rotation = list(self._plane_orientation_from_normal(normal))
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-8:
            normal = [0.0, 0.0, 1.0]
        else:
            normal = [float(value / norm) for value in normal]
        try:
            size = max(0.1, float(incoming.get("size", 100.0)))
        except (TypeError, ValueError):
            size = 100.0
        self.plane_state = {
            "enabled": bool(incoming.get("enabled", incoming.get("visible", False))),
            "visible": bool(incoming.get("visible", incoming.get("enabled", False))),
            "center": center,
            "normal": normal,
            "rotation": rotation,
            "show_rotation_axes": bool(
                incoming.get("show_rotation_axes", incoming.get("show_axes", True))
            ),
            "show_translation_arrows": bool(
                incoming.get(
                    "show_translation_arrows", incoming.get("show_axes", True)
                )
            ),
            "size": size,
            "clipping_enabled": bool(incoming.get("clipping_enabled", False)),
            "keep_side": "negative" if incoming.get("keep_side") == "negative" else "positive",
        }
        self._rebuild_plane_actor()
        self._sync_plane_widget()
        self._update_mapper_clipping()
        if render:
            self.render()

    def _remove_plane_actors(self) -> None:
        if self.plane_actor is not None:
            self.plane_overlay_renderer.RemoveActor(self.plane_actor)
        if self.plane_normal_actor is not None:
            self.plane_overlay_renderer.RemoveActor(self.plane_normal_actor)
        for actor in self.plane_axis_actors:
            self.plane_overlay_renderer.RemoveActor(actor)
        self.plane_actor = None
        self.plane_normal_actor = None
        self.plane_axis_actors = []

    def _rebuild_plane_actor(self) -> None:
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        self._remove_plane_actors()
        state = self.plane_state
        center = np.asarray(state["center"], dtype=float)
        normal = np.asarray(state["normal"], dtype=float)
        size = float(state["size"])
        # Pick a stable in-plane basis, matching the intuitive Slicer plane view.
        reference = np.array((0.0, 1.0, 0.0))
        if abs(float(np.dot(reference, normal))) > 0.9:
            reference = np.array((1.0, 0.0, 0.0))
        axis_u = np.cross(normal, reference)
        axis_u /= max(float(np.linalg.norm(axis_u)), 1e-8)
        axis_v = np.cross(normal, axis_u)
        axis_v /= max(float(np.linalg.norm(axis_v)), 1e-8)
        half = size * 0.5
        corners = np.array(
            [
                center - half * axis_u - half * axis_v,
                center + half * axis_u - half * axis_v,
                center + half * axis_u + half * axis_v,
                center - half * axis_u + half * axis_v,
            ],
            dtype=float,
        )
        points = vtkPoints()
        for point in corners:
            points.InsertNextPoint(*[float(value) for value in point])
        polygon = vtkCellArray()
        polygon.InsertNextCell(4)
        for index in range(4):
            polygon.InsertCellPoint(index)
        poly_data = vtkPolyData()
        poly_data.SetPoints(points)
        poly_data.SetPolys(polygon)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly_data)
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 0.65, 0.15)
        actor.GetProperty().SetOpacity(0.20)
        actor.GetProperty().SetEdgeVisibility(1)
        actor.GetProperty().SetEdgeColor(1.0, 0.85, 0.25)
        actor.GetProperty().SetLineWidth(2.0)
        actor.SetVisibility(1 if state["enabled"] and state["visible"] else 0)
        self.plane_overlay_renderer.AddActor(actor)
        self.plane_actor = actor

    def set_plane_interaction_handler(self, handler) -> None:
        """Receive plane states produced by direct manipulation in the 3D view."""
        self.plane_interaction_handler = handler
        self._ensure_plane_widget()
        self._sync_plane_widget()

    def _ensure_plane_widget(self) -> None:
        if self.plane_widget is not None:
            return
        from vtkmodules.vtkInteractionWidgets import (
            vtkHandleWidget,
            vtkOrientationRepresentation,
            vtkOrientationWidget,
            vtkPointHandleRepresentation3D,
        )

        representation = vtkPointHandleRepresentation3D()
        representation.SetHandleSize(12.0)
        representation.GetProperty().SetColor(1.0, 0.85, 0.20)
        representation.GetSelectedProperty().SetColor(1.0, 1.0, 1.0)

        widget = vtkHandleWidget()
        widget.SetInteractor(self.interactor)
        widget.SetCurrentRenderer(self.plane_overlay_renderer)
        widget.SetRepresentation(representation)
        widget.AddObserver("InteractionEvent", self._on_plane_widget_interaction)
        widget.AddObserver("EndInteractionEvent", self._on_plane_widget_interaction)
        self.plane_representation = representation
        self.plane_widget = widget

        orientation_representation = vtkOrientationRepresentation()
        orientation_representation.SetPlaceFactor(0.7)
        orientation_representation.ShowArrowsOff()
        orientation_representation.SetHandleSize(8.0)
        orientation_widget = vtkOrientationWidget()
        orientation_widget.SetInteractor(self.interactor)
        orientation_widget.SetCurrentRenderer(self.plane_overlay_renderer)
        orientation_widget.SetRepresentation(orientation_representation)
        orientation_widget.AddObserver(
            "InteractionEvent", self._on_plane_orientation_interaction
        )
        orientation_widget.AddObserver(
            "EndInteractionEvent", self._on_plane_orientation_interaction
        )
        self.plane_orientation_representation = orientation_representation
        self.plane_orientation_widget = orientation_widget
        self._ensure_plane_translation_handles()

    def _plane_translation_directions(self) -> list[np.ndarray]:
        from vtkmodules.vtkCommonTransforms import vtkTransform

        rotation = self.plane_state["rotation"]
        transform = vtkTransform()
        transform.RotateZ(float(rotation[2]))
        transform.RotateX(float(rotation[0]))
        transform.RotateY(float(rotation[1]))
        return [
            np.asarray(transform.TransformNormal(*direction), dtype=float)
            for direction in (
                (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
            )
        ]

    def _ensure_plane_translation_handles(self) -> None:
        if self.plane_translation_handles:
            return
        from vtkmodules.vtkInteractionWidgets import (
            vtkHandleWidget,
            vtkPolygonalHandleRepresentation3D,
        )

        colors = (
            (0.95, 0.20, 0.20), (0.65, 0.10, 0.10),
            (0.20, 0.95, 0.20), (0.10, 0.65, 0.10),
            (0.25, 0.45, 1.00), (0.10, 0.25, 0.70),
        )
        for index, color in enumerate(colors):
            representation = vtkPolygonalHandleRepresentation3D()
            representation.GetProperty().SetColor(*color)
            representation.GetSelectedProperty().SetColor(1.0, 1.0, 1.0)
            widget = vtkHandleWidget()
            widget.SetInteractor(self.interactor)
            widget.SetCurrentRenderer(self.plane_overlay_renderer)
            widget.SetRepresentation(representation)
            record = {
                "widget": widget,
                "representation": representation,
                "index": index,
                "start_center": None,
                "start_position": None,
                "axis": None,
            }
            widget.AddObserver(
                "StartInteractionEvent",
                lambda _obj, _event, item=record: self._start_plane_arrow_drag(item),
            )
            widget.AddObserver(
                "InteractionEvent",
                lambda _obj, _event, item=record: self._drag_plane_arrow(item),
            )
            widget.AddObserver(
                "EndInteractionEvent",
                lambda _obj, _event, item=record: self._end_plane_arrow_drag(item),
            )
            self.plane_translation_handles.append(record)

    @staticmethod
    def _plane_arrow_polydata(direction: np.ndarray, length: float):
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkCommonTransforms import vtkTransform
        from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
        from vtkmodules.vtkFiltersSources import vtkArrowSource

        source_direction = np.asarray((1.0, 0.0, 0.0), dtype=float)
        direction = np.asarray(direction, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        dot = float(np.clip(np.dot(source_direction, direction), -1.0, 1.0))
        rotation_axis = np.cross(source_direction, direction)
        rotation_axis_norm = float(np.linalg.norm(rotation_axis))
        transform = vtkTransform()
        transform.PostMultiply()
        transform.Scale(length, length, length)
        if rotation_axis_norm <= 1e-8:
            if dot < 0.0:
                transform.RotateWXYZ(180.0, 0.0, 1.0, 0.0)
        else:
            rotation_axis /= rotation_axis_norm
            transform.RotateWXYZ(
                float(np.degrees(np.arccos(dot))), *rotation_axis
            )
        arrow = vtkArrowSource()
        arrow.SetTipResolution(24)
        arrow.SetShaftResolution(24)
        transformed = vtkTransformPolyDataFilter()
        transformed.SetTransform(transform)
        transformed.SetInputConnection(arrow.GetOutputPort())
        transformed.Update()
        result = vtkPolyData()
        result.DeepCopy(transformed.GetOutput())
        return result

    def _sync_plane_translation_handles(self) -> None:
        if not self.plane_translation_handles:
            return
        center = np.asarray(self.plane_state["center"], dtype=float)
        distance = max(1.0, float(self.plane_state["size"]) * 0.35)
        directions = self._plane_translation_directions()
        enabled = bool(
            self.plane_state["enabled"]
            and self.plane_state["show_translation_arrows"]
        )
        for record, direction in zip(self.plane_translation_handles, directions):
            direction /= max(float(np.linalg.norm(direction)), 1e-8)
            record["representation"].SetHandle(
                self._plane_arrow_polydata(direction, distance)
            )
            record["representation"].SetWorldPosition(center)
            record["widget"].SetEnabled(1 if enabled else 0)

    def _start_plane_arrow_drag(self, record) -> None:
        directions = self._plane_translation_directions()
        axis = directions[int(record["index"])]
        axis /= max(float(np.linalg.norm(axis)), 1e-8)
        record["axis"] = axis
        record["start_center"] = np.asarray(self.plane_state["center"], dtype=float)
        record["start_position"] = np.asarray(
            record["representation"].GetWorldPosition(), dtype=float
        )

    def _drag_plane_arrow(self, record) -> None:
        if record["start_center"] is None or record["axis"] is None:
            self._start_plane_arrow_drag(record)
        current = np.asarray(record["representation"].GetWorldPosition(), dtype=float)
        delta = current - record["start_position"]
        axis = record["axis"]
        center = record["start_center"] + axis * float(np.dot(delta, axis))
        self.plane_state = {**self.plane_state, "center": [float(v) for v in center]}
        if self.plane_representation is not None:
            self.plane_representation.SetWorldPosition(self.plane_state["center"])
        if self.plane_orientation_representation is not None:
            self.plane_orientation_representation.PlaceWidget(
                self._plane_widget_bounds()
            )
            self.plane_orientation_representation.SetOrientation(
                self.plane_state["rotation"]
            )
        self._rebuild_plane_actor()
        self._sync_plane_translation_handles()
        self._update_mapper_clipping()
        if callable(self.plane_interaction_handler):
            self.plane_interaction_handler(dict(self.plane_state))
        self.render()

    def _end_plane_arrow_drag(self, record) -> None:
        self._drag_plane_arrow(record)
        record["start_center"] = None
        record["start_position"] = None
        record["axis"] = None

    def _plane_widget_bounds(self) -> tuple[float, float, float, float, float, float]:
        center = np.asarray(self.plane_state["center"], dtype=float)
        half = max(0.05, float(self.plane_state["size"]) * 0.5)
        return (
            float(center[0] - half), float(center[0] + half),
            float(center[1] - half), float(center[1] + half),
            float(center[2] - half), float(center[2] + half),
        )

    def _sync_plane_widget(self) -> None:
        self._ensure_plane_widget()
        representation = self.plane_representation
        widget = self.plane_widget
        if representation is None or widget is None:
            return
        representation.SetWorldPosition(self.plane_state["center"])
        widget.SetEnabled(1 if self.plane_state["enabled"] else 0)
        orientation_representation = self.plane_orientation_representation
        orientation_widget = self.plane_orientation_widget
        if orientation_representation is not None and orientation_widget is not None:
            orientation_representation.PlaceWidget(self._plane_widget_bounds())
            orientation_representation.SetOrientation(self.plane_state["rotation"])
            orientation_widget.SetEnabled(
                1
                if self.plane_state["enabled"]
                and self.plane_state["show_rotation_axes"]
                else 0
            )
        self._sync_plane_translation_handles()

    @staticmethod
    def _plane_orientation_from_normal(normal) -> tuple[float, float, float]:
        from vtkmodules.vtkCommonTransforms import vtkTransform

        direction = np.asarray(normal, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        base = np.asarray((0.0, 0.0, 1.0), dtype=float)
        dot = float(np.clip(np.dot(base, direction), -1.0, 1.0))
        axis = np.cross(base, direction)
        axis_norm = float(np.linalg.norm(axis))
        transform = vtkTransform()
        if axis_norm <= 1e-8:
            if dot < 0.0:
                transform.RotateWXYZ(180.0, 1.0, 0.0, 0.0)
        else:
            axis /= axis_norm
            transform.RotateWXYZ(
                float(np.degrees(np.arccos(dot))),
                float(axis[0]), float(axis[1]), float(axis[2]),
            )
        return tuple(float(value) for value in transform.GetOrientation())

    @staticmethod
    def _normal_from_plane_rotation(rotation) -> list[float]:
        from vtkmodules.vtkCommonTransforms import vtkTransform

        transform = vtkTransform()
        transform.RotateZ(float(rotation[2]))
        transform.RotateX(float(rotation[0]))
        transform.RotateY(float(rotation[1]))
        normal = np.asarray(transform.TransformNormal(0.0, 0.0, 1.0), dtype=float)
        normal /= max(float(np.linalg.norm(normal)), 1e-8)
        return [float(value) for value in normal]

    def _on_plane_widget_interaction(self, _obj, _event) -> None:
        representation = self.plane_representation
        if representation is None:
            return
        center = [float(value) for value in representation.GetWorldPosition()]
        self.plane_state = {
            **self.plane_state,
            "center": center,
        }
        if self.plane_orientation_representation is not None:
            self.plane_orientation_representation.PlaceWidget(
                self._plane_widget_bounds()
            )
            self.plane_orientation_representation.SetOrientation(
                self.plane_state["rotation"]
            )
        self._rebuild_plane_actor()
        self._sync_plane_translation_handles()
        self._update_mapper_clipping()
        if callable(self.plane_interaction_handler):
            self.plane_interaction_handler(dict(self.plane_state))
        self.render()

    def _on_plane_orientation_interaction(self, _obj, _event) -> None:
        representation = self.plane_orientation_representation
        if representation is None:
            return
        # vtkOrientationRepresentation.GetOrientation() is exposed as a raw
        # pointer by some Windows VTK Python builds.  The scalar accessors are
        # stable Python floats across those builds.
        rotation = [
            float(representation.GetOrientationX()),
            float(representation.GetOrientationY()),
            float(representation.GetOrientationZ()),
        ]
        normal = self._normal_from_plane_rotation(rotation)
        self.plane_state = {
            **self.plane_state,
            "normal": normal,
            "rotation": rotation,
        }
        self._rebuild_plane_actor()
        self._sync_plane_translation_handles()
        self._update_mapper_clipping()
        if callable(self.plane_interaction_handler):
            self.plane_interaction_handler(dict(self.plane_state))
        self.render()

    def _update_mapper_clipping(self) -> None:
        from vtkmodules.vtkCommonDataModel import vtkPlane

        state = self.plane_state
        if self._vtk_clipping_plane is None:
            self._vtk_clipping_plane = vtkPlane()
        normal = np.asarray(state["normal"], dtype=float)
        if state["keep_side"] == "negative":
            normal = -normal
        self._vtk_clipping_plane.SetOrigin(*[float(value) for value in state["center"]])
        self._vtk_clipping_plane.SetNormal(*[float(value) for value in normal])
        for volume in self.volumes:
            mapper = volume.get("mapper")
            if mapper is None:
                continue
            remove = getattr(mapper, "RemoveAllClippingPlanes", None)
            if callable(remove):
                remove()
            if state["enabled"] and state["clipping_enabled"]:
                add = getattr(mapper, "AddClippingPlane", None)
                if callable(add):
                    add(self._vtk_clipping_plane)

    def store_initial_camera(self) -> None:
        from vtkmodules.vtkRenderingCore import vtkCamera

        camera = self.renderer.GetActiveCamera()
        self.initial_camera = vtkCamera()
        self.initial_camera.DeepCopy(camera)

    def render(self) -> None:
        if not self._closed:
            self.render_window.Render()

    def set_annotation_event_handler(self, handler) -> None:
        self.annotation_event_handler = handler

    def set_organ_pick_handler(self, handler) -> None:
        self.organ_pick_handler = handler

    def set_annotation_mode(self, mode: str) -> None:
        self.annotation_mode = mode
        self.roi_interaction_controller.set_mode(mode)
        if mode in {"point", "box"}:
            self.interactor.SetInteractorStyle(self.annotation_interactor_style)
        else:
            self.interactor.SetInteractorStyle(
                self.camera_interactor_style
                if self.camera_interaction_enabled
                else self.disabled_camera_interactor_style
            )

    def set_annotations(
        self,
        points,
        boxes_3d,
        selected_annotation_id: str | None,
        active_roi_box_id: str | None,
        point_size: int,
    ) -> None:
        self.annotation_points = list(points)
        self.annotation_boxes = list(boxes_3d)
        self.selected_annotation_id = selected_annotation_id
        self.active_roi_box_id = active_roi_box_id
        self.annotation_point_size = point_size
        self._rebuild_annotation_actors()
        self.render()

    def _remove_preview_box(self) -> None:
        if self.preview_box_actor is not None:
            self.renderer.RemoveActor(self.preview_box_actor)
            self.preview_box_actor = None

    def _reset_box_creation_state(self) -> None:
        self.box_creation_start = None
        self.box_creation_active = False
        self.preview_box = None
        self._remove_preview_box()

    def _reset_annotation_interaction_state(self) -> None:
        self.dragging_handle = None
        self.dragging_box_id = None
        self.drag_box_corner_index = None
        self.dragging_box_anchor = None
        self.dragging_box_initial_bounds = None
        self._reset_box_creation_state()

    def _rebuild_annotation_actors(self) -> None:
        for actor in self.annotation_point_actors.values():
            self.renderer.RemoveActor(actor)
        for actor in self.annotation_box_actors.values():
            self.renderer.RemoveActor(actor)
        for actor in self.annotation_handle_actors.values():
            self.renderer.RemoveActor(actor)
        self.annotation_point_actors = {}
        self.annotation_box_actors = {}
        self.annotation_handle_actors = {}
        self.annotation_actor_map = {}
        self._remove_preview_box()

        if not self.volumes:
            return

        for item in self.annotation_points:
            actor = self._build_point_actor(item.position, item.size)
            self.annotation_point_actors[item.id] = actor
            self.annotation_actor_map[actor] = ("point", item.id)
            self.renderer.AddActor(actor)

        for item in self.annotation_boxes:
            actor = self._build_box_actor(
                item.min_corner,
                item.max_corner,
                highlight=(item.id == self.active_roi_box_id),
                selected=(item.id == self.selected_annotation_id),
            )
            self.annotation_box_actors[item.id] = actor
            self.annotation_actor_map[actor] = ("box", item.id)
            self.renderer.AddActor(actor)
            if item.id == self.selected_annotation_id:
                self._add_box_handles(item)

    def _voxel_to_world(self, voxel) -> tuple[float, float, float]:
        if not self.volumes:
            return tuple(float(v) for v in voxel)
        affine = self.volumes[0]["affine"]
        ijk = np.array([float(voxel[0]), float(voxel[1]), float(voxel[2]), 1.0])
        world = affine @ ijk
        return tuple(float(world[i]) for i in range(3))

    def _world_to_voxel(self, world) -> tuple[float, float, float]:
        if not self.volumes:
            return tuple(float(v) for v in world)
        inverse_affine = self.volumes[0]["inverse_affine"]
        point = np.array([float(world[0]), float(world[1]), float(world[2]), 1.0])
        voxel = inverse_affine @ point
        return tuple(float(voxel[i]) for i in range(3))

    @staticmethod
    def _render_affine(origin, spacing, direction=None) -> np.ndarray:
        affine = np.eye(4, dtype=np.float32)
        affine[:3, 3] = np.array(origin, dtype=np.float32)
        # Workspace voxel order is (axis0, axis1, axis2), while VTK renders the
        # same numpy buffer as (x=axis2, y=axis1, z=axis0).
        permutation = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        spacing_matrix = np.diag(
            [float(spacing[0]), float(spacing[1]), float(spacing[2])]
        ).astype(np.float32)
        direction_matrix = (
            np.asarray(direction, dtype=np.float32)
            if direction is not None
            else np.eye(3, dtype=np.float32)
        )
        affine[:3, :3] = direction_matrix @ spacing_matrix @ permutation
        return affine

    @staticmethod
    def _safe_inverse_affine(affine: np.ndarray) -> np.ndarray:
        try:
            return np.linalg.inv(affine)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(affine)

    def _build_point_actor(self, voxel_position, size: int):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        world = self._voxel_to_world(voxel_position)
        sphere = vtkSphereSource()
        sphere.SetCenter(*world)
        scale = max(self.volumes[0]["image"].GetSpacing()) if self.volumes else 1.0
        sphere.SetRadius(max(0.5, size / 8.0) * scale)
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(sphere.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.95, 0.35, 0.2)
        return actor

    def _build_box_actor(
        self, min_corner, max_corner, *, highlight: bool, selected: bool
    ):
        from vtkmodules.vtkFiltersSources import vtkOutlineSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        source = vtkOutlineSource()
        world_min = self._voxel_to_world(min_corner)
        world_max = self._voxel_to_world(max_corner)
        source.SetBounds(
            world_min[0],
            world_max[0],
            world_min[1],
            world_max[1],
            world_min[2],
            world_max[2],
        )
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        if highlight:
            actor.GetProperty().SetColor(0.95, 0.78, 0.2)
            actor.GetProperty().SetLineWidth(3.5)
        elif selected:
            actor.GetProperty().SetColor(0.2, 0.85, 0.95)
            actor.GetProperty().SetLineWidth(3.0)
        else:
            actor.GetProperty().SetColor(0.3, 0.95, 0.55)
            actor.GetProperty().SetLineWidth(2.0)
        return actor

    def _add_box_handles(self, box) -> None:
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        min_corner = box.min_corner
        max_corner = box.max_corner
        corners = [
            (min_corner[0], min_corner[1], min_corner[2]),
            (max_corner[0], min_corner[1], min_corner[2]),
            (min_corner[0], max_corner[1], min_corner[2]),
            (max_corner[0], max_corner[1], min_corner[2]),
            (min_corner[0], min_corner[1], max_corner[2]),
            (max_corner[0], min_corner[1], max_corner[2]),
            (min_corner[0], max_corner[1], max_corner[2]),
            (max_corner[0], max_corner[1], max_corner[2]),
        ]
        scale = max(self.volumes[0]["image"].GetSpacing()) if self.volumes else 1.0
        for index, corner in enumerate(corners):
            sphere = vtkSphereSource()
            sphere.SetCenter(*self._voxel_to_world(corner))
            sphere.SetRadius(1.5 * scale)
            mapper = vtkPolyDataMapper()
            mapper.SetInputConnection(sphere.GetOutputPort())
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(0.95, 0.95, 0.2)
            self.annotation_handle_actors[(box.id, index)] = actor
            self.annotation_actor_map[actor] = ("handle", box.id, index)
            self.renderer.AddActor(actor)

    def _box_by_id(self, annotation_id: str):
        for item in self.annotation_boxes:
            if item.id == annotation_id:
                return item
        return None

    def _pick_world(self, x: int, y: int):
        picked = self._pick_volume(x, y)
        return None if picked is None else picked[1]

    def _pick_volume(self, x: int, y: int):
        if not self.volumes:
            return None
        from vtkmodules.vtkRenderingVolume import vtkVolumePicker

        volume_picker = vtkVolumePicker()
        volume_picker.SetTolerance(0.0005)
        if volume_picker.Pick(x, y, 0, self.renderer):
            picked_volume = volume_picker.GetVolume()
            if picked_volume is None:
                picked_volume = volume_picker.GetProp3D()
            volume_index = self._volume_index_for_prop(picked_volume)
            if volume_index is None:
                return None
            position = tuple(float(v) for v in volume_picker.GetPickPosition())
            if all(np.isfinite(value) for value in position):
                return volume_index, position
        return None

    def _on_organ_interaction_finished(self, _obj, _event) -> None:
        # Observing LeftButtonReleaseEvent directly on a VTK interactor style
        # prevents the style from completing its own button-up handling on some
        # VTK/Qt combinations. EndInteractionEvent is emitted after that native
        # cleanup, so camera rotation stops as soon as the button is released.
        if not callable(self.organ_pick_handler):
            return
        x, y = self.interactor.GetEventPosition()
        picked = self._pick_volume(x, y)
        if picked is None:
            return
        index, _position = picked
        metadata = self.volumes[index].get("metadata", {})
        volume_id = str(metadata.get("volume_id", ""))
        if ":organ:" in volume_id and ":preview_" not in volume_id:
            self.organ_pick_handler(volume_id)

    def _volume_index_for_prop(self, prop) -> int | None:
        if prop is None:
            return None
        for index, item in enumerate(self.volumes):
            volume = item["volume"]
            if volume is prop or volume == prop:
                return index
            try:
                if volume.GetAddressAsString("") == prop.GetAddressAsString(""):
                    return index
            except AttributeError:
                continue
        return None

    def _pick_annotation_actor(self, x: int, y: int):
        from vtkmodules.vtkRenderingCore import vtkPropPicker

        picker = vtkPropPicker()
        if picker.Pick(x, y, 0, self.renderer):
            actor = picker.GetActor()
            return self.annotation_actor_map.get(actor)
        return None

    def _clamp_voxel(self, voxel) -> tuple[float, float, float]:
        if not any(self.volume_shape):
            return tuple(float(v) for v in voxel)
        return tuple(
            max(0.0, min(float(voxel[i]), float(self.volume_shape[i] - 1)))
            for i in range(3)
        )

    def _emit_annotation_event(self, event_type: str, payload: dict) -> None:
        if self.annotation_event_handler is not None:
            self.annotation_event_handler(event_type, payload)

    def _on_left_button_press(self, obj, event) -> None:
        self.roi_interaction_controller.on_left_button_press(obj)

    def _on_mouse_move(self, obj, event) -> None:
        self.roi_interaction_controller.on_mouse_move(obj)

    def _update_preview_box(self) -> None:
        if self.preview_box is None:
            self._remove_preview_box()
            return
        self._remove_preview_box()
        start, end = self.preview_box
        self.preview_box_actor = self._build_box_actor(
            tuple(min(start[i], end[i]) for i in range(3)),
            tuple(max(start[i], end[i]) for i in range(3)),
            highlight=False,
            selected=True,
        )
        self.preview_box_actor.GetProperty().SetOpacity(0.7)
        self.renderer.AddActor(self.preview_box_actor)
        self.render()

    def _on_left_button_release(self, obj, event) -> None:
        self.roi_interaction_controller.on_left_button_release(obj)

    def set_rotation_speed(self, speed: float) -> None:
        self.rotation_speed = speed

    def set_camera_interaction_enabled(self, enabled: bool) -> None:
        if self.interactor is None:
            return
        self.camera_interaction_enabled = bool(enabled)
        if self.annotation_mode in {"point", "box"}:
            return
        self.interactor.SetInteractorStyle(
            self.camera_interactor_style
            if self.camera_interaction_enabled
            else self.disabled_camera_interactor_style
        )

    def start_rotation(self) -> None:
        if self.rotating:
            self.stop_rotation()
        if self.rotation_speed <= 0:
            return

        base_speed = 30.0
        timer_interval = 30

        def rotate_callback(_obj, _event) -> None:
            degrees_per_second = base_speed * self.rotation_speed
            angle_step = degrees_per_second * (timer_interval / 1000.0)
            camera = self.renderer.GetActiveCamera()
            camera.Azimuth(angle_step)
            self.renderer.ResetCameraClippingRange()
            self.render_window.Render()

        self.observer_tag = self.interactor.AddObserver("TimerEvent", rotate_callback)
        self.timer_id = self.interactor.CreateRepeatingTimer(timer_interval)
        self.rotating = True

    def stop_rotation(self) -> None:
        if self.rotating and self.interactor:
            self.rotating = False
            if self.timer_id is not None:
                self.interactor.DestroyTimer(self.timer_id)
                self.timer_id = None
            if self.observer_tag is not None:
                self.interactor.RemoveObserver(self.observer_tag)
                self.observer_tag = None

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_rotation()
        try:
            if (
                hasattr(self, "orientation_widget")
                and self.orientation_widget is not None
            ):
                self.orientation_widget.SetEnabled(0)
                self.orientation_widget.SetInteractor(None)
        except Exception:
            pass
        try:
            self.renderer.RemoveAllViewProps()
        except Exception:
            pass
        try:
            if self.render_window is not None:
                self.render_window.Finalize()
        except Exception:
            pass
        try:
            if self.vtk_widget is not None and hasattr(self.vtk_widget, "Finalize"):
                self.vtk_widget.Finalize()
        except Exception:
            pass

    def save_screenshot(self, filename: str) -> None:
        from vtkmodules.vtkIOImage import vtkPNGWriter
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

        window_to_image_filter = vtkWindowToImageFilter()
        window_to_image_filter.SetInput(self.render_window)
        window_to_image_filter.Update()
        writer = vtkPNGWriter()
        writer.SetFileName(f"{filename}.png")
        writer.SetInputConnection(window_to_image_filter.GetOutputPort())
        writer.Write()

    def record_rotation_video(self, filename: str, rotation_speed: float) -> None:
        import imageio
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
        from vtkmodules.util import numpy_support

        if len(self.volumes) == 0 or rotation_speed <= 0:
            return
        total_rotation = 360
        fps = 30
        base_speed = 60.0
        degrees_per_second = base_speed * rotation_speed
        recording_time = total_rotation / degrees_per_second
        total_frames = max(int(recording_time * fps), 30)
        angle_step = total_rotation / total_frames

        if not filename.endswith(".mp4"):
            filename += ".mp4"
        writer = imageio.get_writer(filename, fps=fps, codec="libx264", quality=8)
        self.render_window.SetSize(1328, 960)
        window_to_image_filter = vtkWindowToImageFilter()
        window_to_image_filter.SetInput(self.render_window)
        window_to_image_filter.SetScale(1)

        camera = self.renderer.GetActiveCamera()
        initial_position = camera.GetPosition()

        for _frame in range(total_frames):
            camera.Azimuth(angle_step)
            self.render_window.Render()

            window_to_image_filter.Modified()
            window_to_image_filter.Update()
            vtk_image = window_to_image_filter.GetOutput()
            width, height, _ = vtk_image.GetDimensions()
            vtk_array = vtk_image.GetPointData().GetScalars()
            numpy_array = np.flipud(
                numpy_support.vtk_to_numpy(vtk_array).reshape(height, width, 3)
            )
            writer.append_data(numpy_array)

        writer.close()
        camera.SetPosition(*initial_position)
        self.render()


class StandardMultiVolumeRenderer(VtkVolumeRenderer):
    def _connect_opacity_inputs(self, volumes) -> None:
        # A component-count change also changes the multi-input shader.
        self._rebuild_visible_multi_volume()

    # vtkOpenGLGPUVolumeRayCastMapper currently exposes ten input ports.
    # Keep a fallback for test doubles and VTK builds that do not report it.
    DEFAULT_MAX_MULTI_VOLUME_INPUTS = 10

    def __init__(self, vtk_widget) -> None:
        super().__init__(vtk_widget)
        self._reset_multi_volume_backend()

    def _reset_multi_volume_backend(self) -> None:
        from vtkmodules.vtkRenderingVolume import (
            vtkGPUVolumeRayCastMapper,
            vtkMultiVolume,
        )

        self.multi_mapper = vtkGPUVolumeRayCastMapper()
        self.multi_volume = vtkMultiVolume()
        self.multi_volume.SetMapper(self.multi_mapper)
        self.multi_volume_added = False
        self.multi_volume_dummy_port = None

    def _remove_multi_volume_from_renderer(self) -> None:
        if not self.multi_volume_added:
            return
        self.renderer.RemoveVolume(self.multi_volume)
        self.multi_volume_added = False

    def show_volumes(
        self,
        volumes: list[object],
        spacing: list[tuple[float, float, float]],
        metadata: list[dict[str, object] | None] | None = None,
        *,
        render_settings: list[dict[str, object]] | None = None,
    ) -> None:
        setting_items = (
            render_settings if render_settings is not None else [{} for _ in volumes]
        )
        valid_items = [
            (data, space, meta, settings)
            for data, space, meta, settings in zip(
                volumes,
                spacing,
                metadata if metadata is not None else [None] * len(volumes),
                setting_items,
            )
            if data is not None and space is not None
        ]
        with timer("渲染"):
            self.clear_volumes(render=False)
            for data, space, meta, settings in valid_items:
                self.add_volume_data(
                    data,
                    space,
                    color_settings=settings.get("color"),
                    opacity_settings=settings.get("opacity"),
                    visible=bool(settings.get("visible", True)),
                    metadata=meta,
                    render=False,
                    voxel_opacity=settings.get("voxel_opacity"),
                )
            self._rebuild_visible_multi_volume()
            self.render()

    def add_volume_data(
        self,
        data,
        spacing,
        color_settings=None,
        opacity_settings=None,
        visible: bool = True,
        origin=(0.0, 0.0, 0.0),
        metadata: dict[str, object] | None = None,
        render: bool = True,
        *,
        voxel_opacity=None,
    ) -> int:
        from vtkmodules.vtkRenderingCore import vtkVolume, vtkVolumeProperty

        metadata = metadata or {}
        np_array, image_data, vtk_spacing, vtk_origin = _build_vtk_image_data(
            data, spacing, origin, metadata, voxel_opacity=voxel_opacity
        )

        prop = vtkVolumeProperty()
        prop.ShadeOn()
        prop.SetInterpolationTypeToLinear()
        prop.SetAmbient(0.4)
        prop.SetDiffuse(0.6)
        prop.SetSpecular(0.4)

        child_volume = vtkVolume()
        child_volume.SetProperty(prop)
        vtk_direction = _apply_vtk_direction(child_volume, vtk_origin, metadata)

        cset = color_settings if color_settings is not None else []
        oset = opacity_settings if opacity_settings is not None else []
        self._apply_transfer_functions_to_property(prop, cset, oset)

        child_volume.Modified()
        prop.Modified()
        volume_index = len(self.volumes)

        self.volumes.append(
            {
                "image": image_data,
                "numpy_backing": np_array,
                "mapper": self.multi_mapper,
                "volume": child_volume,
                "prop": prop,
                "color": list(cset),
                "opacity": list(oset),
                "voxel_opacity": voxel_opacity,
                "affine": self._render_affine(
                    vtk_origin, vtk_spacing, vtk_direction
                ),
                "inverse_affine": None,
                "volume_id": str(metadata.get("volume_id", volume_index)),
                "visible": bool(visible),
                "render_port": None,
            }
        )
        self.volumes[-1]["inverse_affine"] = self._safe_inverse_affine(
            self.volumes[-1]["affine"]
        )

        self.volume_shape = tuple(int(v) for v in np_array.shape)
        self.renderer.ResetCameraClippingRange()
        self.store_initial_camera()
        if render:
            self._rebuild_visible_multi_volume()
            self.render()
        return volume_index

    def update_volume_data(
        self,
        index: int,
        data,
        spacing,
        metadata: dict[str, object] | None = None,
        *,
        render: bool = True,
    ) -> bool:
        if not (0 <= int(index) < len(self.volumes)):
            return False
        metadata = metadata or {}
        volume_item = self.volumes[int(index)]
        np_array, image_data, vtk_spacing, vtk_origin = _build_vtk_image_data(
            data, spacing, (0.0, 0.0, 0.0), metadata,
            voxel_opacity=volume_item.get("voxel_opacity"),
        )
        volume_item["image"] = image_data
        volume_item["numpy_backing"] = np_array
        render_port = volume_item.get("render_port")
        if render_port is None:
            return False
        self.multi_mapper.SetInputDataObject(int(render_port), image_data)
        vtk_direction = _apply_vtk_direction(
            volume_item["volume"], vtk_origin, metadata
        )
        volume_item["affine"] = self._render_affine(
            vtk_origin, vtk_spacing, vtk_direction
        )
        volume_item["inverse_affine"] = self._safe_inverse_affine(
            volume_item["affine"]
        )
        volume_item["volume_id"] = str(metadata.get("volume_id", volume_item["volume_id"]))
        self.volume_shape = tuple(int(v) for v in np_array.shape)
        volume_item["volume"].Modified()
        self.multi_mapper.Modified()
        self.multi_volume.Modified()
        self.renderer.ResetCameraClippingRange()
        if render:
            self.render()
        return True

    def clear_volumes(self, *, render: bool = True) -> None:
        if self.plane_widget is not None:
            self.plane_widget.SetEnabled(0)
        if self.plane_orientation_widget is not None:
            self.plane_orientation_widget.SetEnabled(0)
        for record in self.plane_translation_handles:
            record["widget"].SetEnabled(0)
        self.renderer.RemoveAllViewProps()
        self.add_axes_indicator()
        self._reset_multi_volume_backend()
        self.volumes = []
        self.plane_actor = None
        self.plane_normal_actor = None
        self.annotation_point_actors = {}
        self.annotation_box_actors = {}
        self.annotation_handle_actors = {}
        self.annotation_actor_map = {}
        self._rebuild_plane_actor()
        self._sync_plane_widget()
        if render:
            self.render()

    def _visible_multi_volume_items(self):
        visible_items = [
            (index, volume)
            for index, volume in enumerate(self.volumes)
            if bool(volume.get("visible", True))
        ]
        maximum = self._maximum_multi_volume_inputs()
        if len(visible_items) <= maximum:
            return visible_items
        if maximum <= 1:
            return visible_items[:1]
        # Preserve the base CT (normally the first item) and favor the newest
        # outputs so Run results remain visible when old organ layers overflow.
        return [visible_items[0], *visible_items[-(maximum - 1) :]]

    def _maximum_multi_volume_inputs(self) -> int:
        getter = getattr(self.multi_mapper, "GetNumberOfInputPorts", None)
        if callable(getter):
            try:
                reported = int(getter())
                if reported > 0:
                    return reported
            except (TypeError, ValueError):
                pass
        return self.DEFAULT_MAX_MULTI_VOLUME_INPUTS

    def _add_single_volume_dummy_input(self, source_volume, port: int) -> None:
        if self.multi_volume_dummy_port is not None:
            return
        from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
        from vtkmodules.vtkCommonMath import vtkMatrix4x4
        from vtkmodules.vtkRenderingCore import (
            vtkColorTransferFunction,
            vtkVolume,
            vtkVolumeProperty,
        )

        dummy_prop = vtkVolumeProperty()
        dummy_prop.SetInterpolationTypeToLinear()
        opacity = vtkPiecewiseFunction()
        opacity.AddPoint(0.0, 0.0)
        opacity.AddPoint(1.0, 0.0)
        dummy_prop.SetScalarOpacity(opacity)
        color = vtkColorTransferFunction()
        color.AddRGBPoint(0.0, 0.0, 0.0, 0.0)
        color.AddRGBPoint(1.0, 0.0, 0.0, 0.0)
        dummy_prop.SetColor(color)

        dummy_volume = vtkVolume()
        dummy_volume.SetProperty(dummy_prop)
        source_matrix = source_volume["volume"].GetUserMatrix()
        if source_matrix is not None:
            matrix = vtkMatrix4x4()
            matrix.DeepCopy(source_matrix)
            dummy_volume.SetUserMatrix(matrix)

        self.multi_mapper.SetInputDataObject(port, source_volume["image"])
        self.multi_volume.SetVolume(dummy_volume, port)
        dummy_volume.Modified()
        dummy_prop.Modified()
        self.multi_mapper.Modified()
        self.multi_volume.Modified()
        self.multi_volume_dummy_port = port

    def _ensure_single_volume_multi_input(self) -> None:
        visible_items = self._visible_multi_volume_items()
        if len(visible_items) != 1:
            return
        self._add_single_volume_dummy_input(visible_items[0][1], len(visible_items))

    def _use_voxel_opacity(self, ports: list[int]) -> None:
        # VTK 9.5's multi-volume shader otherwise samples both transfer functions
        # with the first scalar. Preserve that scalar for the color lookup and
        # carry the second channel in the unused y coordinate for these ports.
        shader = self.multi_volume.GetShaderProperty()
        for port in ports:
            sample = f"vec4 scalar = texture3D(in_volume[{port}], texPos);"
            scale = (
                f"scalar = scalar * in_volume_scale[{port}] + in_volume_bias[{port}];"
            )
            shader.AddFragmentShaderReplacement(
                f"{sample}\n        {scale}\n        scalar = vec4(scalar.r);",
                False,
                f"{sample}\n        float alpha = scalar.g;\n        {scale}\n"
                "        scalar = vec4(scalar.r, -1.0 - alpha, scalar.r, scalar.r);",
                False,
            )
        lookup = "return texture2D(opacityTF, vec2(scalar.w, 0)).r;"
        shader.AddFragmentShaderReplacement(
            lookup,
            False,
            "if (scalar.y <= -1.0) {\n"
            "    float alpha = clamp(-1.0 - scalar.y, 0.0, 1.0);\n"
            "    return 1.0 - pow(1.0 - alpha, in_sampleDistance);\n"
            "  }\n  " + lookup,
            False,
        )

    def _rebuild_visible_multi_volume(self) -> None:
        self._remove_multi_volume_from_renderer()
        self._reset_multi_volume_backend()
        visible_items = self._visible_multi_volume_items()
        voxel_opacity_ports = []

        for port, (_original_index, volume) in enumerate(visible_items):
            volume["mapper"] = self.multi_mapper
            volume["render_port"] = port
            volume["volume"].SetVisibility(1)
            volume["volume"].Modified()
            volume["prop"].Modified()
            self.multi_mapper.SetInputDataObject(port, volume["image"])
            self.multi_volume.SetVolume(volume["volume"], port)
            if volume.get("voxel_opacity") is not None:
                voxel_opacity_ports.append(port)

        visible_ids = {id(volume) for _index, volume in visible_items}
        for volume in self.volumes:
            if id(volume) not in visible_ids:
                volume["render_port"] = None

        if len(visible_items) == 1:
            self._add_single_volume_dummy_input(visible_items[0][1], len(visible_items))

        if voxel_opacity_ports:
            self._use_voxel_opacity(voxel_opacity_ports)

        if visible_items:
            self.renderer.AddVolume(self.multi_volume)
            self.multi_volume_added = True

        self.multi_mapper.Modified()
        self.multi_volume.Modified()
        self.renderer.ResetCameraClippingRange()

    def set_volume_transfer_functions(
        self,
        index,
        color_settings,
        opacity_settings,
        *,
        visible: bool | None = None,
        render: bool = True,
    ) -> None:
        if not (0 <= index < len(self.volumes)):
            return
        volume = self.volumes[index]
        volume["color"] = list(color_settings or [])
        volume["opacity"] = list(opacity_settings or [])
        visibility_changed = False
        if visible is not None:
            next_visible = bool(visible)
            visibility_changed = bool(volume.get("visible", True)) != next_visible
            volume["visible"] = next_visible
            if visibility_changed:
                volume["volume"].SetVisibility(1 if next_visible else 0)
                volume["volume"].Modified()
        self._apply_transfer_functions_to_property(
            volume["prop"], volume["color"], volume["opacity"]
        )
        volume["prop"].Modified()
        if visibility_changed:
            self._rebuild_visible_multi_volume()
        else:
            render_port = volume.get("render_port")
            if render_port is not None:
                self.multi_volume.SetVolume(volume["volume"], int(render_port))
                self.multi_volume.Modified()
                self.multi_mapper.Modified()
        if visibility_changed:
            self._rebuild_annotation_actors()
        if render:
            self.render()
