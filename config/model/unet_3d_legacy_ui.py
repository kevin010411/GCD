"""UNet3D with former UI CAM semantics; inherit model/input settings unchanged."""

_base_ = ["unet_3d.py"]
# The current model metadata uses decoder1 for the former "decoder 1" alias.
default_layer = "decoder1"
cam_protocol = dict(
    target_region="tile_prediction",
    reduction="sum",
    relu_stage="after_fusion",
)
