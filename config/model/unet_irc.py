_base_ = ["../preprocessing/gcd.py"]

model = dict(
    type="UNetIRC",
    skip_encoder_name="CBAM",
    patch_size=2,
    out_channels=4,
    deep_sup=True,
)  # 模型
ckpt = "checkpoint/mwhs_60_20_20_fold3/unetirc.pth"  # 權重檔
default_layer = "decoder4"  # 預設 CAM 層

