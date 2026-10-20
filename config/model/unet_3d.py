_base_ = ["../preprocessing/gcd.py"]

model = dict(
    type="UNet",
    act="RELU",
    norm="BATCH",
    out_channels=4,
)  # 模型
# ckpt = "checkpoint/3d_unet_2025.pth"  # 權重檔
ckpt = "checkpoint/mwhs_60_20_20_fold3/unet3d.pth"  # 權重檔
default_layer = "decoder1"  # xai_layer_targets 中的最外層 decoder 別名

