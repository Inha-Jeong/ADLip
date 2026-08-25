#/home/ihjung/2026/ADLip2/utils/syncnet_loader.py
import torch
from models.latentsync import SyncNet as LatentSyncNet

SYNCNET_CONFIG = {
    "audio_encoder": {
        "in_channels": 1,
        "block_out_channels": [32, 64, 128, 256, 512, 1024, 2048],
        "downsample_factors": [[2, 1], 2, 2, 1, 2, 2, [2, 3]],
        "attn_blocks": [0, 0, 0, 0, 0, 0, 0],
        "dropout": 0.0,
    },
    "visual_encoder": {
        "in_channels": 48,
        "block_out_channels": [64, 128, 256, 256, 512, 1024, 2048, 2048],
        "downsample_factors": [[1, 2], 2, 2, 2, 2, 2, 2, 2],
        "attn_blocks": [0, 0, 0, 0, 0, 0, 0, 0],
        "dropout": 0.0,
    },
}


def load_latentsync(ckpt_path: str, device) -> LatentSyncNet:
    model = LatentSyncNet(SYNCNET_CONFIG).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"LatentSync loaded & frozen: {ckpt_path}", flush=True)
    return model