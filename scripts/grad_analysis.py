import sys, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, "/home/ihjung/2026/ADLip2")

from models.vae_wrapper   import VAEWrapper
from models.generator     import TemporalLipGenerator
from data.dataset         import LipSyncDataset
from losses               import LossWeights, sync_loss_infonce, sync_loss_contrastive, syncnet_feature_matching_loss
from utils.lip_utils      import encode_seq, decode_seq, paste_lips_to_face
from utils.syncnet_loader import load_latentsync
from models.discriminator import MouthDiscriminator
from losses import d_loss_lsgan, g_loss_lsgan

N_FRAMES = 16


def get_grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def get_module_grad_norms(model):
    modules = {
        "z_proj":         model.z_proj,
        "audio_proj":     model.audio_proj,
        "spatial_layers": model.spatial_layers,
        "temporal_layers":model.temporal_layers,
        "z_unproj":       model.z_unproj,
    }
    result = {}
    for name, module in modules.items():
        total = 0.0
        for p in module.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        result[name] = total ** 0.5
    return result


def measure_grad(loss_tensor, model):
    model.zero_grad()
    loss_tensor.backward(retain_graph=True)
    g    = get_grad_norm(model)
    mods = get_module_grad_norms(model)
    model.zero_grad()
    return g, mods


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg",       required=True)
    parser.add_argument("--ckpt",      required=True)
    parser.add_argument("--device",    default="cuda:0")
    parser.add_argument("--n_batches", type=int, default=30)
    parser.add_argument("--out",       default="results/grad_analysis")
    args = parser.parse_args()

    cfg     = OmegaConf.load(args.cfg)
    device  = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer  = SummaryWriter(log_dir=str(out_dir / "tb"))

    # VAE
    vae = VAEWrapper(cfg.vae.model_name).to(device)
    vae.eval()
    for p in vae.parameters(): p.requires_grad = False

    with torch.no_grad():
        z_dummy = vae.encode(torch.zeros(1,3,96,96).to(device))
        _, C, H, W = z_dummy.shape

    # Generator - eval로 재현성 확보
    model = TemporalLipGenerator(
        latent_dim=C, spatial_len=H*W, audio_in=384,
        audio_len=cfg.model.audio_len, n_frames=N_FRAMES,
        dim=cfg.model.dim, num_heads=cfg.model.num_heads,
        spatial_layers=cfg.model.spatial_layers,
        temporal_layers=cfg.model.temporal_layers,
        ffn_dim_ratio=cfg.model.ffn_dim_ratio,
        dropout=cfg.model.dropout, alpha=cfg.model.alpha,
    ).to(device)

    raw = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd  = raw["model"] if "model" in raw else raw
    model.load_state_dict(sd, strict=False)
    model.eval()  # dropout 끔 → 재현성
    print(f"Loaded: {args.ckpt}")

    weights   = LossWeights.from_cfg(cfg)
    ref_scale = cfg.model.get("ref_scale", 1.0)

    # SyncNet - 명시적 freeze
    # Discriminator 로드
    disc = None
    lambda_adv = cfg.loss.get("lambda_adv", 0.0)
    if lambda_adv > 0:
        ndf  = cfg.model.get("ndf", 32)
        disc = MouthDiscriminator(ndf=ndf, in_ch=4).to(device)
        raw_ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        if "disc" in raw_ckpt:
            disc.load_state_dict(raw_ckpt["disc"])
            print("Discriminator loaded")
        disc.eval()
        for p in disc.parameters(): p.requires_grad = False

    syncnet = None
    if weights.lambda_sync > 0:
        syncnet = load_latentsync(cfg.syncnet.ckpt_path, device)
        syncnet.eval()
        for p in syncnet.parameters(): p.requires_grad = False

    ds = LipSyncDataset(
        cfg.data.root, split="val",
        samples_per_video=20,
        splits_dir=cfg.data.get("splits_dir", None),
        ref_repeat=cfg.data.get("ref_repeat", False),
    )
    loader = DataLoader(ds, batch_size=cfg.train.batch_size,
                        shuffle=True, num_workers=0)

    loss_names = ["latent","same","diff","silence","delta_reg","smooth"]
    if lambda_adv > 0 and disc is not None: loss_names.append("adv")
    if weights.lambda_sync > 0:    loss_names.append("sync")
    if weights.lambda_sync_fm > 0: loss_names.append("sync_fm")

    MOD_NAMES = ["z_proj","audio_proj","spatial_layers","temporal_layers","z_unproj"]

    # raw / weighted 둘 다 누적
    accum_raw  = {n: [] for n in loss_names}
    accum_wt   = {n: [] for n in loss_names}
    accum_mods = {n: {m: [] for m in MOD_NAMES} for n in loss_names}

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= args.n_batches:
            break

        target_lips = batch["target_lips"].to(device)
        ref_lips_A  = batch["ref_lips_A"].to(device)
        ref_lips_B  = batch["ref_lips_B"].to(device)
        audios      = batch["audios"].to(device)
        mel         = batch["mel"].to(device)
        face_window = batch["face_window"].to(device)
        lip_bbox    = batch["lip_bbox"].to(device)
        B_cur       = audios.shape[0]

        zero_audio = torch.zeros_like(audios)
        audio_neg  = audios[torch.roll(torch.arange(B_cur, device=device), 1)]

        with torch.no_grad():
            z_A  = encode_seq(vae, ref_lips_A)
            z_B  = encode_seq(vae, ref_lips_B)
            z_gt = encode_seq(vae, target_lips)

        z_A_in = z_A * ref_scale
        z_B_in = z_B * ref_scale

        z_out_A,    delta_A    = model(z_A_in, audios)
        z_out_B,    delta_B    = model(z_B_in, audios)
        z_out_zero, delta_zero = model(z_A_in, zero_audio)
        z_out_neg,  delta_neg  = model(z_A_in, audio_neg)

        l1 = F.l1_loss

        # raw losses (lambda 미적용)
        raw_losses = {
            "latent":    (l1(z_out_A,z_gt)+l1(z_out_B,z_gt))/2,
            "same":      l1(z_out_A, z_out_B),
            "diff":      torch.relu(weights.diff_margin - l1(delta_A, delta_neg.detach())),
            "silence":   delta_zero.abs().mean(),
            "delta_reg": (delta_A.abs().mean()+delta_B.abs().mean())/2,
            "smooth":    (l1(delta_A[:,1:],delta_A[:,:-1])+l1(delta_B[:,1:],delta_B[:,:-1]))/2,
        }

        lambdas = {
            "latent":    weights.lambda_latent,
            "same":      weights.lambda_same,
            "diff":      weights.lambda_diff,
            "silence":   weights.lambda_silence,
            "delta_reg": weights.lambda_delta_reg,
            "smooth":    weights.lambda_smooth,
        }

        # sync
        pred_A_imgs = None
        face_w_pred = None
        if syncnet is not None and weights.lambda_sync > 0:
            pred_A_imgs = decode_seq(vae, z_out_A)
            face_w_pred = paste_lips_to_face(face_window, pred_A_imgs, lip_bbox)
            face_embed  = syncnet.get_image_embed(face_w_pred)
            audio_embed = syncnet.get_audio_embed(mel)
            if weights.sync_temperature > 0:
                ls, _, _ = sync_loss_infonce(face_embed, audio_embed, weights.sync_temperature)
            else:
                ls, _, _ = sync_loss_contrastive(face_embed, audio_embed, weights.sync_margin)
            raw_losses["sync"] = ls
            lambdas["sync"]    = weights.lambda_sync

        # sync_fm
        if syncnet is not None and weights.lambda_sync_fm > 0:
            if pred_A_imgs is None:
                pred_A_imgs = decode_seq(vae, z_out_A)
                face_w_pred = paste_lips_to_face(face_window, pred_A_imgs, lip_bbox)
            face_w_real = paste_lips_to_face(face_window, target_lips, lip_bbox)
            real_feats  = syncnet.get_image_features(face_w_real.detach())
            fake_feats  = syncnet.get_image_features(face_w_pred)
            raw_losses["sync_fm"] = syncnet_feature_matching_loss(real_feats, fake_feats)
            lambdas["sync_fm"]    = weights.lambda_sync_fm

        # adv (g_loss_lsgan 기준 - train.py와 동일)
        if disc is not None and lambda_adv > 0:
            if pred_A_imgs is None:
                pred_A_imgs = decode_seq(vae, z_out_A)
            BT       = B_cur * N_FRAMES
            mel_exp  = mel.unsqueeze(1).expand(-1, N_FRAMES, -1, -1, -1)
            mel_flat = mel_exp.reshape(BT, 1, mel.shape[2], mel.shape[3])
            mel_96   = F.interpolate(mel_flat, size=(96,96), mode="bilinear", align_corners=False)
            pred_flat   = pred_A_imgs.reshape(BT, 3, 96, 96)
            d_in_fake_g = torch.cat([pred_flat, mel_96.detach()], dim=1)
            d_fake_out, _ = disc.get_features(d_in_fake_g)
            raw_losses["adv"] = g_loss_lsgan(d_fake_out)
            lambdas["adv"]    = lambda_adv

        # 각 loss별 gradient 측정
        print(f"\n[batch {batch_idx}]")
        for name in loss_names:
            if name not in raw_losses:
                continue

            raw_val = raw_losses[name]
            wt_val  = lambdas[name] * raw_val

            # raw gradient
            g_raw, _ = measure_grad(raw_val, model)
            # weighted gradient + module별
            g_wt, mods = measure_grad(wt_val, model)

            accum_raw[name].append(g_raw)
            accum_wt[name].append(g_wt)
            for m, v in mods.items():
                accum_mods[name][m].append(v)

            print(f"  {name:12s} raw={g_raw:.5f}  weighted={g_wt:.5f}  "
                  f"(lambda={lambdas[name]}  loss={raw_val.item():.4f})")

    # 최종 평균
    print("\n\n===== 평균 gradient norm (전체 generator) =====")
    print(f"{'loss':12s}  {'raw':>10s}  {'weighted':>10s}")
    for name in loss_names:
        if accum_raw[name]:
            r = np.mean(accum_raw[name])
            w = np.mean(accum_wt[name])
            print(f"  {name:12s}  {r:10.5f}  {w:10.5f}")
            writer.add_scalar(f"grad/raw/{name}",      r, 0)
            writer.add_scalar(f"grad/weighted/{name}", w, 0)

    print("\n===== 모듈별 gradient norm (weighted) =====")
    for name in loss_names:
        if not accum_wt[name]: continue
        print(f"  [{name}]")
        for m in MOD_NAMES:
            if accum_mods[name][m]:
                avg = np.mean(accum_mods[name][m])
                print(f"    {m:20s}: {avg:.5f}")
                writer.add_scalar(f"grad_module/{name}/{m}", avg, 0)

    writer.close()
    print(f"\n완료: {out_dir}")


if __name__ == "__main__":
    main()
