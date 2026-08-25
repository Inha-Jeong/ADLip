"""
train.py
Stage 1 : latent + same + diff + silence + delta_reg + smooth
Stage 2 : + sync loss (lambda_sync > 0)
Stage 3 : + GAN mouth discriminator (lambda_adv > 0)
"""
import random
import logging
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, "/home/ihjung/2026/ADLip2")

from models.vae_wrapper    import VAEWrapper
from models.generator      import TemporalLipGenerator
from models.discriminator  import MouthDiscriminator
from data.dataset          import LipSyncDataset
from losses                import LossWeights, compute_losses, d_loss_lsgan, g_loss_lsgan, feature_matching_loss, syncnet_feature_matching_loss
from utils.lip_utils       import encode_seq, decode_seq, paste_lips_to_face
from utils.syncnet_loader  import load_latentsync
from utils.visualizer      import save_samples

N_FRAMES = 16


# ── 시드 ─────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


# ── TensorBoard 키 매핑 ───────────────────────────────────────────
ITER_KEYS = [
    ("iter/loss_total",      "total"),
    ("iter/loss_latent",     "latent"),
    ("iter/loss_same",       "same"),
    ("iter/loss_diff",       "diff"),
    ("iter/loss_delta_reg",  "delta_reg"),
    ("iter/loss_silence",    "silence"),
    ("iter/loss_smooth",     "smooth"),
    ("iter/loss_sync",       "sync"),
    ("iter/loss_gan",        "adv"),
    ("iter/loss_disc",       "d_loss"),
    ("iter/loss_fm",         "fm"),
    ("iter/loss_sync_fm",    "sync_fm"),
    ("iter/diff_dist",       "diff_dist"),
    ("iter/pos_sim",         "pos_sim"),
    ("iter/neg_sim",         "neg_sim"),
    ("iter/delta_A_norm",    "delta_A_norm"),
    ("iter/delta_B_norm",    "delta_B_norm"),
    ("iter/delta_neg_norm",  "delta_neg_norm"),
    ("iter/delta_zero_norm", "delta_zero_norm"),
    ("iter/delta_norm",      "dn"),
    ("iter/d_real_mean",     "d_real_mean"),
    ("iter/d_fake_mean",     "d_fake_mean"),
]
EPOCH_KEYS = [
    ("train/loss_total",     "total"),
    ("train/loss_latent",    "latent"),
    ("train/loss_same",      "same"),
    ("train/loss_diff",      "diff"),
    ("train/loss_delta_reg", "delta_reg"),
    ("train/loss_silence",   "silence"),
    ("train/loss_smooth",    "smooth"),
    ("train/loss_sync",      "sync"),
    ("train/loss_gan",       "adv"),
    ("train/loss_disc",      "d_loss"),
    ("train/loss_fm",        "fm"),
    ("train/loss_sync_fm",   "sync_fm"),
    ("train/diff_dist",      "diff_dist"),
    ("train/pos_sim",        "pos_sim"),
    ("train/neg_sim",        "neg_sim"),
    ("train/delta_norm",     "dn"),
]

def log_iter(writer, m, step):
    for tb_k, m_k in ITER_KEYS:
        if m_k in m:
            writer.add_scalar(tb_k, m[m_k], step)

def log_epoch(writer, ep, epoch):
    avg = lambda k: float(np.mean(ep[k]))
    for tb_k, m_k in EPOCH_KEYS:
        writer.add_scalar(tb_k, avg(m_k), epoch)
    return {k: float(np.mean(v)) for k, v in ep.items()}


# ── 학습 ─────────────────────────────────────────────────────────
def train(cfg_path, device_str, ckpt_path=None, out_dir=None):
    cfg    = OmegaConf.load(cfg_path)
    device = torch.device(device_str)
    set_seed(cfg.train.get("seed", 42))

    run_name    = cfg.get("run_name", "")
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{run_name}_{timestamp}" if run_name else timestamp
    save_dir    = Path(out_dir) if out_dir else Path(cfg.results.root) / folder_name
    samples_dir = save_dir / "samples"
    tb_dir      = save_dir / "tb"
    for d in [save_dir, samples_dir, tb_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(save_dir / "train.log"), level=logging.INFO,
        format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
        force=True,
    )
    log = logging.getLogger()
    OmegaConf.save(cfg, save_dir / "config.yaml")

    # VAE (frozen)
    vae = VAEWrapper(cfg.vae.model_name).to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    with torch.no_grad():
        z_dummy = vae.encode(torch.zeros(1, 3, 96, 96).to(device))
        _, C, H, W = z_dummy.shape
    print(f"latent: {z_dummy.shape}", flush=True)
    log.info(f"latent: {z_dummy.shape}")

    # Generator
    model = TemporalLipGenerator(
        latent_dim=C, spatial_len=H*W, audio_in=384,
        audio_len=cfg.model.audio_len, n_frames=N_FRAMES,
        dim=cfg.model.dim, num_heads=cfg.model.num_heads,
        spatial_layers=cfg.model.spatial_layers,
        temporal_layers=cfg.model.temporal_layers,
        ffn_dim_ratio=cfg.model.ffn_dim_ratio,
        dropout=cfg.model.dropout, alpha=cfg.model.alpha,
    ).to(device)

    if ckpt_path:
        raw  = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd   = raw["model"] if "model" in raw else raw
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"Loaded: {ckpt_path}", flush=True)
        log.info(f"Loaded: {ckpt_path}")
        if missing:
            print(f"  missing ({len(missing)}): {missing[:3]}", flush=True)
        log.info(f"Loaded: {ckpt_path} | missing={len(missing)} unexpected={len(unexpected)}")

    # Loss / SyncNet
    weights    = LossWeights.from_cfg(cfg)
    syncnet    = load_latentsync(cfg.syncnet.ckpt_path, device) if weights.lambda_sync > 0 else None
    ref_scale  = cfg.model.get("ref_scale", 1.0)
    lambda_adv = cfg.loss.get("lambda_adv", 0.0)

    # Discriminator (Stage 3)
    disc  = None
    opt_D = None
    if lambda_adv > 0:
        ndf   = cfg.model.get("ndf", 64)
        disc  = MouthDiscriminator(ndf=ndf, in_ch=4).to(device)
        opt_D = torch.optim.Adam(
            disc.parameters(),
            lr=cfg.train.get("lr_d", 1e-5),
            betas=(0.5, 0.999),
        )
        print(f"Discriminator 초기화 (ndf={ndf})", flush=True)
        log.info(f"Discriminator 초기화 (ndf={ndf})")
        # 체크포인트에 disc 저장돼 있으면 로드
        if ckpt_path:
            raw = torch.load(ckpt_path, map_location=device, weights_only=False)
            if "disc" in raw:
                disc.load_state_dict(raw["disc"])
                opt_D.load_state_dict(raw["opt_D"])
                print("  discriminator checkpoint 로드됨", flush=True)
                log.info("discriminator checkpoint 로드됨")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=1e-4)

    # DataLoaders
    def make_loader(split, shuffle):
        ds = LipSyncDataset(
            cfg.data.root, split=split,
            samples_per_video=cfg.data.samples_per_video,
            splits_dir=cfg.data.get("splits_dir", None),
            ref_repeat=cfg.data.get("ref_repeat", False),
        )
        return DataLoader(
            ds, batch_size=cfg.train.batch_size, shuffle=shuffle,
            num_workers=cfg.train.num_workers, pin_memory=True,
            worker_init_fn=seed_worker if shuffle else None,
        )

    loader     = make_loader("train", shuffle=True)
    val_loader = make_loader("val",   shuffle=False)

    writer      = SummaryWriter(log_dir=str(tb_dir))
    best_loss   = float("inf")
    global_step = 0
    start_epoch = 1
    if ckpt_path:
        _raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "epoch" in _raw:
            start_epoch = _raw["epoch"] + 1
            print(f"이어서 학습: epoch {start_epoch}부터", flush=True)

    model.eval()
    save_samples(model, vae, cfg, device, samples_dir, epoch=0, writer=writer)
    model.train()

    log.info(f"run_name={folder_name} | epochs={cfg.train.epochs} | lr={cfg.train.lr} | batch={cfg.train.batch_size}")
    for epoch in range(start_epoch, cfg.train.epochs + 1):
        model.train()
        if disc is not None:
            disc.train()

        ep = {k: [] for k in [
            "total","latent","same","diff","diff_dist","silence",
            "delta_reg","smooth","mouth","sync","adv","d_loss",
            "fm","sync_fm","d_real_mean","d_fake_mean","pos_sim","neg_sim","dn",
            "delta_A_norm","delta_B_norm","delta_neg_norm","delta_zero_norm",
        ]}

        for batch in loader:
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

            fwd = dict(
                z_out_A=z_out_A, z_out_B=z_out_B, z_gt=z_gt,
                delta_A=delta_A, delta_B=delta_B,
                delta_zero=delta_zero, delta_neg=delta_neg,
            )

            if weights.lambda_mouth > 0:
                fwd.update(
                    pred_A_imgs=decode_seq(vae, z_out_A),
                    pred_B_imgs=decode_seq(vae, z_out_B),
                    target_lips=target_lips,
                )

            if weights.lambda_sync > 0 and syncnet is not None:
                pred_A_imgs = fwd["pred_A_imgs"] if "pred_A_imgs" in fwd else decode_seq(vae, z_out_A)
                face_w_pred = paste_lips_to_face(face_window, pred_A_imgs, lip_bbox)
                fwd["face_embed"]  = syncnet.get_image_embed(face_w_pred)
                fwd["audio_embed"] = syncnet.get_audio_embed(mel)
                if weights.lambda_sync_fm > 0:
                    face_w_real = paste_lips_to_face(face_window, target_lips, lip_bbox)
                    fwd["sync_real_feats"] = syncnet.get_image_features(face_w_real.detach())
                    fwd["sync_fake_feats"] = syncnet.get_image_features(face_w_pred)

            loss, m = compute_losses(fwd, weights)

            # ── Discriminator update (Stage 3) ───────────────────
            loss_adv_val = torch.zeros([], device=device)
            loss_d_val   = torch.zeros([], device=device)
            loss_fm_val  = torch.zeros([], device=device)

            if lambda_adv > 0 and disc is not None:
                pred_A_imgs = (
                    fwd["pred_A_imgs"] if "pred_A_imgs" in fwd
                    else decode_seq(vae, z_out_A)
                )
                BT = B_cur * N_FRAMES

                # mel resize → [B*T, 1, 96, 96]로 확장
                mel_exp     = mel.unsqueeze(1).expand(-1, N_FRAMES, -1, -1, -1)
                mel_flat    = mel_exp.reshape(BT, 1, mel.shape[2], mel.shape[3])
                mel_96      = F.interpolate(mel_flat, size=(96,96), mode='bilinear', align_corners=False)

                # audio-conditioned D 입력: lip + mel
                target_flat = target_lips.reshape(BT, 3, 96, 96).detach()
                pred_detach = pred_A_imgs.reshape(BT, 3, 96, 96).detach()
                pred_grad   = pred_A_imgs.reshape(BT, 3, 96, 96)

                d_in_real   = torch.cat([target_flat, mel_96.detach()], dim=1)  # [BT, 4, 96, 96]
                d_in_fake   = torch.cat([pred_detach, mel_96.detach()], dim=1)
                d_in_fake_g = torch.cat([pred_grad,   mel_96.detach()], dim=1)

                # D update (매 d_freq step마다)
                do_d_update = global_step % cfg.train.get("d_freq", 1) == 0
                if do_d_update:
                    opt_D.zero_grad()
                    d_real_out, _          = disc.get_features(d_in_real)
                    d_fake_out, _          = disc.get_features(d_in_fake)
                    loss_d                 = d_loss_lsgan(d_real_out, d_fake_out)
                    loss_d.backward()
                    opt_D.step()
                    loss_d_val = loss_d.detach()

                # G adv + feature matching (D frozen)
                disc.requires_grad_(False)
                d_real_out, feat_real = disc.get_features(d_in_real.detach())
                d_fake_out, feat_fake = disc.get_features(d_in_fake_g)
                loss_adv_val = g_loss_lsgan(d_fake_out)
                loss         = loss + lambda_adv * loss_adv_val
                if weights.lambda_fm > 0:
                    loss_fm_val = feature_matching_loss(feat_real, feat_fake)
                    loss        = loss + weights.lambda_fm * loss_fm_val
                m["d_real_mean"] = d_real_out.detach().mean().item()
                m["d_fake_mean"] = d_fake_out.detach().mean().item()
                disc.requires_grad_(True)

            if "d_real_mean" not in m: m["d_real_mean"] = 0.0
            if "d_fake_mean" not in m: m["d_fake_mean"] = 0.0
            m["sync_fm"] = m.get("sync_fm", 0.0)
            m["adv"]    = loss_adv_val.item()
            m["d_loss"] = loss_d_val.item()
            m["fm"]     = loss_fm_val.item() if lambda_adv > 0 and disc is not None else 0.0
            m["total"]  = loss.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            for k, v in m.items():
                if k in ep:
                    ep[k].append(v)
            log_iter(writer, m, global_step)
            global_step += 1

            if global_step % 100 == 0:
                msg = (
                    f"[ep{epoch} iter{global_step}] "
                    f"loss={m['total']:.4f} latent={m['latent']:.4f} "
                    f"same={m['same']:.4f} diff={m['diff']:.4f} dist={m['diff_dist']:.4f} "
                    f"sil={m['silence']:.4f} smo={m['smooth']:.4f} "
                    f"sync={m['sync']:.4f} pos={m['pos_sim']:.4f} neg={m['neg_sim']:.4f} "
                    f"gan={m['adv']:.4f} disc={m['d_loss']:.4f} fm={m['fm']:.4f} "
                    f"delta_A={m['delta_A_norm']:.4f} delta_zero={m['delta_zero_norm']:.4f} dn={m['dn']:.4f} d_real={m['d_real_mean']:.3f} d_fake={m['d_fake_mean']:.3f}"
                )
                print(msg, flush=True); log.info(msg)

        avgs = log_epoch(writer, ep, epoch)
        msg  = (
            f"[epoch {epoch}] "
            + " ".join(f"{k}={avgs[k]:.4f}" for k in
                       ["total","latent","same","diff","silence","delta_reg",
                        "smooth","mouth","sync","sync_fm","adv","d_loss","dn"])
        )
        print(msg, flush=True); log.info(msg)

        if epoch % cfg.sample.save_every == 0:
            model.eval()
            save_samples(model, vae, cfg, device, samples_dir, epoch, writer)

            with torch.no_grad():
                val_lat, val_sync_list, val_pos, val_neg = [], [], [], []
                for vb in val_loader:
                    vA   = vb["ref_lips_A"].to(device)
                    vt   = vb["target_lips"].to(device)
                    va   = vb["audios"].to(device)
                    vmel = vb["mel"].to(device)
                    vfw  = vb["face_window"].to(device)
                    vbb  = vb["lip_bbox"].to(device)

                    z_vA  = encode_seq(vae, vA) * ref_scale
                    z_vgt = encode_seq(vae, vt)
                    z_vo, _ = model(z_vA, va)
                    val_lat.append(torch.nn.functional.l1_loss(z_vo, z_vgt).item())

                    if syncnet is not None and weights.lambda_sync > 0:
                        from utils.lip_utils import decode_seq as _dec
                        pred_v   = _dec(vae, z_vo)
                        face_v   = paste_lips_to_face(vfw, pred_v, vbb)
                        fe       = syncnet.get_image_embed(face_v)
                        ae       = syncnet.get_audio_embed(vmel)
                        from losses import sync_loss_infonce, sync_loss_contrastive
                        if weights.sync_temperature > 0:
                            vs, vp, vn = sync_loss_infonce(fe, ae, weights.sync_temperature)
                        else:
                            vs, vp, vn = sync_loss_contrastive(fe, ae, weights.sync_margin)
                        val_sync_list.append(vs.item())
                        val_pos.append(vp); val_neg.append(vn)
                        if weights.lambda_sync_fm > 0:
                            vreal_feats = syncnet.get_image_features(face_v.detach())
                            vpred_feats = syncnet.get_image_features(face_v)
                            from losses import syncnet_feature_matching_loss as _sfm
                            val_sync_fm = _sfm(vreal_feats, vpred_feats).item()

            val_loss = float(np.mean(val_lat))
            writer.add_scalar("val/loss_latent", val_loss, epoch)
            if val_sync_list:
                writer.add_scalar("val/loss_sync", float(np.mean(val_sync_list)), epoch)
                writer.add_scalar("val/pos_sim",   float(np.mean(val_pos)),       epoch)
                writer.add_scalar("val/neg_sim",   float(np.mean(val_neg)),        epoch)
                if weights.lambda_sync_fm > 0 and "val_sync_fm" in dir():
                    writer.add_scalar("val/loss_sync_fm", val_sync_fm, epoch)
                log.info(f"[val epoch {epoch}] latent={val_loss:.4f} sync={np.mean(val_sync_list):.4f} pos={np.mean(val_pos):.4f} neg={np.mean(val_neg):.4f}")
                print(f"  [val] latent={val_loss:.4f} sync={np.mean(val_sync_list):.4f} pos={np.mean(val_pos):.4f} neg={np.mean(val_neg):.4f}", flush=True)
            else:
                log.info(f"[val epoch {epoch}] loss={val_loss:.4f}")
                print(f"  [val] loss={val_loss:.4f}", flush=True)
            model.train()
            if disc is not None:
                disc.train()

        ckpt_dict = {
            "epoch": epoch, "loss": avgs["total"],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if disc is not None:
            ckpt_dict["disc"]  = disc.state_dict()
            ckpt_dict["opt_D"] = opt_D.state_dict()

        torch.save(ckpt_dict, save_dir / "last.pt")
        if avgs["total"] < best_loss:
            best_loss = avgs["total"]
            torch.save(ckpt_dict, save_dir / "best.pt")
            log.info(f"  [best] epoch={epoch} loss={best_loss:.4f}")

    writer.close()
    print(f"done. results: {save_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg",    default="/home/ihjung/2026/ADLip2/configs/train.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ckpt",   default=None)
    parser.add_argument("--out_dir", default=None, help="기존 결과 폴더에 이어쓰기")
    args = parser.parse_args()
    train(args.cfg, args.device, args.ckpt, args.out_dir)