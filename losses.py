#/home/ihjung/2026/ADLip2/losses.py
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    lambda_latent:    float
    lambda_same:      float
    lambda_diff:      float
    diff_margin:      float
    lambda_silence:   float
    lambda_delta_reg: float
    lambda_smooth:    float
    lambda_mouth:     float
    lambda_sync:       float
    sync_margin:       float
    sync_temperature:  float  # > 0 이면 InfoNCE, 0 이면 hinge
    lambda_adv:       float
    lambda_fm:        float
    lambda_sync_fm:   float

    @classmethod
    def from_cfg(cls, cfg):
        c = cfg.loss
        return cls(
            lambda_latent    = c.lambda_latent,
            lambda_same      = c.get("lambda_same",      0.1),
            lambda_diff      = c.get("lambda_diff",      0.05),
            diff_margin      = c.get("diff_margin",      0.3),
            lambda_silence   = c.get("lambda_silence",   0.01),
            lambda_delta_reg = c.get("lambda_delta_reg", 0.01),
            lambda_smooth    = c.get("lambda_smooth",    0.05),
            lambda_mouth     = c.get("lambda_mouth",     0.0),
            lambda_sync      = c.get("lambda_sync",      0.0),
            sync_margin      = c.get("sync_margin",      0.2),
            sync_temperature = c.get("sync_temperature",  0.0),
            lambda_adv       = c.get("lambda_adv",       0.0),
            lambda_fm        = c.get("lambda_fm",         0.0),
            lambda_sync_fm   = c.get("lambda_sync_fm",    0.0),
        )


def sync_loss_contrastive(face_embed, audio_embed, margin=0.2):
    pos  = F.cosine_similarity(face_embed, audio_embed, dim=1)
    perm = torch.roll(torch.arange(face_embed.shape[0], device=face_embed.device), 1)
    neg  = F.cosine_similarity(face_embed, audio_embed[perm], dim=1)
    loss = F.relu(margin - pos + neg).mean()
    return loss, pos.mean().item(), neg.mean().item()


def compute_losses(fwd: dict, w: LossWeights) -> tuple[torch.Tensor, dict]:
    l1     = F.l1_loss
    device = fwd["z_gt"].device

    loss_latent  = (l1(fwd["z_out_A"], fwd["z_gt"]) + l1(fwd["z_out_B"], fwd["z_gt"])) / 2
    loss_same    = l1(fwd["z_out_A"], fwd["z_out_B"])
    diff_dist    = l1(fwd["delta_A"], fwd["delta_neg"].detach())
    loss_diff    = torch.relu(w.diff_margin - diff_dist)
    loss_silence = fwd["delta_zero"].abs().mean()
    loss_dreg    = (fwd["delta_A"].abs().mean() + fwd["delta_B"].abs().mean()) / 2
    loss_smooth  = (
        l1(fwd["delta_A"][:, 1:], fwd["delta_A"][:, :-1]) +
        l1(fwd["delta_B"][:, 1:], fwd["delta_B"][:, :-1])
    ) / 2

    loss_mouth = torch.zeros([], device=device)
    if w.lambda_mouth > 0 and "pred_A_imgs" in fwd:
        from utils.lip_utils import crop_mouth
        loss_mouth = (
            l1(crop_mouth(fwd["pred_A_imgs"]), crop_mouth(fwd["target_lips"])) +
            l1(crop_mouth(fwd["pred_B_imgs"]), crop_mouth(fwd["target_lips"]))
        ) / 2

    loss_sync = torch.zeros([], device=device)
    pos_sim = neg_sim = 0.0
    if w.lambda_sync > 0 and "face_embed" in fwd:
        if w.sync_temperature > 0:
            loss_sync, pos_sim, neg_sim = sync_loss_infonce(
                fwd["face_embed"], fwd["audio_embed"], w.sync_temperature
            )
        else:
            loss_sync, pos_sim, neg_sim = sync_loss_contrastive(
                fwd["face_embed"], fwd["audio_embed"], w.sync_margin
            )

    loss_sync_fm = torch.zeros([], device=device)
    if w.lambda_sync_fm > 0 and "sync_real_feats" in fwd:
        loss_sync_fm = syncnet_feature_matching_loss(
            fwd["sync_real_feats"], fwd["sync_fake_feats"]
        )

    total = (
        w.lambda_latent    * loss_latent  +
        w.lambda_same      * loss_same    +
        w.lambda_diff      * loss_diff    +
        w.lambda_silence   * loss_silence +
        w.lambda_delta_reg * loss_dreg    +
        w.lambda_smooth    * loss_smooth  +
        w.lambda_mouth     * loss_mouth   +
        w.lambda_sync      * loss_sync    +
        w.lambda_sync_fm   * loss_sync_fm
    )

    return total, {
        "total":          total.item(),
        "latent":         loss_latent.item(),
        "same":           loss_same.item(),
        "diff":           loss_diff.item(),
        "diff_dist":      diff_dist.item(),
        "silence":        loss_silence.item(),
        "delta_reg":      loss_dreg.item(),
        "smooth":         loss_smooth.item(),
        "mouth":          loss_mouth.item(),
        "sync":           loss_sync.item(),
        "sync_fm":        loss_sync_fm.item(),
        "pos_sim":        pos_sim,
        "neg_sim":        neg_sim,
        "dn":             fwd["delta_A"].abs().mean().item(),
        "delta_A_norm":   fwd["delta_A"].abs().mean().item(),
        "delta_B_norm":   fwd["delta_B"].abs().mean().item(),
        "delta_neg_norm": fwd["delta_neg"].abs().mean().item(),
        "delta_zero_norm":fwd["delta_zero"].abs().mean().item(),
    }



def sync_loss_infonce(face_embed, audio_embed, temperature=0.07):
    """
    InfoNCE: 절대 saturate 안 함
    temperature 낮을수록 강하게 학습
    """
    face_n  = F.normalize(face_embed, dim=-1)
    audio_n = F.normalize(audio_embed, dim=-1)
    logits  = face_n @ audio_n.T / temperature   # [B, B]
    labels  = torch.arange(logits.size(0), device=logits.device)
    loss    = F.cross_entropy(logits, labels)

    # 모니터링용 pos/neg sim
    pos  = F.cosine_similarity(face_embed, audio_embed, dim=1).mean().item()
    perm = torch.roll(torch.arange(face_embed.shape[0], device=face_embed.device), 1)
    neg  = F.cosine_similarity(face_embed, audio_embed[perm], dim=1).mean().item()
    return loss, pos, neg

# ── GAN Loss (LSGAN) ──────────────────────────────────────────────
def d_loss_lsgan(d_real, d_fake, smooth=0.9):
    """Discriminator: real→smooth, fake→0  (label smoothing)"""
    return ((d_real - smooth)**2).mean() * 0.5 + (d_fake**2).mean() * 0.5


def g_loss_lsgan(d_fake):
    """Generator: fool discriminator"""
    return ((d_fake - 1)**2).mean()

def feature_matching_loss(feat_real, feat_fake):
    """D 중간 feature를 real/fake 사이에서 맞춤 (pix2pixHD 방식)"""
    loss = 0.0
    for fr, ff in zip(feat_real, feat_fake):
        loss += F.l1_loss(ff, fr.detach())
    return loss

def syncnet_feature_matching_loss(real_feats, fake_feats):
    """
    SyncNet visual encoder 중간 feature supervision (cosine similarity 기반)
    blocks (5,7) feature만 사용
    """
    loss = 0.0
    for rf, ff in zip(real_feats, fake_feats):
        rf_flat = rf.detach().flatten(1)
        ff_flat = ff.flatten(1)
        loss += (1 - F.cosine_similarity(ff_flat, rf_flat, dim=1)).mean()
    return loss / len(real_feats)
