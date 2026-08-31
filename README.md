
[Uploading 26-1성과공유회.pdf…]()
[ADLip_README.md](https://github.com/user-attachments/files/31525823/ADLip_README.md)
# ADLip

**Audio-Driven Lip Generation Research Prototype**

ADLip is an experimental audio-driven talking-head project focused on generating and controlling the **lip region** from speech audio.

The project explores whether audio-conditioned latent deformation can preserve reference appearance while generating mouth motion that follows the input speech.

> **Status:** Research prototype / experimental code

## Overview

```text
Reference Lip Sequence
        ↓
     VAE Encoder
        ↓
  Reference Latent
        │
        ├──── Audio Feature
        │          ↓
        └── Temporal Lip Generator
                   ↓
             Latent Residual
                   ↓
          Deformed Lip Latent
                   ↓
              VAE Decoder
                   ↓
          Generated Lip Frames
```

Current implementation:

- 16-frame temporal window
- 96 × 96 lip crops
- 384-D audio features
- frozen VAE encoder / decoder
- temporal audio-conditioned generator
- optional SyncNet-based audio-visual supervision
- optional mouth discriminator

## Research Objective

The main objective is to separate **reference appearance** from **audio-driven mouth motion**.

Instead of generating the lip image from scratch, the generator predicts an audio-conditioned residual in latent space.

The training pipeline investigates:

- target latent reconstruction
- consistency across different reference lip inputs
- matched / mismatched audio constraints
- silence-input deformation suppression
- latent residual regularization
- temporal smoothness
- audio-visual synchronization
- adversarial mouth realism

## Training Stages

### Stage 1 — Latent Reconstruction

Base reconstruction and latent-deformation training.

```bash
python train.py   --cfg configs/train_stage1.yaml   --device cuda:0
```

Main objectives:

- latent reconstruction
- same / different reference consistency
- silence constraint
- residual regularization
- temporal smoothness

### Stage 2 — Audio-Visual Synchronization

Adds SyncNet-based supervision.

```bash
python train.py   --cfg configs/train_stage2.yaml   --device cuda:0   --ckpt <stage1_checkpoint>
```

InfoNCE and stronger sync-loss variants are also included under `configs/`.

### Stage 3 — Mouth GAN

Adds an audio-conditioned mouth discriminator and adversarial training.

```bash
python train.py   --cfg configs/train_stage3.yaml   --device cuda:0   --ckpt <stage2_checkpoint>
```

## Repository Structure

```text
ADLip/
├── configs/                 # Experiment configurations
├── data/                    # Dataset / preprocessing code
├── models/
│   ├── generator.py         # Temporal lip generator
│   ├── discriminator.py     # Mouth discriminator
│   ├── latentsync.py        # Audio-visual synchronization network
│   └── vae_wrapper.py       # Frozen VAE interface
├── scripts/                 # Experiment helper scripts
├── utils/
│   ├── lip_utils.py
│   ├── syncnet_loader.py
│   └── visualizer.py
├── losses.py
└── train.py
```

## Training

All experiment settings are controlled by YAML files under `configs/`.

```bash
python train.py --cfg <config_path> --device cuda:0
```

Resume training:

```bash
python train.py   --cfg <config_path>   --device cuda:0   --ckpt <checkpoint_path>   --out_dir <existing_result_directory>
```

Training outputs include checkpoints, logs, sample images, and TensorBoard records.

```text
results/
└── <experiment>/
    ├── best.pt
    ├── last.pt
    ├── config.yaml
    ├── train.log
    ├── samples/
    └── tb/
```

## Experimental Configurations

The repository includes multiple experimental settings for:

- Stage 1 reconstruction
- SyncNet supervision
- InfoNCE-based synchronization
- strong / weak synchronization weights
- adversarial training
- reference-frame ablations

These configurations document the research progression rather than a single finalized model.

## Notes

This repository contains experimental research code. Dataset paths, pretrained checkpoints, and several environment-specific paths may need to be updated before training.

Large datasets and pretrained checkpoints are not included.

## Tech Stack

`Python` · `PyTorch` · `Computer Vision` · `Audio-Visual Learning` · `VAE` · `SyncNet` · `GAN`
