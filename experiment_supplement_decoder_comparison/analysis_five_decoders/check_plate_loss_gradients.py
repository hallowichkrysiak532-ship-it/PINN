"""Compare encoder gradients at the five frozen Sun_Plate checkpoints on source training rows."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parent / "cloud_joint_training"
sys.path.insert(0, str(CLOUD))

from joint import MODELS, SEEDS, Peng2025PROAdaptedEncoder, SourceData, sha256_file

SAMPLING_SEED = 20261129
BATCHES = 12


def compare_batch(encoder, decoder, data, labelled, unlabelled):
    x = data.x[labelled]
    state = encoder(x)
    mask = data.valid[labelled]
    traits = ((state - data.y[labelled]).square() * mask).sum() / mask.sum()
    labelled_mse = F.mse_loss(decoder(state, mixed_only=True), x)
    x_u = data.x[unlabelled]
    unlabelled_mse = F.mse_loss(decoder(encoder(x_u), mixed_only=True), x_u)

    # Both paired losses use registered traits, so neither contributes to the encoder gradient.
    # The separate cycle-consistency objective is outside the two spectral reconstruction losses.
    parameters = tuple(encoder.parameters())
    g_trait = torch.autograd.grad(traits, parameters, retain_graph=True)
    g_spectra = torch.autograd.grad(labelled_mse + unlabelled_mse, parameters)
    trait_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in g_trait]).double())
    spectral_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in g_spectra]).double())
    product = torch.stack([torch.dot(a.flatten(), b.flatten()) for a, b in zip(g_trait, g_spectra)]).double().sum()
    if min(trait_norm.item(), spectral_norm.item()) <= 0:
        raise ValueError("Undefined gradient direction")
    return dict(trait_loss=traits.item(), labelled_spectral_loss=labelled_mse.item(),
                unlabelled_spectral_loss=unlabelled_mse.item(),
                trait_grad_norm=trait_norm.item(), spectral_grad_norm=spectral_norm.item(),
                norm_ratio=(trait_norm / spectral_norm).item(),
                cosine=(product / (trait_norm * spectral_norm)).item())


def main():
    torch.set_num_threads(4)
    data = SourceData(torch.device("cpu"))
    labelled, unlabelled, _ = data.schedule(SAMPLING_SEED, BATCHES)
    locked = json.loads((HERE / "results" / "loop_manifest.json").read_text(encoding="utf-8"))
    hashes = {r["seed"]: r["file_sha256"] for r in locked["checkpoints"] if r["model"] == "Sun_Plate"}
    rows = []
    for seed in SEEDS:
        path = CLOUD / "runs" / "formal" / "Sun_Plate" / f"seed_{seed}" / "best.pt"
        if sha256_file(path) != hashes[seed]:
            raise ValueError(f"Unexpected Sun_Plate checkpoint for seed {seed}")
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        encoder = Peng2025PROAdaptedEncoder().train()
        decoder = MODELS["Sun_Plate"]().train()
        encoder.load_state_dict(weights["encoder_state_dict"])
        decoder.load_state_dict(weights["decoder_state_dict"])
        decoder.requires_grad_(False)
        for i, (lab, unlab) in enumerate(zip(labelled, unlabelled)):
            rows.append(dict(seed=seed, checkpoint_step=weights["step"], sampling_seed=SAMPLING_SEED,
                             batch=i + 1, **compare_batch(encoder, decoder, data, lab, unlab)))
        print(f"Measured Sun_Plate seed {seed}", flush=True)
    results = pd.DataFrame(rows)
    if not np.isfinite(results.to_numpy()).all() or (results.cosine.abs() > 1.00001).any():
        raise ValueError("Invalid gradient comparison")
    destination = HERE / "results" / "sun_vs_5b" / "plate_encoder_loss_gradients.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination, index=False)


if __name__ == "__main__":
    main()
