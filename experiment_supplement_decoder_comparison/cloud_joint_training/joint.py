"""Joint Sun training losses, matched sampling and source-domain validation."""

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiment_supplement_decoder_comparison import SunBothDecoder, SunPlateDecoder, SunTranDecoder
from experiment_supplement_decoder_comparison.utils import Peng2025PROAdaptedEncoder, load_comparison_data
from experiment_supplement_decoder_comparison.utils.optics import SpectralCNN
from retrain_peng_5b_aligned_encoder import EXPECTED_SPLIT_SHA256, PINN_ROOT, TRAITS, sha256_file, tensor_sha256

ROOT = Path(__file__).resolve().parent
MODELS = {"Sun_Tran": SunTranDecoder, "Sun_Plate": SunPlateDecoder, "Sun_Both": SunBothDecoder}
SEEDS = (11, 22, 33, 44, 55)
STEPS = {"formal": 20_000, "smoke": 3}
BATCHES = (20, 32, 20)  # labelled, source-unlabelled and complete trait-to-spectrum pairs
ENCODER_LR = 1e-4
DECODER_LR = 1e-5
CYCLE_WEIGHT = 0.1
LOSS_NAMES = ("traits", "labelled_spectra", "unlabelled_spectra", "cycle", "paired_mixed", "paired_replacement")


class SourceData:
    def __init__(self, device):
        train, validation, unlabelled, registry = load_comparison_data()
        reference = json.loads((ROOT / "reference_5b_protocol.json").read_text(encoding="utf-8"))
        assert reference["source_split"]["registry_sha256"] == EXPECTED_SPLIT_SHA256
        if sha256_file(PINN_ROOT / "CoefMat.csv") != reference["decoder_state_bridge"]["coefficient_sha256"]:
            raise ValueError("5B optical coefficient hash differs from the reference run")
        for kind, groups in (("train_domains", train), ("validation_domains", validation)):
            for name, (x, y) in groups.items():
                ref = reference[kind][name]
                if (tensor_sha256(x), tensor_sha256(y)) != (ref["spectra_sha256"], ref["traits_sha256"]):
                    raise ValueError(f"Source tensor mismatch in {kind}/{name}")
        self.registry = registry
        self.names = tuple(train)
        self.unlabelled = tuple(self.names.index(name) for name in unlabelled)
        self.counts = np.asarray([len(train[name][0]) for name in self.names])
        self.offsets = np.cumsum(self.counts) - self.counts
        self.x = torch.cat([train[name][0] for name in self.names]).to(device)
        y = torch.cat([train[name][1] for name in self.names])
        self.valid = torch.isfinite(y).to(device)
        self.complete = torch.where(torch.isfinite(y[:, [0, 1, 2, 4, 5, 6, 7]]).all(dim=1))[0].numpy()
        if len(self.complete) != 419:
            raise ValueError("Expected 419 complete physical 5B training states")
        self.y = torch.nan_to_num(y).to(device)
        self.validation = {name: (x.to(device), y.to(device)) for name, (x, y) in validation.items()}

    def schedule(self, seed, steps):
        # Draw whole batches once. Splitting a batch for VRAM never resamples it.
        rng = np.random.default_rng(seed)
        device = self.x.device
        def domain_rows(domain_ids, size):
            domain = rng.choice(domain_ids, size=(steps, size))
            rows = self.offsets[domain] + rng.integers(self.counts[domain])
            return torch.as_tensor(rows, device=device)

        labelled = domain_rows(np.arange(len(self.names)), BATCHES[0])
        unlabelled = domain_rows(self.unlabelled, BATCHES[1])
        paired = rng.choice(self.complete, size=(steps, BATCHES[2]))
        return labelled, unlabelled, torch.as_tensor(paired, device=device)


class JointModel:
    def __init__(self, variant, seed, device):
        self.device = device
        self.amp = device.type == "cuda"
        torch.manual_seed(seed)
        # Construct the encoder first so all variants share its initial weights for this seed.
        self.encoder = Peng2025PROAdaptedEncoder().to(device)
        self.decoder = MODELS[variant]().to(device)
        for module in self.decoder.modules():
            if isinstance(module, SpectralCNN):
                module.use_cuda_amp = self.amp
        groups = [{"params": self.encoder.parameters(), "lr": ENCODER_LR},
                  {"params": self.decoder.parameters(), "lr": DECODER_LR}]
        self.optimizer = torch.optim.AdamW(groups, weight_decay=1e-4, fused=self.amp)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp, init_scale=256)
        self.parameters = list(self.encoder.parameters()) + list(self.decoder.parameters())

    def encode(self, x):
        context = torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()
        with context:
            return self.encoder(x).float()

    def model_state(self):
        return {"encoder_state_dict": self.encoder.state_dict(), "decoder_state_dict": self.decoder.state_dict()}

    def load_models(self, state):
        self.encoder.load_state_dict(state["encoder_state_dict"], strict=True)
        self.decoder.load_state_dict(state["decoder_state_dict"], strict=True)

    def step(self, data, indices, micro):
        labelled, unlabelled, paired = indices
        self.encoder.train()
        self.decoder.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(len(LOSS_NAMES), device=self.device)
        bands = data.x.shape[-1]
        observed_labels = data.valid[labelled].sum().clamp_min(1)
        for rows in labelled.split(micro):
            x, y = data.x[rows], data.y[rows]
            theta = self.encode(x)
            mixed = self.decoder(theta, mixed_only=True)
            trait_loss = ((theta - y).square() * data.valid[rows]).sum() / observed_labels
            spectra_loss = F.mse_loss(mixed, x, reduction="sum") / (len(labelled) * bands)
            self.scaler.scale(trait_loss + spectra_loss).backward()
            totals[:2] += torch.stack((trait_loss, spectra_loss)).detach()

        for rows in unlabelled.split(micro):
            x = data.x[rows]
            theta = self.encode(x)
            mixed = self.decoder(theta, mixed_only=True)
            spectra_loss = F.mse_loss(mixed, x, reduction="sum") / (len(unlabelled) * bands)
            cycle = F.mse_loss(self.encode(mixed), theta, reduction="sum") / (len(unlabelled) * theta.shape[1])
            self.scaler.scale(spectra_loss + CYCLE_WEIGHT * cycle).backward()
            totals[2:4] += torch.stack((spectra_loss, cycle)).detach()

        for rows in paired.split(micro):
            x = data.x[rows]
            mixed, replacement = self.decoder(data.y[rows])
            divisor = len(paired) * bands
            mixed_loss = F.mse_loss(mixed, x, reduction="sum") / divisor
            replacement_loss = F.mse_loss(replacement, x, reduction="sum") / divisor
            self.scaler.scale(mixed_loss + replacement_loss).backward()
            totals[4:] += torch.stack((mixed_loss, replacement_loss)).detach()

        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, 1.0)
        # An AMP overflow retries exactly the same sampled update with a smaller scale.
        if not bool(torch.isfinite(norm) & torch.isfinite(totals).all()):
            if self.amp and bool(torch.isfinite(totals).all()):
                self.scaler.update(new_scale=self.scaler.get_scale() / 2)
                return None
            raise FloatingPointError("Non-finite joint training loss or FP32 gradient")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        with torch.no_grad():
            self.decoder.ratio_w.clamp_(0, 1)
        return totals

    def update(self, data, indices, micro):
        for _ in range(8):
            losses = self.step(data, indices, micro)
            if losses is not None:
                return losses
        raise FloatingPointError("Joint update remained non-finite after AMP scale retries")

    @torch.inference_mode()
    def evaluate(self, data, micro, *, smoke=False):
        self.encoder.eval()
        self.decoder.eval()
        rows = []
        for domain, (x, y) in data.validation.items():
            if smoke:
                x, y = x[:8], y[:8]
            predicted = []
            spectral_sse = torch.zeros(2, device=self.device, dtype=torch.float64)
            for batch in x.split(micro):
                theta = self.encode(batch)
                mixed, replacement = self.decoder(theta)
                predicted.append(theta)
                spectral_sse += torch.stack([F.mse_loss(out, batch, reduction="sum") for out in (mixed, replacement)])
            prediction = torch.cat(predicted)
            if not bool(torch.isfinite(prediction).all() & torch.isfinite(spectral_sse).all()):
                raise FloatingPointError(f"Non-finite validation predictions on {domain}")
            mixed_mse, replacement_mse = (spectral_sse / x.numel()).tolist()
            valid = torch.isfinite(y)
            squared = (prediction - torch.nan_to_num(y)).square() * valid
            counts = valid.sum(0)
            errors = (squared.sum(0) / counts.clamp_min(1)).tolist()
            for j, count in enumerate(counts.tolist()):
                if count:
                    rows.append(dict(domain=domain, trait=TRAITS[j], n=count, mse=errors[j],
                                     mixed_mse=mixed_mse, replacement_mse=replacement_mse))
        table = pd.DataFrame(rows)
        primary = table.loc[table.trait.isin(("Cab", "Car", "Cw")), "mse"].mean()
        by_domain = table.drop_duplicates("domain")
        return float(primary), float(by_domain.mixed_mse.mean()), float(by_domain.replacement_mse.mean()), rows
