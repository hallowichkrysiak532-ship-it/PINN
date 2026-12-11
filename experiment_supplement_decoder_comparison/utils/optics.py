"""Optical stages and CNN layers shared by Sun's three SI_code_PINN variants."""

import torch
from torch import Tensor, nn
from torchrtm.leaf.fresnel import tav
from torchrtm.leaf.prospect import plate_torch
from torchrtm.utils import exp1

from retrain_peng_5b_aligned_encoder import Decoder as Reference5BDecoder

from .data import project_to_5b


class SpectralCNN(nn.Sequential):
    """Use Tensor Cores on request, then return reflectance computations to FP32."""

    use_cuda_amp = False

    def forward(self, inputs: Tensor) -> Tensor:
        if self.use_cuda_amp and inputs.is_cuda:
            with torch.autocast("cuda", dtype=torch.float16):
                return super().forward(inputs).float()
        return super().forward(inputs)


def spectral_cnn(input_channels: int) -> nn.Sequential:
    """Keep the notebook's layer indices so saved CNN weights load strictly."""
    return SpectralCNN(
        nn.ReplicationPad1d(1),
        nn.ConvTranspose1d(input_channels, 12, kernel_size=3, stride=2),
        nn.ReLU(),
        nn.ConvTranspose1d(12, 16, kernel_size=5, stride=3),
        nn.ReLU(),
        nn.Conv1d(16, 8, kernel_size=5, stride=3),
        nn.ReLU(),
        nn.Conv1d(8, 1, kernel_size=3, stride=2),
        nn.Sigmoid(),
    )


def internal_transmittance(depth: Tensor) -> Tensor:
    """Single-layer transmittance, with the notebook's detached E1 term."""
    # At k=0 the limit of k² E1(k) is zero. Avoid evaluating E1(0).
    argument = torch.where(depth == 0, 1.0, depth.detach())
    return (1 - depth) * torch.exp(-depth) + depth.square() * exp1(argument)


class Sun5BDecoder(nn.Module):
    """Decode eight normalized project traits or six physical PROSPECT-5B traits."""

    def __init__(self, ratio_w: float = 0.5) -> None:
        super().__init__()
        self.ratio_w = nn.Parameter(torch.tensor(float(ratio_w), dtype=torch.float32))
        reference = Reference5BDecoder()
        self.output_size = reference.output_size
        refractive = reference.refractive_n[:self.output_size]
        t12 = tav(reference.alpha_angle, refractive)
        t90 = tav(90, refractive)
        t21 = t90 / refractive.square()
        xp = t12 / t90
        yp = xp * (t90 - 1) + 1 - t12
        # Fixed optics follow .to(device) and are reconstructed from the same
        # coefficient table as the baseline when loading a notebook checkpoint.
        self.register_buffer(
            "absorption", reference.absorption[:self.output_size], persistent=False
        )
        self.register_buffer(
            "interfaces", torch.stack((1 - t12, t12, t21, 1 - t21, xp, yp)), persistent=False
        )

    def forward(self, normalized_traits: Tensor, *, mixed_only: bool = False):
        """Return both reflectances [batch, 1, 2001], or only the mixture if requested."""
        return self.forward_physical(project_to_5b(normalized_traits), mixed_only=mixed_only)

    def forward_physical(self, traits: Tensor, *, mixed_only: bool = False):
        """Accept [N, Cab, Car, Brown, Cw, Cm] in native PROSPECT-5B units."""
        if traits.ndim != 2 or traits.shape[1] != 6:
            raise ValueError("Expected [batch, 6] physical PROSPECT-5B traits")
        layers = traits[:, 0]
        depth = (traits[:, 1:] / layers[:, None]) @ self.absorption.T
        return self._decode(depth, layers, mixed_only=mixed_only)

    def _decode(self, depth: Tensor, layers: Tensor, *, mixed_only: bool):
        raise NotImplementedError

    def mix(self, physical: Tensor, learned: Tensor) -> Tensor:
        return self.ratio_w * physical + (1 - self.ratio_w) * learned

    def plate_reflectance(self, transmission: Tensor, layers: Tensor) -> Tensor:
        r12, t12, t21, r21, xp, yp = self.interfaces.unbind()
        # The regular plate equation is singular at unit transmission. Use the
        # conservative stack limit at machine precision, including N=1.
        lossless = (1 - transmission).abs() < torch.finfo(transmission.dtype).eps
        regular = torch.where(lossless, 0.5, transmission)
        rho = plate_torch(regular, r12, t12, t21, r21, xp, yp, layers, print_both=False)
        top_transmission = t12 * t21 / (1 - r21.square())
        diffuse_reflection = 1 - top_transmission / xp
        lossless_rho = 1 - top_transmission / (1 + (layers[:, None] - 1) * diffuse_reflection)
        return torch.where(lossless, lossless_rho, rho).unsqueeze(1)

    def plate_features(self, spectral_input: Tensor, layers: Tensor) -> Tensor:
        """Stack spectral input, r12, t12, t21, r21, xp, yp and N in notebook order."""
        batch, bands = spectral_input.shape
        return torch.cat(
            (
                spectral_input[:, None, :],
                self.interfaces.expand(batch, -1, -1),
                layers[:, None, None].expand(-1, 1, bands),
            ),
            dim=1,
        )

    def mix_plate_output(
        self, transmission: Tensor, layers: Tensor, replacement: Tensor
    ) -> tuple[Tensor, Tensor]:
        # Plate and Both stop the physical branch's trait gradients in the SI.
        physical = self.plate_reflectance(transmission.detach(), layers.detach())
        return self.mix(physical, replacement), replacement
