"""Project PROSPECT-PRO adaptation of the Peng et al. (2025) encoder.

The computational core follows cell 13 of ``SI_code_PINN.ipynb``: eight
independent full-spectrum sigmoid gates, one scalar output per gate, and a
final sigmoid gate across the eight outputs. The adapter accepts either
``[batch, 2001]`` or the project's ``[batch, 1, 2001]`` spectra.

The paper encoder is deterministic. ``return_kl=True`` is supported only to
make frozen audit code reusable; it returns zero log-variance and zero KL.
No V12d-only band-prior or residual-input path is implemented.
"""

from __future__ import annotations

import torch
from torch import nn


REFERENCE_NOTEBOOK = "SI_code_PINN.ipynb"
REFERENCE_CELL_NUMBER = 13
REFERENCE_CELL_SHA256 = "b93c3456e20100b5beceef4ac6215732ae1b59aa69d931e49b6859c743aad724"
REFERENCE_ENCODER_SOURCE_SHA256 = (
    "95e144533d0712cbb7b73e705f2577ad7f5fcc68dc2c4db63d67ed028e95d560"
)


class Peng2025PROAdaptedEncoder(nn.Module):
    """Eight-trait PRO adaptation with the current audit API wrapper."""

    def __init__(
        self,
        input_size: int = 2001,
        hidden_size: int = 2001,
        output_size: int = 1,
        heads: int = 8,
    ) -> None:
        super().__init__()
        if output_size != 1:
            raise ValueError("The registered paper baseline requires output_size=1.")
        if heads != 8:
            raise ValueError("The registered paper baseline requires heads=8.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.heads = int(heads)
        self.flatten = nn.Flatten()
        self.attention_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.input_size, self.hidden_size, bias=False),
                    nn.Sigmoid(),
                )
                for _ in range(self.heads)
            ]
        )
        self.end_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_size, self.output_size),
                    nn.Sigmoid(),
                )
                for _ in range(self.heads)
            ]
        )
        self.final_layer = nn.Sequential(
            nn.Linear(self.heads, self.heads),
            nn.Sigmoid(),
        )

    def _paper_forward(self, spectra: torch.Tensor) -> torch.Tensor:
        outputs = []
        for index in range(self.heads):
            attention_weights = self.attention_layers[index](spectra)
            weighted_spectra = torch.multiply(attention_weights, spectra)
            outputs.append(self.end_layers[index](weighted_spectra))
        concatenated = self.flatten(torch.cat(outputs, dim=1))
        final_attention_weights = self.final_layer(concatenated)
        return torch.multiply(final_attention_weights, concatenated)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_kl: bool = False,
        return_aux: bool = False,
        return_band_prior_loss: bool = False,
        r_residual: torch.Tensor | None = None,
    ):
        if return_band_prior_loss:
            raise ValueError("The paper encoder has no physical band-prior loss.")
        if r_residual is not None:
            raise ValueError("The paper encoder has no residual-input path.")
        if x.ndim == 3 and x.shape[1] == 1:
            spectra = x[:, 0]
        elif x.ndim == 2:
            spectra = x
        else:
            raise ValueError(f"Expected [B,2001] or [B,1,2001], received {tuple(x.shape)}")
        if spectra.shape[1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} wavelengths, received {spectra.shape[1]}"
            )
        mu = self._paper_forward(spectra)
        if return_aux:
            return {"traits": mu, "mu": mu}
        if return_kl:
            logvar = torch.zeros_like(mu)
            kl = mu.sum() * 0.0
            return mu, logvar, kl
        return mu


def parameter_count(model: nn.Module) -> int:
    """Return the number of trainable parameters for protocol reporting."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


# Compatibility with the initial protocol draft. New code should use the
# explicit PRO-adapted name above.
Peng2025PINNEncoder = Peng2025PROAdaptedEncoder
