"""Use the same source rows and trait units as the project's pure 5B baseline."""

import torch
from torch import Tensor

from retrain_peng_5b_aligned_encoder import (
    load_source_domains,
    normalize_traits_torch,
    verify_reference_split,
)


def load_comparison_data():
    """Return train, validation, unlabelled and the checked Exp31A row registry."""
    train, validation, unlabelled, registry = load_source_domains()
    verify_reference_split(registry)
    return train, validation, unlabelled, registry


def project_to_5b(normalized_traits: Tensor) -> Tensor:
    """Convert Exp31A's eight normalized coordinates to six physical 5B traits."""
    if normalized_traits.ndim != 2 or normalized_traits.shape[1] != 8:
        raise ValueError("Expected [batch, 8] normalized Exp31A traits")
    traits = normalize_traits_torch(normalized_traits, fitting=False)
    # [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [N, Cab, Car, Brown, Cw, Cm].
    # Prot and CBC have different normalization ranges. Add their physical masses.
    dry_matter = traits[:, 6:7] + traits[:, 7:8]
    return torch.cat((traits[:, :3], traits[:, 4:6], dry_matter), dim=1)
