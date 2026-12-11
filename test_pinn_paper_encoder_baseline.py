from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from pinn_paper_encoder_baseline import (
    REFERENCE_CELL_SHA256,
    REFERENCE_ENCODER_SOURCE_SHA256,
    REFERENCE_NOTEBOOK,
    Peng2025PROAdaptedEncoder,
    parameter_count,
)


def test_registered_notebook_source_hashes() -> None:
    notebook = json.loads(Path(REFERENCE_NOTEBOOK).read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][12]["source"])
    encoder_source = source[source.index("class Encoder") :]
    assert hashlib.sha256(source.encode()).hexdigest() == REFERENCE_CELL_SHA256
    assert (
        hashlib.sha256(encoder_source.encode()).hexdigest()
        == REFERENCE_ENCODER_SOURCE_SHA256
    )


def test_registered_shape_parameter_count_and_range() -> None:
    torch.manual_seed(7)
    model = Peng2025PROAdaptedEncoder()
    value = torch.rand(2, 1, 2001)
    output = model(value)
    assert output.shape == (2, 8)
    assert bool(torch.all((output >= 0.0) & (output <= 1.0)))
    assert parameter_count(model) == 32_048_096


def test_project_shape_matches_paper_shape_exactly() -> None:
    torch.manual_seed(13)
    model = Peng2025PROAdaptedEncoder(input_size=17, hidden_size=17)
    value = torch.rand(3, 17)
    direct = model(value)
    wrapped = model(value[:, None, :])
    assert torch.equal(direct, wrapped)


def test_deterministic_audit_adapter() -> None:
    torch.manual_seed(19)
    model = Peng2025PROAdaptedEncoder(input_size=17, hidden_size=17)
    value = torch.rand(4, 1, 17)
    mu, logvar, kl = model(value, return_kl=True)
    assert torch.equal(mu, model(value))
    assert torch.count_nonzero(logvar) == 0
    assert float(kl) == 0.0


if __name__ == "__main__":
    test_registered_notebook_source_hashes()
    test_registered_shape_parameter_count_and_range()
    test_project_shape_matches_paper_shape_exactly()
    test_deterministic_audit_adapter()
    print("4 direct tests passed")
