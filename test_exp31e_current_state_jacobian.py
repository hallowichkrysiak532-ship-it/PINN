import numpy as np
import torch

from exp31e_current_state_jacobian import (
    Exp31EConfig,
    Exp31ECurrentStateJacobian,
)


class SmoothDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        wavelength = torch.linspace(0.2, 1.2, 2001)
        basis = torch.stack([(index + 1) * wavelength ** (1 + index % 3) for index in range(8)])
        self.register_buffer("basis", basis)

    def forward(self, theta):
        spectrum = (theta.square().unsqueeze(2) * self.basis.unsqueeze(0)).sum(dim=1)
        return spectrum.unsqueeze(1)


def protocol_shell():
    protocol = object.__new__(Exp31ECurrentStateJacobian)
    protocol.config = Exp31EConfig(
        seeds=(11,),
        encoder_batch_size=4,
        decoder_batch_size=32,
        source_reference_per_domain=2,
        source_validation_per_domain=2,
        target_max_per_domain=2,
        state_shuffle_repeats=2,
        bootstrap_repeats=10,
    )
    protocol.device = torch.device("cpu")
    return protocol


def test_finite_difference_matches_smooth_decoder_at_interior_and_boundary():
    protocol = protocol_shell()
    decoder = SmoothDecoder().eval()
    states = np.asarray([
        [0.4, 0.5, 0.6, 0.7, 0.3, 0.2, 0.8, 0.9],
        [0.0, 1.0, 0.02, 0.98, 0.5, 0.4, 0.6, 0.1],
    ], dtype=np.float32)
    jacobian = protocol._jacobian(decoder, states, 0.01)
    basis = decoder.basis.detach().numpy()
    expected = np.stack([
        np.stack([2.0 * state[index] * basis[index] for index in range(8)], axis=1)
        for state in states
    ])
    np.testing.assert_allclose(jacobian, expected, rtol=2e-3, atol=2e-3)


def test_tangent_normal_decomposition_recovers_constructed_components():
    protocol = protocol_shell()
    rng = np.random.default_rng(7)
    jacobian = rng.normal(size=(2001, 8)).astype(np.float32)
    coefficient = rng.normal(size=8).astype(np.float32)
    tangent = jacobian @ coefficient
    q, _ = np.linalg.qr(jacobian)
    nuisance = rng.normal(size=2001)
    nuisance = nuisance - q @ (q.T @ nuisance)
    residual = tangent + nuisance.astype(np.float32)
    result = protocol._decomposition(
        jacobian, residual, np.ones(2001, dtype=np.float32)
    )
    np.testing.assert_allclose(result["tangent"], tangent, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(result["normal"], nuisance, rtol=2e-4, atol=2e-4)
    assert result["rank"] == 8
    assert 0.0 < result["tangent_fraction"] < 1.0


def test_same_basis_has_zero_principal_angle():
    protocol = protocol_shell()
    rng = np.random.default_rng(9)
    q, _ = np.linalg.qr(rng.normal(size=(2001, 6)))
    assert protocol._principal_angle(q, q) < 0.01
