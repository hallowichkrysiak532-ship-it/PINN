import numpy as np
from source_signed_residual_distribution import normal_ks_batch, blocks, projection_capture


def test_composite_normal_statistic_is_location_scale_invariant():
    rows=np.random.default_rng(4).normal(size=(30,128))
    np.testing.assert_allclose(normal_ks_batch(rows),normal_ks_batch(rows*7+12),atol=1e-12)


def test_signed_block_projection_retains_shape_not_only_norm():
    rng=np.random.default_rng(9)
    means=rng.normal(size=(12,80))
    x=np.repeat(means,25,axis=1)
    b=blocks(x)
    np.testing.assert_allclose(b,means)
    np.testing.assert_allclose(projection_capture(x,b),(1,1))
    np.testing.assert_allclose(blocks(-x),-b)
    np.testing.assert_allclose(np.linalg.norm(-x,axis=1),np.linalg.norm(x,axis=1))
