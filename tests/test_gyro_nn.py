import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.vio import so3  # noqa: E402
from src.vio.gyro_nn import (  # noqa: E402
    GyroCorrector, increments, integrate_gyro, orientation_loss, so3_exp, so3_log,
)


def test_torch_so3_matches_numpy():
    rng = np.random.default_rng(0)
    phis = rng.normal(0, 1.0, (50, 3))
    phis[0] = 1e-9
    R_t = so3_exp(torch.tensor(phis))
    for p, R in zip(phis, R_t.numpy()):
        np.testing.assert_allclose(R, so3.exp(p), atol=1e-10)
    np.testing.assert_allclose(so3_log(R_t).numpy()[1:], phis[1:], atol=1e-6)


def test_pairwise_increments_equal_sequential_products():
    rng = np.random.default_rng(1)
    R = so3_exp(torch.tensor(rng.normal(0, 0.1, (64, 3))))
    inc = increments(R[None], 5)
    expected = np.eye(3)
    for k in range(32):
        expected = expected @ R[k].numpy()
    np.testing.assert_allclose(inc[4][0, 0].numpy(), expected, atol=1e-10)
    assert inc[3].shape[1] == 4  # 64 / 16


def test_loss_is_zero_for_perfect_gyro_and_positive_with_bias():
    dt = 0.005
    rng = np.random.default_rng(2)
    w = rng.normal(0, 0.5, (600, 3))
    R = integrate_gyro(np.eye(3), w, np.full(600, dt))
    Rt = torch.tensor(R, dtype=torch.float64)[None]
    dtt = torch.full((1, 600), dt, dtype=torch.float64)
    zero = orientation_loss(torch.tensor(w)[None], Rt, dtt, start=0)
    biased = orientation_loss(torch.tensor(w + 0.05)[None], Rt, dtt, start=0)
    assert zero.item() < 1e-8
    assert biased.item() > 1e-3


def test_model_is_causal_and_identity_at_init():
    m = GyroCorrector().eval()
    x = torch.randn(1, 800, 6)
    y1 = m(x)
    torch.testing.assert_close(y1, x[..., :3])  # zero-initialised head and C
    torch.nn.init.normal_(m.head.weight, std=0.1)
    x2 = x.clone()
    x2[:, 500:] += 10.0  # change the future only
    torch.testing.assert_close(m(x)[:, :500], m(x2)[:, :500])
