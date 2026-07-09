import numpy as np

from cmc_inverse.eeg.leadfield_ops import (
    apply_common_average_reference,
    frobenius_scale_factor,
    noise_std_from_snr,
    scale_to_frobenius_norm,
    scale_to_frobenius_value,
)


def test_apply_common_average_reference_zeroes_channel_mean() -> None:
    lead_field = np.array(
        [[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]],
        dtype=np.float64,
    )

    out = apply_common_average_reference(lead_field)

    np.testing.assert_allclose(out.mean(axis=0), np.zeros(2), atol=1e-15)
    assert out.shape == lead_field.shape


def test_frobenius_scale_factor_matches_target_norm() -> None:
    source = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    target = np.ones((4, 3), dtype=np.float64)

    scale = frobenius_scale_factor(source, target)
    out = scale_to_frobenius_norm(source, target)

    assert np.isclose(scale, np.linalg.norm(target) / 5.0)
    assert np.isclose(np.linalg.norm(out), np.linalg.norm(target))
    np.testing.assert_allclose(out / scale, source)


def test_scale_to_frobenius_value_matches_scalar_target() -> None:
    source = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float64)

    out = scale_to_frobenius_value(source, target_norm=10.0)

    assert np.isclose(np.linalg.norm(out), 10.0)
    np.testing.assert_allclose(out / 2.0, source)


def test_noise_std_from_snr_uses_dimensionless_ratio() -> None:
    assert np.isclose(noise_std_from_snr(signal_std=2.0, snr=4.0), 0.5)
