import torch

from cmc_inverse.evaluation.fisher_information import observable_signal_std


def test_observable_signal_std_is_positive_for_nonconstant_signal() -> None:
    eeg = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]],
        dtype=torch.float64,
    )

    value = observable_signal_std(eeg, observable="time", band=None, fs=1000.0)

    assert value > 0.0
