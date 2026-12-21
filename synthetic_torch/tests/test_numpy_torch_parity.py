
"""Check NumPy and PyTorch fusion algorithm parity."""

import unittest

import numpy as np
import torch

from src.fusion import (
    single_agent,
    full_sharing,
    confidence_topk,
)
from src.metrics import (
    mse_to_ground_truth,
    communication_ratio,
)


# --------------------------------------------------
# NumPy reference implementation
# These functions reproduce the original NumPy rules.
# --------------------------------------------------

def numpy_single_agent(agent_a):
    return agent_a


def numpy_full_sharing(agent_a, agent_b):
    if agent_a.shape != agent_b.shape:
        raise ValueError("Shape mismatch.")

    return 0.5 * agent_a + 0.5 * agent_b


def numpy_topk_mask(confidence, keep_ratio):
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("Invalid keep_ratio.")

    n = confidence.size
    k = max(1, min(n, int(round(n * keep_ratio))))

    flat = confidence.ravel()
    indices = np.argpartition(flat, n - k)[n - k:]

    mask = np.zeros(n, dtype=bool)
    mask[indices] = True

    return mask.reshape(confidence.shape)


def numpy_confidence_topk(agent_a, agent_b, keep_ratio):
    mask = numpy_topk_mask(np.abs(agent_b), keep_ratio)

    selective = agent_a.copy()
    selective[mask] = (
        0.5 * agent_a[mask] + 0.5 * agent_b[mask]
    )

    return selective, mask


def numpy_mse(prediction, ground_truth):
    return float(np.mean((prediction - ground_truth) ** 2))


def numpy_communication_ratio(mask):
    return float(mask.mean())


# --------------------------------------------------
# Test cases
# --------------------------------------------------

class TestNumpyTorchParity(unittest.TestCase):

    def setUp(self):
        """
        Create fixed inputs shared by NumPy and PyTorch.

        Agent B uses distinct absolute values, avoiding
        ambiguous Top-K selections caused by tied values.
        """

        self.ground_truth = np.array(
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
                [0.9, 1.0, 0.8, 0.6],
                [0.4, 0.3, 0.2, 0.1],
            ],
            dtype=np.float32,
        )

        self.agent_a = np.array(
            [
                [0.2, 0.1, 0.4, 0.3],
                [0.6, 0.5, 0.8, 0.7],
                [0.7, 0.9, 0.6, 0.5],
                [0.3, 0.2, 0.1, 0.4],
            ],
            dtype=np.float32,
        )

        # All absolute values are distinct.
        self.agent_b = np.arange(
            1, 17, dtype=np.float32
        ).reshape(4, 4) / 20.0

        # Convert the exact same arrays to PyTorch.
        self.torch_truth = torch.from_numpy(
            self.ground_truth.copy()
        )

        self.torch_a = torch.from_numpy(
            self.agent_a.copy()
        )

        self.torch_b = torch.from_numpy(
            self.agent_b.copy()
        )

    def test_single_agent_parity(self):
        np_result = numpy_single_agent(self.agent_a)
        torch_result = single_agent(self.torch_a)

        np.testing.assert_allclose(
            torch_result.numpy(),
            np_result,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_full_sharing_parity(self):
        np_result = numpy_full_sharing(
            self.agent_a,
            self.agent_b,
        )

        torch_result = full_sharing(
            self.torch_a,
            self.torch_b,
        )

        np.testing.assert_allclose(
            torch_result.numpy(),
            np_result,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_topk_mask_parity(self):
        """Compare selected locations at several keep ratios."""

        for keep_ratio in [0.1, 0.3, 0.5, 0.8, 1.0]:

            np_result = numpy_topk_mask(
                np.abs(self.agent_b),
                keep_ratio,
            )

            _, torch_mask = confidence_topk(
                self.torch_a,
                self.torch_b,
                keep_ratio,
            )

            np.testing.assert_array_equal(
                torch_mask.numpy(),
                np_result,
                err_msg=f"Mask mismatch at keep_ratio={keep_ratio}",
            )

    def test_selective_fusion_parity(self):
        """Compare fused feature maps at several keep ratios."""

        for keep_ratio in [0.1, 0.3, 0.5, 0.8, 1.0]:

            np_result, np_mask = numpy_confidence_topk(
                self.agent_a,
                self.agent_b,
                keep_ratio,
            )

            torch_result, torch_mask = confidence_topk(
                self.torch_a,
                self.torch_b,
                keep_ratio,
            )

            np.testing.assert_array_equal(
                torch_mask.numpy(),
                np_mask,
            )

            np.testing.assert_allclose(
                torch_result.numpy(),
                np_result,
                rtol=1e-6,
                atol=1e-6,
            )

    def test_mse_parity(self):
        """Compare MSE calculated by NumPy and PyTorch."""

        np_prediction, _ = numpy_confidence_topk(
            self.agent_a,
            self.agent_b,
            0.3,
        )

        torch_prediction, _ = confidence_topk(
            self.torch_a,
            self.torch_b,
            0.3,
        )

        np_mse = numpy_mse(
            np_prediction,
            self.ground_truth,
        )

        torch_mse = mse_to_ground_truth(
            torch_prediction,
            self.torch_truth,
        )

        self.assertAlmostEqual(
            torch_mse,
            np_mse,
            places=6,
        )

    def test_communication_ratio_parity(self):
        """Compare actual communication ratios."""

        for keep_ratio in [0.1, 0.3, 0.5, 0.8]:

            np_mask = numpy_topk_mask(
                np.abs(self.agent_b),
                keep_ratio,
            )

            _, torch_mask = confidence_topk(
                self.torch_a,
                self.torch_b,
                keep_ratio,
            )

            np_ratio = numpy_communication_ratio(np_mask)
            torch_ratio = communication_ratio(torch_mask)

            self.assertAlmostEqual(
                torch_ratio,
                np_ratio,
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
