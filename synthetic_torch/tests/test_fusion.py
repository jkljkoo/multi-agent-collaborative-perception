
"""Unit tests for the PyTorch synthetic cooperative-perception project."""

from __future__ import annotations

import unittest

import torch

from src.data import gaussian_map, make_agents
from src.fusion import (
    confidence_topk,
    full_sharing,
    fuse_with_mask,
    random_topk,
    single_agent,
    topk_mask,
)
from src.metrics import communication_ratio, mse_to_ground_truth


class TestFusionRules(unittest.TestCase):

    def setUp(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.agent_a = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]],
            dtype=torch.float32,
            device=self.device,
        )

        self.agent_b = torch.tensor(
            [[-9.0, 8.0], [-7.0, 6.0]],
            dtype=torch.float32,
            device=self.device,
        )

    def test_single_agent_returns_local_view(self) -> None:
        result = single_agent(self.agent_a)

        torch.testing.assert_close(result, self.agent_a)

    def test_full_sharing_is_elementwise_average(self) -> None:
        result = full_sharing(self.agent_a, self.agent_b)

        expected = torch.tensor(
            [[-4.0, 5.0], [-2.0, 5.0]],
            dtype=torch.float32,
            device=self.device,
        )

        torch.testing.assert_close(result, expected)

    def test_topk_mask_uses_largest_absolute_activations(self) -> None:
        mask = topk_mask(
            torch.abs(self.agent_b),
            keep_ratio=0.5,
        )

        expected = torch.tensor(
            [[True, True], [False, False]],
            dtype=torch.bool,
            device=self.device,
        )

        torch.testing.assert_close(mask, expected)
        self.assertEqual(int(mask.sum().item()), 2)

    def test_selective_fusion_changes_only_transmitted_locations(self) -> None:
        selective, mask = confidence_topk(
            self.agent_a,
            self.agent_b,
            keep_ratio=0.5,
        )

        expected = torch.tensor(
            [[-4.0, 5.0], [3.0, 4.0]],
            dtype=torch.float32,
            device=self.device,
        )

        torch.testing.assert_close(selective, expected)
        self.assertEqual(communication_ratio(mask), 0.5)

    def test_mse_matches_expected_value(self) -> None:
        truth = torch.zeros(
            (2, 2),
            dtype=torch.float32,
            device=self.device,
        )

        prediction = torch.ones(
            (2, 2),
            dtype=torch.float32,
            device=self.device,
        )

        self.assertEqual(
            mse_to_ground_truth(prediction, truth),
            1.0,
        )

    # Test 1: Different keep ratios produce the correct mask sizes.
    def test_topk_mask_different_keep_ratios(self) -> None:
        confidence = torch.arange(
            100,
            dtype=torch.float32,
            device=self.device,
        ).reshape(10, 10)

        for keep_ratio in [0.1, 0.3, 0.5, 0.8]:
            with self.subTest(keep_ratio=keep_ratio):
                mask = topk_mask(confidence, keep_ratio)

                expected_k = round(100 * keep_ratio)

                self.assertEqual(
                    int(mask.sum().item()),
                    expected_k,
                )

    # Test 2: keep_ratio=1 selects every location.
    def test_topk_mask_keep_ratio_one(self) -> None:
        confidence = torch.rand(
            (10, 10),
            dtype=torch.float32,
            device=self.device,
        )

        mask = topk_mask(confidence, 1.0)

        self.assertTrue(mask.all().item())
        self.assertEqual(int(mask.sum().item()), 100)

    # Test 3: keep_ratio=0 must raise ValueError.
    def test_confidence_topk_zero_ratio_raises_error(self) -> None:
        with self.assertRaises(ValueError):
            confidence_topk(
                self.agent_a,
                self.agent_b,
                keep_ratio=0.0,
            )

    # Test 4: All-False and all-True masks behave correctly.
    def test_fusion_mask_boundary_cases(self) -> None:
        mask_false = torch.zeros_like(
            self.agent_a,
            dtype=torch.bool,
        )

        mask_true = torch.ones_like(
            self.agent_a,
            dtype=torch.bool,
        )

        result_false = fuse_with_mask(
            self.agent_a,
            self.agent_b,
            mask_false,
        )

        result_true = fuse_with_mask(
            self.agent_a,
            self.agent_b,
            mask_true,
        )

        expected_single = single_agent(self.agent_a)
        expected_full = full_sharing(
            self.agent_a,
            self.agent_b,
        )

        torch.testing.assert_close(
            result_false,
            expected_single,
        )

        torch.testing.assert_close(
            result_true,
            expected_full,
        )

    # Test 5: Random-TopK selects the correct number of locations.
    def test_random_topk_keep_ratios(self) -> None:
        agent_a = torch.zeros(
            (10, 10),
            dtype=torch.float32,
            device=self.device,
        )

        agent_b = torch.ones_like(agent_a)

        for keep_ratio in [0.1, 0.3, 0.5, 0.8, 1.0]:
            with self.subTest(keep_ratio=keep_ratio):

                generator = torch.Generator(
                    device=self.device
                ).manual_seed(42)

                fused, mask = random_topk(
                    agent_a,
                    agent_b,
                    keep_ratio,
                    generator,
                )

                expected_k = max(
                    1,
                    min(
                        agent_a.numel(),
                        int(round(agent_a.numel() * keep_ratio)),
                    ),
                )

                self.assertEqual(mask.shape, agent_a.shape)
                self.assertEqual(mask.dtype, torch.bool)
                self.assertEqual(mask.device, agent_a.device)

                self.assertEqual(
                    int(mask.sum().item()),
                    expected_k,
                )

                self.assertAlmostEqual(
                    communication_ratio(mask),
                    expected_k / agent_a.numel(),
                    places=6,
                )

                self.assertEqual(fused.shape, agent_a.shape)

    # Test 6: keep_ratio=1 selects and fuses all locations.
    def test_random_topk_keep_ratio_one(self) -> None:
        agent_a = torch.zeros(
            (4, 4),
            dtype=torch.float32,
            device=self.device,
        )

        agent_b = torch.ones_like(agent_a)

        fused, mask = random_topk(
            agent_a,
            agent_b,
            1.0,
        )

        self.assertEqual(mask.shape, agent_a.shape)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.device, agent_a.device)

        self.assertTrue(mask.all().item())

        self.assertEqual(
            int(mask.sum().item()),
            agent_a.numel(),
        )

        expected = torch.full_like(agent_a, 0.5)

        torch.testing.assert_close(fused, expected)

    # Test 7: Random-TopK is reproducible with the same generator seed.
    def test_random_topk_reproducibility(self) -> None:
        agent_a = torch.zeros(
            (10, 10),
            dtype=torch.float32,
            device=self.device,
        )

        agent_b = torch.ones_like(agent_a)

        generator1 = torch.Generator(
            device=self.device
        ).manual_seed(42)

        generator2 = torch.Generator(
            device=self.device
        ).manual_seed(42)

        fused1, mask1 = random_topk(
            agent_a,
            agent_b,
            0.3,
            generator1,
        )

        fused2, mask2 = random_topk(
            agent_a,
            agent_b,
            0.3,
            generator2,
        )

        self.assertEqual(int(mask1.sum().item()), 30)

        self.assertTrue(
            torch.equal(mask1, mask2)
        )

        torch.testing.assert_close(fused1, fused2)

    # Test 8: Random-TopK only changes selected locations.
    def test_random_topk_fuses_only_selected_locations(self) -> None:
        agent_a = torch.zeros(
            (10, 10),
            dtype=torch.float32,
            device=self.device,
        )

        agent_b = torch.ones_like(agent_a)

        generator = torch.Generator(
            device=self.device
        ).manual_seed(42)

        fused, mask = random_topk(
            agent_a,
            agent_b,
            0.3,
            generator,
        )

        expected = torch.where(
            mask,
            torch.full_like(agent_a, 0.5),
            agent_a,
        )

        torch.testing.assert_close(fused, expected)

        self.assertTrue(
            torch.all(fused[~mask] == agent_a[~mask]).item()
        )

        self.assertTrue(
            torch.all(fused[mask] == 0.5).item()
        )

    # Test 9: Invalid communication ratios must raise ValueError.
    def test_random_topk_invalid_ratio(self) -> None:
        agent_a = torch.zeros(
            (10, 10),
            dtype=torch.float32,
            device=self.device,
        )

        agent_b = torch.ones_like(agent_a)

        for ratio in [0.0, -0.1, 1.1]:
            with self.subTest(keep_ratio=ratio):
                with self.assertRaises(ValueError):
                    random_topk(
                        agent_a,
                        agent_b,
                        ratio,
                    )


class TestDataGeneration(unittest.TestCase):

    def test_same_seed_reproduces_same_torch_data(self) -> None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        generator_1 = torch.Generator(
            device=device
        ).manual_seed(42)

        truth_1 = gaussian_map(
            48,
            generator_1,
            device=device,
        )

        agent_a_1, agent_b_1 = make_agents(
            truth_1,
            generator_1,
            0.3,
        )

        generator_2 = torch.Generator(
            device=device
        ).manual_seed(42)

        truth_2 = gaussian_map(
            48,
            generator_2,
            device=device,
        )

        agent_a_2, agent_b_2 = make_agents(
            truth_2,
            generator_2,
            0.3,
        )

        self.assertEqual(truth_1.shape, (48, 48))
        self.assertEqual(truth_1.dtype, torch.float32)
        self.assertEqual(truth_1.device.type, device.type)

        self.assertAlmostEqual(
            float(truth_1.max().item()),
            1.0,
            places=6,
        )

        torch.testing.assert_close(truth_1, truth_2)
        torch.testing.assert_close(agent_a_1, agent_a_2)
        torch.testing.assert_close(agent_b_1, agent_b_2)


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA is unavailable",
)
class TestCpuGpuFusionParity(unittest.TestCase):

    def test_cpu_and_gpu_fusion_match(self) -> None:
        agent_a_cpu = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]],
            dtype=torch.float32,
        )

        agent_b_cpu = torch.tensor(
            [[-9.0, 8.0], [-7.0, 6.0]],
            dtype=torch.float32,
        )

        cpu_full = full_sharing(
            agent_a_cpu,
            agent_b_cpu,
        )

        cpu_selective, cpu_mask = confidence_topk(
            agent_a_cpu,
            agent_b_cpu,
            0.5,
        )

        agent_a_gpu = agent_a_cpu.cuda()
        agent_b_gpu = agent_b_cpu.cuda()

        gpu_full = full_sharing(
            agent_a_gpu,
            agent_b_gpu,
        ).cpu()

        gpu_selective, gpu_mask = confidence_topk(
            agent_a_gpu,
            agent_b_gpu,
            0.5,
        )

        torch.testing.assert_close(
            cpu_full,
            gpu_full,
        )

        torch.testing.assert_close(
            cpu_selective,
            gpu_selective.cpu(),
        )

        torch.testing.assert_close(
            cpu_mask,
            gpu_mask.cpu(),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
