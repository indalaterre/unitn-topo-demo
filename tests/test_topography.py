import torch
import unittest

from topo_demo.topography import build_more_neighborhood, topographic_loss_from_vector

class TopographyTest(unittest.TestCase):

    def test_neighborhood_building(self):

        pairs, degrees = build_more_neighborhood(3, 3)

        assert degrees == [
            3, 5, 3,
            5, 8, 5,
            3, 5, 3,
        ]

        assert len(pairs) == 20
        assert sum(degrees) == 40
        assert len(set(pairs)) == len(pairs)
        assert all(first < second for first, second in pairs)

    def test_topography_loss_hand_example(self):

        update_vectors = torch.zeros(9, 2, dtype=torch.float64)
        update_vectors[4] = torch.tensor([3.0, 4.0], dtype=torch.float64)

        actual = topographic_loss_from_vector(update_vectors, height=3, width=3)
        expected = update_vectors.new_tensor(
            (5 + 4 * (5 / 3) + 4 * 1) / 9
        )

        self.assertEqual(actual.ndim, 0)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-12,
        )
