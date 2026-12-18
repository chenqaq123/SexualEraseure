import unittest
import torch
from experiments.ffn_validation.core import (TokenLayout, native_ffn_input, concept_basis,
    compare_subspaces, weight_delta, generation_only_projection)

class CoreTests(unittest.TestCase):
    def test_token_boundaries_and_mlp_columns(self):
        layout = TokenLayout(3, 2, 2)
        x = torch.arange(56).reshape(1, 7, 8).float()
        torch.testing.assert_close(native_ffn_input(x, layout, "single", 3), x[:, 2:5, 3:])
        torch.testing.assert_close(native_ffn_input(x[:, 2:], layout, "image"), x[:, 2:5])
        with self.assertRaises(ValueError):
            native_ffn_input(x[:, :-1], layout, "single", 3)
        with self.assertRaises(ValueError):
            layout.generated_slice("text")

    def test_no_image_condition_and_nonstandard_text_length(self):
        x = torch.randn(2, 11, 9)
        self.assertEqual(native_ffn_input(x, TokenLayout(4, 0, 7), "single", 3).shape, (2, 4, 6))

    def test_stable_mean_is_retained(self):
        d = torch.tensor([[1., 2., 3.]]).repeat(8, 1)
        self.assertEqual(concept_basis(d, 3).shape[1], 1)
        self.assertEqual(concept_basis(d, 3, centered=True).shape[1], 0)

    def test_overlap_is_basis_invariant(self):
        a = torch.eye(4)[:, :2]
        b = a @ torch.tensor([[0., -1.], [1., 0.]])
        self.assertAlmostEqual(compare_subspaces(a, b)["mean_cosine_squared"], 1.)
        self.assertAlmostEqual(compare_subspaces(a, torch.eye(4)[:, 2:])["mean_cosine_squared"], 0.)
        self.assertIsNone(compare_subspaces(a, torch.zeros(4, 1))["mean_cosine_squared"])

    def test_weight_edit_effect_and_orthogonal_preservation(self):
        w = torch.randn(5, 4)
        q = torch.eye(4)[:, :2]
        edited = w + weight_delta(w, q, 1.)
        torch.testing.assert_close(edited @ q, torch.zeros(5, 2), atol=1e-6, rtol=0)
        torch.testing.assert_close(edited[:, 2:], w[:, 2:])

    def test_token_control_preserves_condition_tokens_and_attention(self):
        x = torch.randn(2, 7, 8)
        out = generation_only_projection(x, TokenLayout(3, 2, 2), "single",
                                         torch.tensor([0, 2]), torch.eye(2), 1., 3)
        torch.testing.assert_close(out[:, :2], x[:, :2])
        torch.testing.assert_close(out[:, 5:], x[:, 5:])
        torch.testing.assert_close(out[:, :, :3], x[:, :, :3])
        torch.testing.assert_close(out[:, 2:5, [3, 5]], torch.zeros(2, 3, 2), atol=1e-6, rtol=0)

if __name__ == "__main__":
    unittest.main()
