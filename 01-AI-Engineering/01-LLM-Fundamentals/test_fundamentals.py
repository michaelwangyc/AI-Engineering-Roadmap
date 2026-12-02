import unittest

import numpy as np
import torch
from torch.nn import functional as F

from fundamentals import (
    ByteBPE, TinyLM, allowed_continuations, cache_bytes, causal_attention,
    constrained_greedy, dpo_loss, embedding, mlp, next_token_loss, rope, softmax,
)


class FundamentalsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_bpe_merge_and_unicode(self):
        bpe = ByteBPE(["abab", "abab"], 1)
        self.assertEqual(bpe.encode("abab"), [256, 256])
        self.assertEqual(bpe.decode(bpe.encode("中文 🚀\n")), "中文 🚀\n")

    def test_embedding_and_mlp(self):
        table = np.array([[1, 2], [-1, 3], [0, 4]])
        np.testing.assert_array_equal(embedding(table, np.array([2, 0])), [[0, 4], [1, 2]])
        result = mlp(np.array([[2, -1]]), np.eye(2), np.array([-1, 0]), np.array([[3], [2]]))
        np.testing.assert_array_equal(result, [[3]])

    def test_attention_matches_torch(self):
        q = np.array([[[1., 0.], [0., 1.]]])
        v = np.array([[[2., 0.], [0., 4.]]])
        reference, weights = causal_attention(q, q, v)
        actual = F.scaled_dot_product_attention(
            torch.from_numpy(q), torch.from_numpy(q), torch.from_numpy(v), is_causal=True
        )
        np.testing.assert_allclose(reference, actual.numpy(), atol=1e-12)
        self.assertEqual(weights[0, 0, 1], 0)

    def test_rope_relative_position(self):
        q = torch.randn(1, 1, 1, 8)
        k = torch.randn_like(q)
        dot = (rope(q, torch.tensor([7])) * rope(k, torch.tensor([12]))).sum()
        shifted = (rope(q, torch.tensor([0])) * rope(k, torch.tensor([5]))).sum()
        torch.testing.assert_close(dot, shifted)
        torch.testing.assert_close(rope(q, torch.tensor([7])).norm(), q.norm())

    def test_logits_causality_and_tying(self):
        model = TinyLM().eval()
        a, _ = model(torch.tensor([[1, 2, 3]]))
        b, _ = model(torch.tensor([[1, 2, 9]]))
        self.assertEqual(a.shape, (1, 3, 16))
        torch.testing.assert_close(a[:, :2], b[:, :2])
        self.assertIs(model.head.weight, model.tokens.weight)

    def test_cached_chunks_and_storage(self):
        ids = torch.tensor([[1, 2, 3, 4, 5], [5, 3, 1, 9, 7]])
        for kv_heads in (1, 2, 4):
            with self.subTest(kv_heads=kv_heads), torch.inference_mode():
                model = TinyLM(kv_heads=kv_heads).eval()
                expected, _ = model(ids)
                first, cache = model(ids[:, :2])
                second, cache = model(ids[:, 2:4], cache)
                last, cache = model(ids[:, 4:], cache)
                torch.testing.assert_close(torch.cat((first, second, last), dim=1), expected)
                self.assertEqual(cache_bytes(cache), 2 * 2 * 2 * 5 * kv_heads * 8 * 4)

    def test_shifted_loss_and_gradients(self):
        model = TinyLM()
        ids = torch.tensor([[1, 2, 3]])
        logits, _ = model(ids[:, :-1])
        expected = -(logits.log_softmax(-1)[0, 0, 2] + logits.log_softmax(-1)[0, 1, 3]) / 2
        loss = next_token_loss(model, ids)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(model.blocks[0].attention.value.weight.grad.norm().item(), 0)

    def test_stability_and_preference_margin(self):
        np.testing.assert_allclose(softmax(np.array([1000., 1000.])), [.5, .5])
        zero = torch.tensor([0.])
        torch.testing.assert_close(dpo_loss(zero, zero, zero, zero, .1), torch.tensor(.5).log().neg())
        self.assertLess(dpo_loss(torch.tensor([1.]), zero, zero, zero, .1),
                        dpo_loss(zero, zero, zero, zero, .1))

    def test_structured_decoding(self):
        self.assertEqual(allowed_continuations("a", [None, "bc", "bd", "z"], ["abc"]), [1])
        self.assertEqual(constrained_greedy(['{"ok":true}'], lambda _, token: token is None),
                         '{"ok":true}')
        with self.assertRaises(ValueError):
            constrained_greedy([], lambda *_: 0)


if __name__ == "__main__":
    unittest.main()
