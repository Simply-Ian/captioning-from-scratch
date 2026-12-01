from unittest import TestCase, main
import torch

from modules import MultiheadAttention

# Не проверяет градиенты, т. к. это делают тесты энкодера / декодера
class AttentionTestCase(TestCase):

    def test_self_attention(self):
        """
        Тест для простейшего случая: нет маски / инъекции, размерности входа, ключей, значений и выхода равны
        """
        _, result = self._predict_simple(
            in_emb_size=2,
            kq_emb_size=2,
            v_emb_size=2,
            out_emb_size=2,
            heads_num=3,
            seq_len=5,
            batch_size=7,
            causal=False
        )

        self.assertEqual(result.shape, (7, 5, 2))
        self.assertGreater(result.mean().abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

    def test_small_intrinsic_dim(self):
        """
        self-attention с меньшей размерностью ключей и значений
        """
        _, result = self._predict_simple(
            in_emb_size=13,
            kq_emb_size=11,
            v_emb_size=13,
            out_emb_size=13,
            heads_num=2,
            seq_len=5,
            batch_size=7,
            causal=False
        )
    
        self.assertEqual(result.shape, (7, 5, 13))
        self.assertGreater(result.mean().abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

    def test_different_out_dim(self):
        """
        self-attention с размерностью выхода, не равной размерности входа
        """
        _, result = self._predict_simple(
            in_emb_size=11,
            kq_emb_size=2,
            v_emb_size=13,
            out_emb_size=17,
            heads_num=3,
            seq_len=5,
            batch_size=7,
            causal=False
        )
        self.assertEqual(result.shape, (7, 5, 17))
        self.assertGreater(result.mean().abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

    def test_masked_attention(self):
        """
        causal self-attention
        """
        _, result = self._predict_simple(
            in_emb_size=2,
            kq_emb_size=2,
            v_emb_size=2,
            out_emb_size=2,
            heads_num=3,
            seq_len=5,
            batch_size=7,
            causal=True
        )
    
        self.assertEqual(result.shape, (7, 5, 2))
        self.assertGreater(result.mean().abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

    def test_cross_attention(self):
        in_emb_size = 23
        kq_emb_size = 11
        cross_emb_size = 13
        v_emb_size = 7
        out_emb_size = 5
        heads_num = 3

        mha = MultiheadAttention(
            in_emb_size,
            kq_emb_size,
            v_emb_size,
            out_emb_size,
            heads_num,
            cross_emb_size=cross_emb_size,
            causal=False
        )
        mha.requires_grad_(False)

        seq_len = 17
        cross_seq_len = 19
        batch_size = 2

        prev_tokens = torch.randn((batch_size, seq_len, in_emb_size))
        cross_tokens = torch.randn((batch_size, cross_seq_len, cross_emb_size))
        result = mha(prev_tokens, cross_tokens)

        self.assertEqual(result.shape, (batch_size, seq_len, out_emb_size))
        self.assertGreater(result.mean().abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

    def test_padding_mask(self):
        """
        causal attention с padding-маской.
        """
        in_emb_size = 23
        kq_emb_size = 11
        v_emb_size = 7
        out_emb_size = 5
        heads_num = 3
    
        mha = MultiheadAttention(
            in_emb_size,
            kq_emb_size,
            v_emb_size,
            out_emb_size,
            heads_num,
            cross_emb_size=in_emb_size,
            causal=False
        )
        mha.requires_grad_(False)
    
        seq_len = 3
        batch_size = 2

        padding_mask = torch.tensor([
            [True, False, False],
            [True, True, False]
        ])
    
        prev_tokens = torch.randn((batch_size, seq_len, in_emb_size))
        result = mha(prev_tokens, prev_tokens, padding_mask)
    
        self.assertEqual(result.shape, (batch_size, seq_len, out_emb_size))
        self.assertGreater(result.mean().abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

    def _predict_simple(
        self,
        in_emb_size,
        kq_emb_size,
        v_emb_size,
        out_emb_size,
        heads_num,
        seq_len,
        batch_size,
        causal: bool
    ) -> tuple[MultiheadAttention, torch.Tensor]:
        """
        Создает объект модуля и предсказывает выход self-attention
        """
        mha = MultiheadAttention(
            in_emb_size,
            kq_emb_size,
            v_emb_size,
            out_emb_size,
            heads_num,
            in_emb_size,
            causal
        )
        mha.requires_grad_(False)

        in_tensor = torch.rand((batch_size, seq_len, in_emb_size))
        return mha, mha(in_tensor, in_tensor)


if __name__ == '__main__':
    main()