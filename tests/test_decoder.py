from unittest import main
import sys
import torch

sys.path.append('../')

from modules import DecoderBlock, TransformerDecoder
from BackwardTestCase import BackwardTestCase


class TestTransformerDecoder(BackwardTestCase):
    # Базовый класс помечен как пропускаемый, т. к. он абстрактный
    __unittest_skip__ = False

    def test_forward_and_gradients(self):
        """
        Энкодерный выход имитируется случайным тензором. Его размерность и длина
        отличаются от размерности и длины последовательности предыдущих токенов.
        """
        emb_size = 13
        kq_emb_size = 7
        cross_emb_size = 11
        vocab_size = 23
        ffn_intermed_dim = 3

        prev_seq_len = 17
        encoder_seq_len = 19
        batch_size = 5

        decoder = TransformerDecoder(
            [
                DecoderBlock(emb_size, kq_emb_size, cross_emb_size, 3, ffn_intermed_dim),
                DecoderBlock(emb_size, kq_emb_size, cross_emb_size, 5, ffn_intermed_dim)
            ],
            emb_size,
            vocab_size,
            prev_seq_len
        )

        prev_tokens = torch.rand((batch_size, prev_seq_len, emb_size))
        encoder_out = torch.rand((batch_size, encoder_seq_len, cross_emb_size))
        result = decoder(prev_tokens, encoder_out)

        self.assertEqual(result.shape, (batch_size, prev_seq_len, vocab_size))
        self.assertTrue(torch.isfinite(result).all())

        # Выход после softmax - распределение вероятностей по словарю
        self.assertTrue(
            torch.allclose(result.sum(dim=-1), torch.ones((batch_size, prev_seq_len)), atol=1e-5)
        )

        self._assertNonZeroGradients(decoder, prev_tokens, encoder_out)


if __name__ == '__main__':
    main()
