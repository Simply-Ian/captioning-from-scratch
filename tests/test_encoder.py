from unittest import main
import sys
import torch

sys.path.append('../')

from modules import EncoderBlock, TransformerEncoder
from BackwardTestCase import BackwardTestCase


class TestTransformerEncoder(BackwardTestCase):
    # Базовый класс помечен unittest.skip, т. к. он абстрактный
    __unittest_skip__ = False

    def test_forward_and_gradients(self):
        emb_size = 13
        kq_emb_size = 7
        seq_len = 19
        batch_size = 5
        ffn_intermed_dim = 3

        encoder = TransformerEncoder(
            [
                EncoderBlock(emb_size, kq_emb_size, 3, ffn_intermed_dim),
                EncoderBlock(emb_size, kq_emb_size, 5, ffn_intermed_dim)
            ],
            seq_len,
            emb_size
        )

        self.assertEqual(encoder.pos_embedding.shape, (1, seq_len, emb_size))

        x = torch.rand((batch_size, seq_len, emb_size))
        result = encoder(x)

        self.assertEqual(result.shape, (batch_size, seq_len, emb_size))
        self.assertGreater(result.abs().mean().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())

        self._assertNonZeroGradients(encoder, x)


if __name__ == '__main__':
    main()
