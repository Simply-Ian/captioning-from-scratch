from unittest import TestCase
import torch

from modules import EncoderBlock

class TestEncoderBlock(TestCase):

    def test_forward(self):
        emb_size = 5
        kq_emb_size = 2
        heads_num = 3
        seq_len = 7
        batch_size = 11
        encoder_block = EncoderBlock(emb_size, kq_emb_size, heads_num, 4*emb_size, 0.1).requires_grad_(False)

        x = torch.rand((batch_size, seq_len, emb_size))
        result = encoder_block(x)

        self.assertEqual(result.shape, (batch_size, seq_len, emb_size))
        self.assertGreater(result.mean().abs(), 1e-6)
