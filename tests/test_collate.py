import torch
from unittest import TestCase
from modules import collate_items
from typing import Any

class StubDataset(torch.utils.data.Dataset):

    def __init__(self, max_seq_len):
        self.max_seq_len = max_seq_len

    def __len__(self): return 100

    def __getitem__(self, _) -> Any:
        return torch.randn((3, 192, 192)), \
            [
                torch.randint(0, 10, (1,)).item() 
                # self.max_seq_len - 1 to be sure that there always will be at least one row to end with a padding
                for _ in range(torch.randint(1, self.max_seq_len - 1, (1,)))
            ]


class TestCollateFunction(TestCase):
    dataloader: torch.utils.data.DataLoader
    batch_size = 10
    max_seq_len = 11
    pad_encoding = -1

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataloader = torch.utils.data.DataLoader(
            StubDataset(cls.max_seq_len),
            batch_size=cls.batch_size,
            shuffle=False,
            collate_fn=lambda x: collate_items(x, cls.pad_encoding)
        )

    def test_collation(self):
        data_batch = self.dataloader.__iter__().__next__()
        X, y = data_batch

        self.assertEqual(X.shape, (self.batch_size, 3, 192, 192))
        self.assertEqual(y.shape[0], self.batch_size)
        self.assertLessEqual(y.shape[1], self.max_seq_len)
        self.assertTrue(any(row[-1] == self.pad_encoding for row in y))