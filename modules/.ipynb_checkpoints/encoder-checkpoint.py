import torch
from .block_with_head import BlockWithHead
from .attention import MultiheadAttention

class EncoderBlock(BlockWithHead):

    def __init__(
        self, 
        emb_size: int, 
        kq_emb_size: int, 
        heads_num: int, 
        ffn_intermed_dim: int
    ):
        super().__init__(emb_size, ffn_intermed_dim)
        self.in_layer_norm = torch.nn.LayerNorm(emb_size)
        self.attn = MultiheadAttention(emb_size, kq_emb_size, emb_size, emb_size, heads_num)
        self.ffn_block = torch.nn.Sequential(
            torch.nn.LayerNorm(emb_size),
            torch.nn.Linear(emb_size, ffn_intermed_dim, bias=False),
            torch.nn.GELU(),
            torch.nn.Linear(ffn_intermed_dim, emb_size)
        )

    def forward(self, x):
        """
        :param x: батч последовательноcтей токенов (B, L, D), где L - длина последовательности, D - размерность входного эмбеддинга.
        """
        x = self.in_layer_norm(x)
        x = x + self.attn(x, x)
        return x + self.ffn_block(x)

class TransformerEncoder(torch.nn.Module):

    def __init__(self, stages: list[EncoderBlock], in_seq_len: int, emb_size: int):
        super().__init__()
        self.blocks = torch.nn.Sequential(
            *stages
        )
        """
        Позиционное кодирование:
        * Изображение режется на патчи, и последовательность патчей подается в энкодер
        * Номер патча в последовательности кодируется как one-hot (т. е. одномерное кодирование)
        * one-hot вектор умножается на обучаемую матрицу эмбеддингов (т. е. каждой позиции патча соответствует строка матрицы).
        * позиционный эмбеддинг прибавляется к входному эмбеддингу

        Кодирование всех позиций в батче равнозначно прибавлению обучаемой матрицы к входным эмбеддингам. Поскольку изображения 
        разбиваются на одинаковое количество патчей, можно не беспокоиться, что эмбеддинги для больших позиций будут реже обучаться.
        """
        self.pos_embedding = torch.nn.Parameter(
            torch.randn((1, in_seq_len, emb_size))
        )
        
    def forward(self, x):
        """
        :param x: батч последовательноcтей токенов (B, L, D), где L - длина последовательности, D - размерность входного эмбеддинга.
        """
        x = x + self.pos_embedding[:, :x.shape[1]]
        return self.blocks(x)