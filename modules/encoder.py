import torch
from .block_with_head import BlockWithHead
from .attention import MultiheadAttention

class EncoderBlock(BlockWithHead):

    def __init__(
        self, 
        emb_size: int, 
        kq_emb_size: int, 
        heads_num: int, 
        ffn_intermed_dim: int,
        dropout_rate: float
    ):
        super().__init__(emb_size, ffn_intermed_dim)
        self.in_layer_norm = torch.nn.LayerNorm(emb_size)
        self.attn = MultiheadAttention(emb_size, kq_emb_size, emb_size, emb_size, heads_num)
        self.dropout = torch.nn.Dropout(dropout_rate)

    def forward(self, x):
        """
        :param x: батч последовательноcтей токенов (B, L, D), где L - длина последовательности, D - размерность входного эмбеддинга.
        """
        x = self.in_layer_norm(x)
        x = x + self.attn(x, x)
        return x + self.dropout(self.ffn_block(x))

class TransformerEncoder(torch.nn.Module):

    def __init__(self, stages: list[EncoderBlock], in_seq_len: int, emb_size: int, dropout_rate: float):
        super().__init__()
        self.blocks = torch.nn.Sequential(
            *stages
        )
        self.pos_emb_norm = torch.nn.LayerNorm(emb_size)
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
        self.dropout = torch.nn.Dropout(dropout_rate)
        
    def forward(self, x):
        """
        :param x: батч последовательноcтей токенов (B, L, D), где L - длина последовательности, D - размерность входного эмбеддинга.
        """
        x = self.pos_embedding[:, :x.shape[1]] + self.pos_emb_norm(x)
        x = self.dropout(x)
        return self.blocks(x)