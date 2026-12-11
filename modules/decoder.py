import torch
from .block_with_head import BlockWithHead
from .attention import MultiheadAttention

class DecoderBlock(BlockWithHead):

    def __init__(
        self, 
        emb_size: int, # Размер эмбеддинга в генерируемой последовательности
        kq_emb_size: int, 
        cross_emb_size: int, # Размер эмбеддингов, которые выдает энкодер
        heads_num: int, 
        ffn_intermed_dim: int,
        dropout_rate: float
    ):
        super().__init__(emb_size, ffn_intermed_dim)
        self.in_layer_norm = torch.nn.LayerNorm(emb_size)
        self.in_layer_attn = MultiheadAttention(emb_size, kq_emb_size, emb_size, emb_size, heads_num, causal=True)
        
        self.cross_layer_norm = torch.nn.LayerNorm(cross_emb_size)
        self.cross_attn = MultiheadAttention(emb_size, kq_emb_size, emb_size, emb_size, heads_num, cross_emb_size=cross_emb_size)
        self.dropout = torch.nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, encoder_out, padding_mask=None):
        """
        :param x: эмбеддинги предыдущих токенов. B x Lw x Ew
        :param encoder_out: выход энкодера. B x L x E
        :param padding_mask: булева маска размерности B x L. Токены, помеченные 0, не участвуют в работе механизма внимания
        """
        normed_x = self.in_layer_norm(x)
        x = x + self.in_layer_attn(normed_x, normed_x, padding_mask)
        del normed_x
        x = x + self.cross_attn(x, self.cross_layer_norm(encoder_out))
        del encoder_out
        result = self.ffn_block(x)
        result = self.dropout(result)
        return x + result

class TransformerDecoder(torch.nn.Module):

    def __init__(
        self, 
        stages: list[DecoderBlock], 
        emb_size: int, # Размерность эмбеддингов генерируемой последовательности
        encoder_emb_size: int, # Размерность эмбеддингов на выходе энкодера (инъектируемой последовательности)
        vocabulary_size: int, 
        max_seq_len: int,
        dropout_rate: float
    ):
        super().__init__()
        self.blocks = torch.nn.ModuleList(stages)
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(emb_size),
            torch.nn.Linear(emb_size, vocabulary_size),
            # torch.nn.Softmax(dim=-1)
        )
        torch.nn.init.kaiming_normal_(self.head[1].weight, nonlinearity='relu', mode='fan_out') # pyright: ignore[reportArgumentType]
        self.position_embeddings = torch.nn.parameter.Buffer(self.__create_pe(emb_size, max_seq_len))
        self.pos_emb_norm = torch.nn.LayerNorm(emb_size)
        self.encoder_out_norm = torch.nn.LayerNorm(encoder_emb_size)
        self.dropout = torch.nn.Dropout(dropout_rate)

    def __create_pe(self, emb_size, max_seq_len):
        return torch.stack([
            self.__get_pe_row(row, emb_size)
            for row in range(max_seq_len)
        ])

    @staticmethod
    def __get_pe_row(pos, emb_size, device='cpu'):
        idx_range = torch.arange(0, emb_size).to(device)
        return torch.sin(pos / 10**(4 * (idx_range - idx_range%2) / emb_size) + (idx_range % 2)*torch.pi/2)

    def forward(self, prev_tokens, encoder_out, padding_mask=None):
        """
        :prev_tokens: B x Lw x emb_size
        :encoder_out: B x L x cross_emb_size
        """
        encoder_out = self.encoder_out_norm(encoder_out)
        x = prev_tokens
        x = self.dropout(x + self.pos_emb_norm(self.get_position_embedding(x.shape)))
        for block in self.blocks: 
            x = block(x, encoder_out, padding_mask)
        return self.head(x)

    @torch.no_grad()
    def get_position_embedding(self, x_shape: tuple[int, int, int]):
        seq_len = x_shape[1]
        if seq_len <= self.position_embeddings.shape[0]: return self.position_embeddings[:seq_len]

        additional_embeddings = [
            self.__get_pe_row(i, x_shape[2], self.position_embeddings.device).unsqueeze(dim=0)  # pyright: ignore[reportArgumentType]
            for i in range(len(self.position_embeddings), seq_len)
        ]
        return torch.cat([
            self.position_embeddings,
            *additional_embeddings
        ])