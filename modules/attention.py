import torch

class MultiheadAttention(torch.nn.Module):

    def __init__(
            self, 
            in_emb_size: int, 
            kq_emb_size: int, 
            v_emb_size: int, 
            out_emb_size: int, 
            heads_num: int, 
            cross_emb_size=None,
            causal=False
        ):
        """
        :param in_emb_size: размерность входного эмбеддинга
        :param kq_emb_size: D, размерность key- и query-векторов
        :param v_emb_size: D', размерность value-векторов
        :param out_emb_size: размерность выходного эмбеддинга
        :param causal: нужно ли применять Masked self-attention
        """
        super().__init__()
        self.Q_weights = torch.nn.Linear(in_emb_size, kq_emb_size*heads_num, bias=False)
        self.K_weights = torch.nn.Linear(cross_emb_size if cross_emb_size is not None else in_emb_size, kq_emb_size*heads_num, bias=False)
        self.V_weights = torch.nn.Linear(cross_emb_size if cross_emb_size is not None else in_emb_size, v_emb_size*heads_num, bias=False)
        torch.nn.init.kaiming_normal_(self.Q_weights.weight, nonlinearity='relu', mode='fan_out')
        torch.nn.init.kaiming_normal_(self.K_weights.weight, nonlinearity='relu', mode='fan_out')
        torch.nn.init.kaiming_normal_(self.V_weights.weight, nonlinearity='relu', mode='fan_out')

        self.heads_num = heads_num
        self.causal = causal
        self.out_emb_size = out_emb_size

        self.final_linear = torch.nn.Linear(v_emb_size * heads_num, out_emb_size, bias=False)
        torch.nn.init.kaiming_normal_(self.final_linear.weight, nonlinearity='relu', mode='fan_out')

    def forward(self, q_source: torch.Tensor, kv_source: torch.Tensor, padding_mask=None):
        """
        :param q_source: батч последовательноcтей токенов (B, L, D), где L - длина последовательности, D - размерность входного эмбеддинга. Из этих токенов будут сгенерированы
        вектора запросов
        :param kv_source: батч последовательноcтей токенов (B, L, D), где L - длина последовательности, D - размерность входного эмбеддинга. Из этих токенов будут сгенерированы
        вектора ключей и значений
        :param applied_mask: булева маска размерности B x L. Токены, помеченные 0, не участвуют в работе механизма внимания
        :return: батч последовательностей эмбеддингов (B, L, D'), где D' - размерность выходного эмбеддинга
        """
        length = q_source.shape[1]

        queries = self.Q_weights(q_source) # B x L x (D*heads_num)
        queries = self._rebatch_by_heads(queries) # heads_num x B x L x D
        keys = self.K_weights(kv_source)
        keys = self._rebatch_by_heads(keys)

        logits = torch.matmul(queries, keys.transpose(-1, -2)) / queries.shape[-2]**0.5
        del keys, queries

        if self.causal:
            mask = torch.triu(torch.ones((length, length)) * -torch.inf, diagonal=1).to(logits.device, logits.dtype).requires_grad_(False)
            logits += mask
            del mask
        if padding_mask is not None:
            mask = torch.matmul(
                padding_mask.unsqueeze(dim=-1).to(logits.device, logits.dtype), 
                padding_mask.unsqueeze(dim=-2).to(logits.device, logits.dtype)
            ).requires_grad_(False)
            logits += mask * -1e-6
            del mask

        weights = torch.nn.functional.softmax(logits, dim=-1) # heads x B x L x L
        del logits

        values = self.V_weights(kv_source)
        values = self._rebatch_by_heads(values) # heads x B x L x D'

        result = torch.matmul(weights, values) # heads x B x L x D'

        del values
        
        result = self._unbatch_by_heads(result) # B x L x (D' * heads)
        return self.final_linear(result)

    def _rebatch_by_heads(self, X: torch.Tensor): return torch.stack(torch.tensor_split(X, self.heads_num, dim=-1))

    def _unbatch_by_heads(self, X: torch.Tensor): return torch.cat(torch.tensor_split(X, self.heads_num, dim=0), dim=-1).squeeze(dim=0)