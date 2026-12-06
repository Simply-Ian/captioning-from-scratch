import torch

class BlockWithHead(torch.nn.Module):

    def __init__(self, emb_size, ffn_intermed_dim):
        super().__init__()
        self.ffn_block = torch.nn.Sequential(
            torch.nn.LayerNorm(emb_size),
            torch.nn.Linear(emb_size, ffn_intermed_dim, bias=False),
            torch.nn.GELU(),
            torch.nn.Linear(ffn_intermed_dim, emb_size, bias=False)
        )
        torch.nn.init.kaiming_normal_(self.ffn_block[1].weight, nonlinearity='relu', mode='fan_out')
        torch.nn.init.kaiming_normal_(self.ffn_block[3].weight, nonlinearity='relu', mode='fan_out')