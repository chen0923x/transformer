import torch.nn as nn


class AddAndNorm(nn.Module):
    """Transformer 中的残差连接 + LayerNorm，默认归一化最后一维 512。"""

    def __init__(self, d_model):
        super(AddAndNorm, self).__init__()

        self.layer_norm=nn.LayerNorm(d_model)

    def forward(self, x, residual):
        # x 和 residual 默认形状都是 (48, seq_len, 512)，相加后仍为 (48, seq_len, 512)。
        return self.layer_norm(x+residual)
