import torch.nn as nn
import torch


class PositionWiseFeedForwardNet(nn.Module):
    """对序列中每个位置独立使用的两层前馈网络，默认维度是 512 -> 2048 -> 512。"""

    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForwardNet, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)

        # 可选 Dropout（论文中未提及）。
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # 默认配置下输入/输出是 (..., 512)，中间扩展到 (..., 2048)。
        return self.w_2(self.dropout(torch.relu(self.w_1(x))))
