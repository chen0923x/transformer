import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """正弦/余弦位置编码，默认生成形状为 (1, 500, 512) 的位置表。"""

    def __init__(self, d_model, max_seq_len=500, dropout_proba=0.1):
        super(PositionalEncoding, self).__init__()
        self.max_seq_len=max_seq_len
        self.d_model=d_model

        pe_table=self.get_pe_table()
        # 注册为 buffer：随模型保存和迁移设备，但不参与梯度更新。
        self.register_buffer('pe_table' , pe_table)

        self.dropout=nn.Dropout(dropout_proba)

    def get_pe_table(self):
        # 默认配置下：max_seq_len=500，d_model=512。
        # 生成论文中的位置编码表，偶数维用 sin，奇数维用 cos。
        position_idxs=torch.arange(self.max_seq_len).unsqueeze(1)
        embedding_idxs=torch.arange(self.d_model).unsqueeze(0)

        angle_rads = position_idxs * 1/torch.pow(10000, (2*(embedding_idxs//2))/self.d_model)

        angle_rads[:, 0::2] = torch.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = torch.cos(angle_rads[:, 1::2])

        pe_table = angle_rads.unsqueeze(0) # (1, 500, 512)，这样可以广播到任意 batch 上。
        return pe_table

    def forward(self, embeddings_batch):
        seq_len = embeddings_batch.size(1)
        pe_batch = self.pe_table[:, :seq_len].clone().detach()
        # 只取当前序列长度对应的位置编码；训练默认 embeddings_batch 是 (48, seq_len, 512)。
        return self.dropout(embeddings_batch + pe_batch)
