import torch.nn as nn

from architectures.position_wise_feed_forward_net import PositionWiseFeedForwardNet
from architectures.multi_head_attention import MultiHeadAttention
from architectures.add_and_norm import AddAndNorm

class TransformerEncoderBlock(nn.Module):
    """单个 Encoder block：自注意力 + 前馈网络。"""

    def __init__(self, d_model, n_heads, d_ff, dropout_proba):
        super(TransformerEncoderBlock, self).__init__()

        # 为自注意力生成 Q/K/V。
        self.W_q = nn.Linear(d_model, d_model) 
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        self.mha_layer=MultiHeadAttention(d_model, n_heads)
        self.dropout_layer_1=nn.Dropout(dropout_proba)
        self.add_and_norm_layer_1 = AddAndNorm(d_model)

        self.ffn_layer = PositionWiseFeedForwardNet(d_model, d_ff)
        self.dropout_layer_2=nn.Dropout(dropout_proba)
        self.add_and_norm_layer_2 = AddAndNorm(d_model)

    def forward(self, x, mask):
        # 默认配置下：batch_size=48，src_seq_len<=40，d_model=512。
        # x 的维度：(48, src_seq_len, 512)
        # mask 的维度：(48, 1, 1, src_seq_len)

        q = self.W_q(x) # (48, src_seq_len, 512)
        k = self.W_k(x) # (48, src_seq_len, 512)
        v = self.W_v(x) # (48, src_seq_len, 512)

        # Encoder 使用 self-attention，Q/K/V 都来自输入 x。
        mha_out = self.mha_layer(q, k, v, mask) # (48, src_seq_len, 512)
        mha_out= self.dropout_layer_1(mha_out) # (48, src_seq_len, 512)
        mha_out = self.add_and_norm_layer_1(x, mha_out) # (48, src_seq_len, 512)

        # 对每个位置应用同一个前馈网络。
        ffn_out = self.ffn_layer(mha_out) # (48, src_seq_len, 512)
        ffn_out= self.dropout_layer_2(ffn_out) # (48, src_seq_len, 512)
        ffn_out = self.add_and_norm_layer_2(mha_out, ffn_out)  # (48, src_seq_len, 512)

        return ffn_out


class TransformerEncoder(nn.Module):
    """由多个 Encoder block 堆叠而成的编码器。"""

    def __init__(self, n_blocks, n_heads, d_model, d_ff, dropout_proba=0.1):
        super(TransformerEncoder, self).__init__()

        self.encoder_blocks=nn.ModuleList([TransformerEncoderBlock(d_model, n_heads, d_ff, dropout_proba) for _ in range(n_blocks)])

    def forward(self, x, mask):
        # 依次通过每一层 Encoder block。
        for encoder_block in self.encoder_blocks:
            x = encoder_block(x, mask)
        return x
