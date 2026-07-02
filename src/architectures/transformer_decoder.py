import torch.nn as nn
import os

from architectures.multi_head_attention import MultiHeadAttention
from architectures.add_and_norm import AddAndNorm
from architectures.position_wise_feed_forward_net import PositionWiseFeedForwardNet

class TransformerDecoderBlock(nn.Module):
    """单个 Decoder block：masked 自注意力 + 编码器注意力 + 前馈网络。"""

    def __init__(self, d_model, n_heads, d_ff, dropout_proba):
        super(TransformerDecoderBlock, self).__init__()

        # 第一个注意力层：目标序列内部的 masked self-attention。
        self.W_q_1 = nn.Linear(d_model, d_model)
        self.W_k_1 = nn.Linear(d_model, d_model)
        self.W_v_1 = nn.Linear(d_model, d_model)

        self.mha_layer_1=MultiHeadAttention(d_model, n_heads)
        self.dropout_layer_1=nn.Dropout(dropout_proba)
        self.add_and_norm_1 = AddAndNorm(d_model)

        # 第二个注意力层：目标序列关注 Encoder 输出。
        self.W_q_2 = nn.Linear(d_model, d_model)
        self.W_k_2 = nn.Linear(d_model, d_model)
        self.W_v_2 = nn.Linear(d_model, d_model)

        self.mha_layer_2=MultiHeadAttention(d_model, n_heads)
        self.dropout_layer_2=nn.Dropout(dropout_proba)
        self.add_and_norm_2 = AddAndNorm(d_model)

        self.ffn_layer = PositionWiseFeedForwardNet(d_model, d_ff)
        self.dropout_layer_3=nn.Dropout(dropout_proba)
        self.add_and_norm_3 = AddAndNorm(d_model)

    def forward(self, x, encoder_output, src_mask, trg_mask):
        # 默认配置下：batch_size=48，src_seq_len<=40，trg_seq_len<=39，d_model=512。
        # x 的维度：(48, trg_seq_len, 512)
        # encoder_output 的维度：(48, src_seq_len, 512)
        # src_mask 的维度：(48, 1, 1, src_seq_len)
        # trg_mask 的维度：(48, 1, trg_seq_len, trg_seq_len)

        # 第 1 个注意力层，这里使用 trg_mask
        q_1 = self.W_q_1(x) # (48, trg_seq_len, 512)
        k_1 = self.W_k_1(x) # (48, trg_seq_len, 512)
        v_1 = self.W_v_1(x) # (48, trg_seq_len, 512)

        # trg_mask 阻止当前位置看到未来 token。
        mha_layer_1_out = self.mha_layer_1(q_1, k_1, v_1, trg_mask) # (48, trg_seq_len, 512)
        mha_layer_1_out= self.dropout_layer_1(mha_layer_1_out) # (48, trg_seq_len, 512)
        mha_layer_1_out = self.add_and_norm_1(mha_layer_1_out, x) # (48, trg_seq_len, 512)

        # 第 2 个注意力层，这里使用 src_mask
        q_2 = self.W_q_2(mha_layer_1_out) # (48, trg_seq_len, 512)
        k_2 = self.W_k_2(encoder_output) # (48, src_seq_len, 512)
        v_2 = self.W_v_2(encoder_output) # (48, src_seq_len, 512)

        # Q 来自 Decoder，K/V 来自 Encoder，这是源句和目标句交互的地方。
        mha_layer_2_out = self.mha_layer_2(q_2, k_2, v_2, src_mask) # (48, trg_seq_len, 512)
        mha_layer_2_out= self.dropout_layer_2(mha_layer_2_out) # (48, trg_seq_len, 512)
        mha_layer_2_out = self.add_and_norm_2(mha_layer_2_out, mha_layer_1_out) # (48, trg_seq_len, 512)

        # 逐位置前馈网络
        ffn_out = self.ffn_layer(mha_layer_2_out) # (48, trg_seq_len, 512)
        ffn_out= self.dropout_layer_3(ffn_out) # (48, trg_seq_len, 512)
        ffn_out = self.add_and_norm_3(ffn_out, mha_layer_2_out) # (48, trg_seq_len, 512)
        
        return ffn_out


class TransformerDecoder(nn.Module):
    """由多个 Decoder block 堆叠而成的解码器。"""

    def __init__(self, n_blocks, n_heads, d_model, d_ff, dropout_proba):
        super(TransformerDecoder, self).__init__()

        self.decoder_blocks=nn.ModuleList([TransformerDecoderBlock(d_model, n_heads, d_ff, dropout_proba) for _ in range(n_blocks)])

    def forward(self, x, encoder_output, src_mask, trg_mask):
        # 依次通过每一层 Decoder block。
        for decoder_block in self.decoder_blocks:
            x = decoder_block(x, encoder_output, src_mask, trg_mask)
        return x
