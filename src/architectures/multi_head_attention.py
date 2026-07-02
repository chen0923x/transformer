import torch 
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    """缩放点积注意力：softmax(QK^T / sqrt(d_head))V。"""

    def __init__(self, d_head):
        super(ScaledDotProductAttention, self).__init__()

        self.d_head = d_head

        # 可选 dropout（论文中未提及）
        self.attention_dropout = nn.Dropout(p=0.1)

    def forward(self, q, k, v, mask=None):
        # 默认配置下：batch_size=48，n_heads=8，d_head=512/8=64。
        # q、k、v 的维度：(48, 8, seq_len, 64)

        # 计算每个 query 对所有 key 的相似度分数。
        attention_weights = torch.matmul(q, k.transpose(-2, -1))  # (48, 8, seq_len, seq_len)
        scaled_attention_weights = attention_weights / math.sqrt(self.d_head)  # (48, 8, seq_len, seq_len)

        if mask is not None:
            # mask 为 0 的位置不参与注意力分配。
            scaled_attention_weights = scaled_attention_weights.masked_fill(mask == 0, float('-inf')) # (48, 8, seq_len, seq_len)

        # 在最后一个维度上应用 softmax，该维度对应每个 key 的注意力权重
        scaled_attention_weights = nn.functional.softmax(scaled_attention_weights, dim=-1) # (48, 8, seq_len, seq_len)

        # 可选 dropout（论文中未提及）
        scaled_attention_weights = self.attention_dropout(scaled_attention_weights) # (48, 8, seq_len, seq_len)

        weighted_v = torch.matmul(scaled_attention_weights, v) # (48, 8, seq_len, 64)

        return weighted_v


class MultiHeadAttention(nn.Module):
    """多头注意力：拆成多个 head 并行计算，再拼回 d_model。"""

    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()

        self.n_heads= n_heads

        assert d_model % n_heads == 0
        self.d_head = d_model // n_heads

        self.dot_product_attention_layer= ScaledDotProductAttention(self.d_head)

        self.W_0 = nn.Linear(d_model, d_model)

    def _split_into_heads(self, q,k,v):
        # 将 d_model=512 拆成 n_heads=8 个 d_head=64，方便多头并行计算。
        q= q.view(q.size(0), q.size(1), self.n_heads, self.d_head) # (48, seq_len, 8, 64)
        k= k.view(k.size(0), k.size(1), self.n_heads, self.d_head) # (48, seq_len, 8, 64)
        v= v.view(v.size(0), v.size(1), self.n_heads, self.d_head) # (48, seq_len, 8, 64)

        q= q.transpose(1,2) # (48, 8, seq_len, 64)
        k= k.transpose(1,2) # (48, 8, seq_len, 64)
        v= v.transpose(1,2) # (48, 8, seq_len, 64)

        return q,k,v

    def _concatenate_heads(self,attention_output):
        # 将 8 个 head 的结果重新拼接回 d_model=512 维度。
        attention_output = attention_output.transpose(1,2).contiguous() # (48, seq_len, 8, 64)
        attention_output = attention_output.view(attention_output.size(0), attention_output.size(1), -1) # (48, seq_len, 512)

        return attention_output

    def forward(self, q, k, v, mask=None):
        q,k,v= self._split_into_heads(q,k,v) # (48, 8, seq_len, 64)
        attention_output = self.dot_product_attention_layer(q, k, v, mask) # (48, 8, seq_len, 64)
        attention_output = self._concatenate_heads(attention_output) # (48, seq_len, 512)

        # 最后一层线性变换用于混合各个 head 的信息。
        attention_output = self.W_0(attention_output) # (48, seq_len, 512)

        return attention_output 
