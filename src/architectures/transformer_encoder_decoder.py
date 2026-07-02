import torch.nn as nn

from architectures.transformer_encoder import TransformerEncoder
from architectures.transformer_decoder import TransformerDecoder
from architectures.positional_encoding import PositionalEncoding

import math


class TransformerEncoderDecoder(nn.Module):
    """完整的 Encoder-Decoder Transformer 主体。"""

    def __init__(self,d_model, n_blocks, src_vocab_size, trg_vocab_size, n_heads, d_ff, dropout_proba):
        super(TransformerEncoderDecoder, self).__init__()
        self.dropout_proba = dropout_proba
        self.d_model=d_model

        # 编码器部分
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.src_pos_embedding= PositionalEncoding(d_model)
        self.encoder= TransformerEncoder(n_blocks, n_heads, d_model, d_ff, dropout_proba)

        # 解码器部分
        self.trg_embedding = nn.Embedding(trg_vocab_size, d_model)
        self.trg_pos_embedding= PositionalEncoding(d_model)
        self.decoder= TransformerDecoder(n_blocks, n_heads, d_model, d_ff, dropout_proba)

        # 线性映射到词表大小
        self.linear = nn.Linear(d_model, trg_vocab_size)

        # 切换为 xavier 初始化（已被证明有帮助）
        self.init_with_xavier()

        # 在两个嵌入层和 softmax 前的线性层之间共享权重
        self.src_embedding.weight = self.trg_embedding.weight
        self.linear.weight = self.trg_embedding.weight

    def encode(self, src_token_ids, src_mask):
        # 编码器部分
        # 默认配置下：src_token_ids 是 (48, src_seq_len)，词表大小 60000。
        # token id 先转成 512 维 embedding，并按论文做 sqrt(512) 缩放。
        src_embeddings = self.src_embedding(src_token_ids) * math.sqrt(self.d_model) # (48, src_seq_len, 512)
        src_embeddings = self.src_pos_embedding(src_embeddings) # (48, src_seq_len, 512)
        encoder_outputs = self.encoder(src_embeddings, src_mask) # (48, src_seq_len, 512)

        return encoder_outputs

    def decode(self, trg_token_ids, encoder_outputs, src_mask, trg_mask):
        # 解码器部分
        # 默认配置下：trg_token_ids 是 (48, trg_seq_len)，目标 token 也转成 512 维。
        trg_embeddings = self.trg_embedding(trg_token_ids) * math.sqrt(self.d_model) # (48, trg_seq_len, 512)
        trg_embeddings = self.trg_pos_embedding(trg_embeddings) # (48, trg_seq_len, 512)
        decoder_outputs = self.decoder(trg_embeddings, encoder_outputs, src_mask, trg_mask) # (48, trg_seq_len, 512)

        # 线性映射到词表大小
        linear_out = self.linear(decoder_outputs) # (48, trg_seq_len, 60000)

        return linear_out

    def forward(self, src_token_ids, trg_token_ids, src_mask, trg_mask):

        # 先编码源序列，再用目标序列和编码结果进行解码。
        encoder_outputs= self.encode(src_token_ids, src_mask) # (48, src_seq_len, 512)
        decoder_outputs= self.decode(trg_token_ids, encoder_outputs, src_mask, trg_mask) # (48, trg_seq_len, 60000)

        return decoder_outputs 

    def init_with_xavier(self):
        # 只初始化矩阵参数，跳过 bias 等一维参数。
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
