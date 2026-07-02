import torch
import torch.nn as nn
from architectures.transformer_encoder_decoder import TransformerEncoderDecoder

class MachineTranslationTransformer(nn.Module):
    """面向机器翻译任务的 Transformer 封装。"""

    def __init__(self, d_model,n_blocks,src_vocab_size,trg_vocab_size,n_heads,d_ff, dropout_proba):
        super(MachineTranslationTransformer, self).__init__()

        self.transformer_encoder_decoder=TransformerEncoderDecoder(
            d_model,
            n_blocks,
            src_vocab_size,
            trg_vocab_size,
            n_heads,
            d_ff,
            dropout_proba
        )

    def _get_pad_mask(self, token_ids, pad_idx=0):
        # padding token 不应该被注意力看到。
        pad_mask= (token_ids != pad_idx).unsqueeze(-2)
        return pad_mask.unsqueeze(1) # 训练默认是 (48, 1, 1, seq_len)，推理时是 (1, 1, 1, seq_len)

    def _get_lookahead_mask(self, token_ids):
        # 下三角 mask：解码时只能看见当前位置及之前的 token。
        sz_b, len_s = token_ids.size()
        subsequent_mask = (1 - torch.triu(torch.ones((1, len_s, len_s), device=token_ids.device), diagonal=1)).bool()
        return subsequent_mask.unsqueeze(1) # 训练默认是 (48, 1, trg_seq_len, trg_seq_len)，推理时 batch_size=1

    def forward(self, src_token_ids, trg_token_ids):
        # 默认训练配置下：src_token_ids=(48, src_seq_len)，trg_token_ids=(48, trg_seq_len)。
        # src_seq_len 和原始 trg_seq_len 都不超过 40。

        # 由于 trg_token_ids 同时包含 [BOS] 和 [EOS] 标记，
        # 将其作为解码器输入时需要移除 [EOS] 标记。
        # 同理，在计算 loss 时将其作为 y 使用，需要移除 [BOS] 标记，
        # 这样也能让 y 和 y_pred 的形状匹配。

        # 移除 [EOS] 标记
        trg_token_ids=trg_token_ids[:, :-1] # (48, trg_seq_len-1)，默认最大约为 (48, 39)

        # 源序列只需要 padding mask，目标序列还需要 lookahead mask。
        src_mask = self._get_pad_mask(src_token_ids) # (48, 1, 1, src_seq_len)
        trg_mask = self._get_pad_mask(trg_token_ids) & self._get_lookahead_mask(trg_token_ids)  # (48, 1, trg_seq_len-1, trg_seq_len-1)

        return self.transformer_encoder_decoder(src_token_ids, trg_token_ids, src_mask, trg_mask)

    def preprocess(self, sentence, tokenizer):
        # 将原始文本转成模型需要的 batch token id。
        device = next(self.parameters()).device

        src_token_ids=tokenizer.encode(sentence).ids
        src_token_ids=torch.tensor(src_token_ids, dtype=torch.long).to(device)
        src_token_ids=src_token_ids.unsqueeze(0) # 转成推理批次格式：(1, src_seq_len)

        return src_token_ids

    def translate(self, sentence, tokenizer, max_tokens=100, skip_special_tokens=False):
        """使用贪心解码生成翻译结果。"""

        # 推断模型所在设备
        device = next(self.parameters()).device

        # 获取分词器的特殊标记。
        eos_id=tokenizer.token_to_id('[EOS]')
        bos_id=tokenizer.token_to_id('[BOS]')

        # 对句子进行分词。
        src_token_ids=self.preprocess(sentence, tokenizer)

        # 用 BOS 标记初始化目标序列。
        trg_token_ids=torch.LongTensor([bos_id]).unsqueeze(0).to(device) # (1, 1)

        # 获取 src mask
        src_mask=self._get_pad_mask(src_token_ids) # (1, 1, 1, src_seq_len)

        # 使用 torch.no_grad():
        # 编码结果在整个生成过程中不变，所以只计算一次。
        encoder_output=self.transformer_encoder_decoder.encode(src_token_ids, src_mask) # (1, src_seq_len, 512)

        while True:

            # 获取解码器输出。
            trg_mask=self._get_lookahead_mask(trg_token_ids)  # 也可以设为 None，但在我的配置中这样效果更好。
            decoder_output=self.transformer_encoder_decoder.decode(trg_token_ids, encoder_output, src_mask, trg_mask)

            # 找出概率最高的标记。
            softmax_output=nn.functional.log_softmax(decoder_output, dim=-1) # (1, trg_seq_len, 60000)
            softmax_output_last=softmax_output[:, -1, :] # (1, 60000)
            # 贪心策略：每一步都选择概率最高的 token。
            _, token_id=softmax_output_last.max(dim=-1) # (1,)

            # 检查标记是否为 EOS，或是否已达到最大标记数。
            if token_id.item() == eos_id or trg_token_ids.size(1) == max_tokens:
                trg_token_ids=torch.cat([trg_token_ids, token_id.unsqueeze(0)], dim=-1) # (1, trg_seq_len+1)
                break

            # 将标记添加到目标序列。
            trg_token_ids=torch.cat([trg_token_ids, token_id.unsqueeze(0)], dim=-1) # (1, trg_seq_len+1)

        # 对句子进行反分词。
        decoded_output=tokenizer.decode(trg_token_ids.squeeze(0).detach().cpu().numpy(), skip_special_tokens=skip_special_tokens)

        return decoded_output

                    
        

