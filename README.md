# Attention Is All You Need 论文实现

这是我从零实现的原始 Transformer 架构，参考论文为：[Vaswani, Ashish, et al. "Attention is all you need." Advances in neural information processing systems. 2017.](https://arxiv.org/abs/1706.03762)

<a href=https://arxiv.org/pdf/1706.03762.pdf>
  <p align="center">
    <img width="540" height="700" src="https://user-images.githubusercontent.com/57716666/143226016-e184793b-a0c8-443c-b2c0-8f034eb82d93.jpg">
  </p>
</a>

## 目录
* [关于](#关于)
* [安装配置](#安装配置)
  * [环境](#环境)
  * [预训练模型](#预训练模型)
* [使用方法](#使用方法)
  * [训练](#训练)
  * [推理](#推理)
* [数据](#数据)
* [架构](#架构)
* [Weights and Biases 日志](#weights-and-biases-日志)
* [引用](#引用)
* [许可证](#许可证)

# 关于
*"我们提出了一种新的简单网络架构 Transformer，它完全基于注意力机制，摒弃了循环和卷积。" - 摘要*  
  
Transformer 是神经网络架构中的一项突破性进展，极大改变了 NLP 以及更多领域能完成的任务。举几个例子，可以看看 [BERT 在 Google 搜索中的应用](https://blog.google/products/search/search-language-understanding-bert/)，以及 GPT 在 [Github Copilot](https://copilot.github.com/) 中的应用。这些架构都是对这篇开创性论文中原始 Transformer 架构的升级。**本仓库的目标是在阅读论文时提供一个容易跟随和理解的实现。环境配置较简单，并且为了学习目的，所有内容都可以在 CPU 上运行。**

✓ 高度可自定义的配置和训练循环  
✓ 可在 CPU 和 GPU 上运行  
✓ 集成 W&B，用于详细记录各类指标  
✓ 提供预训练模型及其训练细节  
✓ 梯度累积  
✓ 标签平滑  
✓ BPE 和 WordLevel 分词器  
✓ 动态批处理  
✓ 批量数据集处理  
✓ 训练过程中计算 BLEU 分数  
✓ 记录架构中每一步的维度  
✓ 每个 epoch 后展示一个样例的翻译进展  
✓ 教程 notebook

# 安装配置

## 环境
使用 Miniconda/Anaconda：
1. `cd path_to_repo`
2. `conda env create`
3. `conda activate attention-is-all-you-need-paper`

***注意**：根据你的 GPU 情况，可能需要将 cudatoolkit 切换到 10.2 版本。*

## 预训练模型
运行下面的命令下载预训练模型和分词器：
```
python scripts/download_pretrained.py
```
***注意**：如果 wandb 设置提示你选择，请选择选项 3。*

你可以在这个 [项目链接](https://wandb.ai/bkoch4142/attention-is-all-you-need-paper/runs/1rbhz2as?workspace=user-bkoch4142) 查看预训练模型的所有信息和结果。

# 使用方法

## 训练
开始训练前，你可以在 `src/config.py` 这一个文件中**选择已有配置，或者创建自己的配置**。可自定义参数按类别整理如下：

- **运行**：
   - RUN_NAME - 训练 run 的名称
   - RUN_DESCRIPTION - 训练 run 的描述
   - RUNS_FOLDER_PTH - 训练 run 的保存位置
- **数据**：
   - DATASET_SIZE - 希望从 WMT14 en-de 数据集中使用的样本数量（最大 4,500,000）
   - TEST_PROPORTION - 测试集比例
   - MAX_SEQ_LEN - 允许的最大序列长度
   - VOCAB_SIZE - 词表大小（合适的取值取决于分词器）
   - TOKENIZER_TYPE - `'wordlevel'` 或 `'bpe'`
- **训练**：
   - BATCH_SIZE - 批大小
   - GRAD_ACCUMULATION_STEPS - 优化参数前，需要累积多少个 batch 的梯度
   - WORKER_COUNT - dataloader 中使用的 worker 数量
   - EPOCHS - epoch 数量
- **优化器**：
   - BETAS - Adam 的 beta 参数
   - EPS - Adam 的 eps 参数
- **学习率调度器**：
   - N_WARMUP_STEPS - 学习率调度器使用的 warmup step 数量
- **模型**：
   - D_MODEL - 模型维度
   - N_BLOCKS - encoder 和 decoder block 的数量
   - N_HEADS - Multi-Head Attention 中 head 的数量
   - D_FF - Position Wise Feed Forward 网络的维度
   - DROPOUT_PROBA - dropout 概率
- **其他**：
   - DEVICE - `'gpu'` 或 `'cpu'`
   - MODEL_SAVE_EPOCH_CNT - 每隔多少个 epoch 保存一次模型 checkpoint
   - LABEL_SMOOTHING - 是否使用标签平滑

决定配置后，**修改 `train.py` 中的 config_name**，然后运行：
```
$ cd src
$ python train.py
```

## 推理
推理部分使用 [Streamlit](https://streamlit.io/) 创建了一个可以在浏览器中运行的简单应用。请先训练模型或下载预训练模型。这个应用会在 `model` 目录中查找模型和分词器 checkpoint。
```
$ streamlit run app/inference_app.py
```

https://user-images.githubusercontent.com/57716666/144402132-37566499-f79e-4828-857a-2c2b820f2094.mp4

# 数据

本项目使用与论文相同的 WMT 2014 数据进行英译德任务。数据集包含大约 4,500,000 个句子对，但如果你想降低规模、更快看到一些结果，也可以手动指定数据集大小。**训练启动时，数据集会被自动下载、预处理、分词，并创建 dataloader。** 此外，项目使用自定义 batch sampler 进行动态批处理，并把长度相近的句子 padding 到一起，从而加快训练速度。HuggingFace datasets 和 tokenizers 用于快速完成这些处理。

# 架构

论文中提出的原始 Transformer 架构由 encoder 和 decoder 两部分组成，这是为了匹配机器翻译这种 seq2seq 问题。也存在 encoder-only（例如 BERT）和 decoder-only（例如 GPT）的 Transformer 架构，但这里不会覆盖这些内容。一般来说，Transformer 的一个重要特点是可以并行处理序列，而 RNN 缺少这种能力。这里的核心组成是 [attention mechanism](https://arxiv.org/abs/1409.0473)，它可以创建经过修改的词表示（attention representation），并在表示一个词时考虑它和序列中其他词之间的关系。例如，单词 "bank" 在 "river bank" 中表示河岸，而在另一些语境中可以表示金融机构。我们对一个词的理解不同，它的表示也应该不同。这突破了传统词嵌入的限制。

<a>
  <p align="center">
    <img width="400" height="600" src="other/transformer_architecture.jpg" style='border:8px solid #bfbfbf'>
  </p>
</a>

**如果想详细了解架构实现，请查看 `notebooks/tutorial.ipynb`。**

## Weights and Biases 日志
[Weights and Biases](https://wandb.ai/site) 是一个非常强大的 MLOps 工具。我将它集成到本项目中，用于在训练时自动提供很有用的日志和可视化。实际上，你可以通过这个 [项目链接](https://wandb.ai/bkoch4142/attention-is-all-you-need-paper/runs/1rbhz2as?workspace=user-bkoch4142) 查看预训练模型的训练过程。所有日志和可视化都会实时同步到云端。

![](other/logs_example.jpg)

开始训练时，会出现下面的提示：
```
wandb: (1) Create W&B account
wandb: (2) Use an existing W&B account
wandb: (3) Don't visualize my results
wandb: Enter your choice: 
```

如果要创建可视化并同步到云端，你需要一个 **W&B 账号**。创建账号并使用它不会超过一分钟，而且是免费的。如果不想可视化结果，请选择选项 3。

## 引用
如果你想引用这个仓库，请使用下面的 bibtex：
```
@misc{Koch2021attentionisallyouneed,
  author = {Koch, Brando},
  title = {attention-is-all-you-need},
  year = {2021},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/brandokoch/attention-is-all-you-need-paper}},
}
```

## 许可证
本仓库使用 MIT License。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/bkoch4142/attention-is-all-you-need-paper/blob/master/LICENSE)
