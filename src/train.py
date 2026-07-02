import os
from logging import log

import torch
import torch.nn as nn
import torch.optim as optim

import wandb
from config import configs
from learner import Learner
from scheduler import CustomScheduler
from dataset import get_translation_dataloaders
from callbacks import CheckpointSaver, MoveToDeviceCallback, TrackLoss, TrackExample, TrackBleu
from architectures.machine_translation_transformer import MachineTranslationTransformer

# 初始化配置
import wandb
from config import configs
config_name='unofficial_single_gpu_config' # 修改这里以切换配置
wandb.init(config=configs[config_name],project="attention-is-all-you-need-paper")

# 配置日志
from utils.logconf import logging
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

# 设置随机数生成器的种子
import torch
torch.manual_seed(0)
import random
random.seed(0)
import numpy as np
np.random.seed(0)


class TrainingApp:
    def __init__(self):

        log.info('----- Training Started -----')

        # 设备处理
        if wandb.config.DEVICE=='gpu':
            if not torch.cuda.is_available():
                raise ValueError('GPU is not available.')
            self.device = 'cuda'
            log.info(f'Device name is {torch.cuda.get_device_name()}')
        else:
            log.info(f'Device name is CPU')
            self.device='cpu'

    def main(self):

        train_dl, val_dl = get_translation_dataloaders(
            dataset_size=wandb.config.DATASET_SIZE,
            vocab_size=wandb.config.VOCAB_SIZE,
            tokenizer_save_pth=os.path.join(wandb.config.RUNS_FOLDER_PTH,wandb.config.RUN_NAME,'tokenizer.json'),
            tokenizer_type=wandb.config.TOKENIZER_TYPE,
            batch_size=wandb.config.BATCH_SIZE,
            report_summary=True,
            max_seq_len=wandb.config.MAX_SEQ_LEN,
            test_proportion=wandb.config.TEST_PROPORTION,
        )

        model = MachineTranslationTransformer(
            d_model=wandb.config.D_MODEL,
            n_blocks=wandb.config.N_BLOCKS,
            src_vocab_size=wandb.config.VOCAB_SIZE,
            trg_vocab_size=wandb.config.VOCAB_SIZE,
            n_heads=wandb.config.N_HEADS,
            d_ff=wandb.config.D_FF,
            dropout_proba=wandb.config.DROPOUT_PROBA
        )

        loss_func = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1, reduction='mean')

        optimizer = optim.Adam(model.parameters(), betas=wandb.config.BETAS, eps=wandb.config.EPS)
        scheduler=CustomScheduler(optimizer, wandb.config.D_MODEL, wandb.config.N_WARMUP_STEPS)
        
        # # 上面的学习率调度器效果很大程度上受数据集和 batch size 影响，
        # # 也可以改用下面的配置，它在过拟合配置中通常表现更好。
        # optimizer = optim.Adam(model.parameters(), lr=0.00001, betas=wandb.config.BETAS, eps=wandb.config.EPS)
        # scheduler=optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.0005, epochs=wandb.config.EPOCHS, steps_per_epoch=len(train_dl), pct_start=0.3)
        
        cbs = [
            MoveToDeviceCallback(),
            TrackLoss(),
            TrackExample(),
            TrackBleu(),
            CheckpointSaver(epoch_cnt=wandb.config.MODEL_SAVE_EPOCH_CNT,),
            ]
        
        wandb.watch(model, log_freq=1000)
        learner = Learner(model,
                          train_dl,
                          val_dl,
                          loss_func,
                          cbs,
                          optimizer,
                          scheduler,
                          self.device)

        learner.fit(wandb.config.EPOCHS)

        
if __name__ == "__main__":
    TrainingApp().main()
