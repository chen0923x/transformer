unofficial_single_gpu_config=dict(
    # 运行配置：
    RUN_NAME='unofficial_single_gpu_run',
    RUN_DESCRIPTION='Default run on GPU, 10GB of VRAM needed for this.',
    RUNS_FOLDER_PTH='../runs',
    # 数据配置：
    DATASET_SIZE=300000,
    TEST_PROPORTION=0.001,
    MAX_SEQ_LEN=40,
    VOCAB_SIZE=60000,
    TOKENIZER_TYPE='wordlevel', # 'wordlevel' 或 'bpe
    # 训练配置：
    BATCH_SIZE=48, 
    GRAD_ACCUMULATION_STEPS=2048//48,
    WORKER_COUNT=10,
    EPOCHS=100,
    # 优化器配置：
    BETAS=(0.9, 0.98),
    EPS=1e-9,
    # 学习率调度器配置：
    N_WARMUP_STEPS=4000, 
    # 模型配置：
    D_MODEL=512,
    N_BLOCKS=6,
    N_HEADS=8,
    D_FF=2048,
    DROPOUT_PROBA=0.1,
    # 其他：
    MODEL_SAVE_EPOCH_CNT=10,
    DEVICE='gpu',
    LABEL_SMOOTHING=0.1,
)

unofficial_overfit_single_gpu_config=dict(
    # 运行配置：
    RUN_NAME='unofficial_overfit_gpu_run',
    RUN_DESCRIPTION="""
        This run is for testing can the model overfit a single example.
        This is useful when debugging.
        For better results change the scheduler in train.py.
    """,
    RUNS_FOLDER_PTH='../runs',
    # 数据配置：
    DATASET_SIZE=2, 
    TEST_PROPORTION=0.5,
    MAX_SEQ_LEN=100,
    VOCAB_SIZE=100,
    TOKENIZER_TYPE='wordlevel', # 'wordlevel' 或 'bpe
    # 训练配置：
    BATCH_SIZE=1, 
    GRAD_ACCUMULATION_STEPS=1,
    WORKER_COUNT=10,
    EPOCHS=1000,
    # 优化器配置：
    BETAS=(0.9, 0.98),
    EPS=1e-9,
    # 学习率调度器配置：
    N_WARMUP_STEPS=4000, 
    D_MODEL=512,
    N_BLOCKS=6,
    N_HEADS=8,
    D_FF=2048,
    DROPOUT_PROBA=0.1,
    # 其他：
    MODEL_SAVE_EPOCH_CNT=1000,
    DEVICE='gpu',
    LABEL_SMOOTHING=0.1,
)
 
unofficial_overfit_cpu_config=dict(
    # 运行配置：
    RUN_NAME='unofficial_overfit_cpu_run',
    RUN_DESCRIPTION="""
        This run is for testing can the model overfit a single example.
        It is useful when debugging.
        For better results change the scheduler in train.py.
        """,
    RUNS_FOLDER_PTH='../runs',
    # 数据配置：
    DATASET_SIZE=2,
    TEST_PROPORTION=0.5,
    MAX_SEQ_LEN=100,
    VOCAB_SIZE=100,
    TOKENIZER_TYPE='wordlevel', # 'wordlevel' 或 'bpe
    # 训练配置：
    BATCH_SIZE=1, 
    GRAD_ACCUMULATION_STEPS=1,
    WORKER_COUNT=10,
    EPOCHS=1000,
    # 优化器配置：
    BETAS=(0.9, 0.98),
    EPS=1e-9,
    # 学习率调度器配置：
    N_WARMUP_STEPS=4000,
    # 模型配置：
    D_MODEL=512,
    N_BLOCKS=6,
    N_HEADS=8,
    D_FF=2048,
    DROPOUT_PROBA=0.1,
    # 其他：
    MODEL_SAVE_EPOCH_CNT=1000,
    DEVICE='cpu',
    LABEL_SMOOTHING=0.1,
)

configs={
    'unofficial_single_gpu_config': unofficial_single_gpu_config,
    'unofficial_overfit_single_gpu_config': unofficial_overfit_single_gpu_config,
    'unofficial_overfit_cpu_config': unofficial_overfit_cpu_config,
}
