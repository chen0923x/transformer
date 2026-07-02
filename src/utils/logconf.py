import logging
import logging.handlers
import os
import wandb


root_logger = logging.getLogger()

# 一些库会尝试添加自己的根日志处理器。
# 这里将它们清除掉
for handler in list(root_logger.handlers):
    root_logger.removeHandler(handler)

# 选择日志格式
logfmt_str = "%(asctime)s %(levelname)-8s pid:%(process)d %(name)s:%(lineno)03d:%(funcName)s    %(message)s"

# 创建控制台处理器
c_handler = logging.StreamHandler()
c_handler.setLevel(logging.DEBUG)
c_format=logging.Formatter(logfmt_str)
c_handler.setFormatter(c_format)

# 创建文件处理器
os.makedirs(os.path.join(wandb.config.RUNS_FOLDER_PTH,wandb.config.RUN_NAME), exist_ok=True)
log_pth=os.path.join(wandb.config.RUNS_FOLDER_PTH,wandb.config.RUN_NAME,'log.txt')
f_handler = logging.FileHandler(log_pth)
f_handler.setLevel(logging.DEBUG)
f_format=logging.Formatter(logfmt_str)
f_handler.setFormatter(f_format)

# 将处理器添加到日志记录器
root_logger.addHandler(c_handler)
root_logger.addHandler(f_handler)
