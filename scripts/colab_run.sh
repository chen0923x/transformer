#!/usr/bin/env bash
set -euo pipefail

# 在 Colab 里的用法：
#   !bash scripts/colab_run.sh train
#   !bash scripts/colab_run.sh train unofficial_single_gpu_config
#   !WANDB_MODE=online bash scripts/colab_run.sh train unofficial_single_gpu_config
#   !bash scripts/colab_run.sh app
#
# 模式：
#   train              安装依赖，修改 src/train.py 里的配置名，然后开始训练
#   app                安装依赖，下载预训练模型，然后启动 Streamlit 推理页面
#   download           安装依赖，然后只下载预训练模型和 tokenizer
#   install            只安装 Python 依赖
#
# W&B 选项：
#   WANDB_MODE=online   上传指标到 wandb.ai，可以看到 loss/BLEU/LR 曲线
#   WANDB_MODE=offline  不上传，先把 W&B 日志存在本地，以后可用 `wandb sync` 同步
#   WANDB_MODE=disabled 关闭 W&B 可视化

MODE="${1:-train}"
CONFIG_NAME="${2:-${CONFIG_NAME:-unofficial_overfit_single_gpu_config}}"
WANDB_MODE="${WANDB_MODE:-online}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"

cd "$PROJECT_DIR"

install_deps() {
  python -m pip install --upgrade pip

  # Colab 选 GPU 运行时后，通常已经自带可用的 CUDA 版 PyTorch。
  # 这里不重新安装 torch，避免把 Colab 自带的 GPU 版本覆盖掉。
  # 只安装这个项目额外需要的库。
  python -m pip install \
    "datasets" \
    "tokenizers" \
    "wandb" \
    "nltk" \
    "streamlit"
}

check_gpu() {
  python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
}

wandb_login_if_needed() {
  if [[ "$WANDB_MODE" == "online" ]]; then
    echo "当前是 W&B 在线模式。如果 Colab 提示输入 API key，就登录你的 W&B 账号。"
    python -m wandb login
  else
    echo "当前使用 WANDB_MODE=$WANDB_MODE"
  fi
}

patch_train_config() {
  python - "$CONFIG_NAME" <<'PY'
from pathlib import Path
import re
import sys

config_name = sys.argv[1]
train_path = Path("src/train.py")
text = train_path.read_text(encoding="utf-8")
updated = re.sub(
    r"config_name\s*=\s*['\"][^'\"]+['\"]",
    f"config_name='{config_name}'",
    text,
    count=1,
)
if text == updated:
    raise SystemExit("没有在 src/train.py 里找到 config_name 配置")
train_path.write_text(updated, encoding="utf-8")
print(f"当前训练配置: {config_name}")
PY
}

prepare_run_dir() {
  python - "$CONFIG_NAME" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, "src")
from config import configs

config_name = sys.argv[1]
if config_name not in configs:
    raise SystemExit(f"未知配置: {config_name}. 可用配置: {', '.join(configs)}")

cfg = configs[config_name]
run_dir = Path("runs") / cfg["RUN_NAME"]
run_dir.mkdir(parents=True, exist_ok=True)
print(f"训练输出会写到: {run_dir}")
PY
}

download_pretrained() {
  prepare_models_dir
  WANDB_MODE="$WANDB_MODE" python scripts/download_pretrained.py
}

prepare_models_dir() {
  mkdir -p models
}

run_train() {
  export WANDB_MODE
  check_gpu
  wandb_login_if_needed
  patch_train_config
  prepare_run_dir
  cd src
  python train.py
}

run_app() {
  export WANDB_MODE
  wandb_login_if_needed
  download_pretrained
  streamlit run app/inference_app.py --server.address 0.0.0.0 --server.port 8501 &
  sleep 5
  python - <<'PY'
try:
    from google.colab.output import eval_js
    print("打开这个 Colab 代理链接：")
    print(eval_js("google.colab.kernel.proxyPort(8501)"))
except Exception:
    print("Streamlit 已经在 8501 端口运行。")
    print("如果你在 Colab 里，需要用 notebook 的端口代理访问 8501。")
PY
  wait
}

case "$MODE" in
  install)
    install_deps
    ;;
  download)
    install_deps
    wandb_login_if_needed
    download_pretrained
    ;;
  train)
    install_deps
    run_train
    ;;
  app)
    install_deps
    run_app
    ;;
  *)
    echo "未知模式: $MODE"
    echo "可用模式: install, download, train, app"
    exit 1
    ;;
esac
