#!/bin/bash
# 晚风食堂三轮微调（Radeon Cloud W7900D 48GB，ROCm）
# 用法：在 train-pack 目录里跑：bash run.sh
# 跑完三轮，每轮的 adapter 在 adapter-<名字>/ 里，日志在 logs/ 里。
set -u
cd "$(dirname "$0")"

echo "=== 1. 装依赖（transformers / trl / peft / accelerate / modelscope / datasets）==="
pip install -q transformers trl peft accelerate modelscope datasets 2>&1 | tail -2
echo "--- 再试 bitsandbytes（装不上也没事，脚本会自动退到 bf16 LoRA）---"
pip install -q bitsandbytes 2>&1 | tail -2
python3 -c "import torch; print('torch', torch.__version__, 'cuda_available=', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"

mkdir -p logs adapter-outfits adapter-trading adapter-scripts

echo "=== 2. 第一轮：穿搭（538 训 / 62 验，1345 步）==="
python3 train.py --data data/outfits-train.jsonl --eval-data data/outfits-eval.jsonl \
  --model-source modelscope --quant auto --out adapter-outfits --max-steps 1345 --epochs 5 \
  2>&1 | tee logs/outfits.log
echo "--- 穿搭轮结束 ---"

echo "=== 3. 第二轮：交易（467 训 / 34 验，1168 步）==="
python3 train.py --data data/trading-train.jsonl --eval-data data/trading-eval.jsonl \
  --model-source modelscope --quant auto --out adapter-trading --max-steps 1168 --epochs 5 \
  2>&1 | tee logs/trading.log
echo "--- 交易轮结束 ---"

echo "=== 4. 第三轮：脚本（539 训 / 38 验，1348 步）==="
python3 train.py --data data/scripts-train.jsonl --eval-data data/scripts-eval.jsonl \
  --model-source modelscope --quant auto --out adapter-scripts --max-steps 1348 --epochs 5 \
  2>&1 | tee logs/scripts.log
echo "--- 脚本轮结束 ---"

echo "=== 全部跑完 ==="
ls -la adapter-outfits adapter-trading adapter-scripts
grep -h "SUMMARY_JSON" logs/*.log
echo "三轮的 adapter 在 adapter-outfits / adapter-trading / adapter-scripts 里。"
echo "跑完记得在控制台把实例关了（不然一直扣积分）。"
