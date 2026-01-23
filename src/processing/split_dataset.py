import json
import random
from src.processing.parse_fullfact_jsonl import parse_multiline_json

# ========================
# 路径（按你提供的设置）
# ========================
INPUT = "fullfact_dataset/fullfact_with_reasoning.jsonl"
TRAIN = "InstructBlip/train.jsonl"
VAL   = "InstructBlip/val.jsonl"
TEST  = "InstructBlip/test.jsonl"

# 划分比例：80/10/10
SPLIT = [0.8, 0.1, 0.1]


print("Loading:", INPUT)

# ===============================
# 使用能解析多行 JSON 的函数
# ===============================
data = parse_multiline_json(INPUT)

print("Loaded records:", len(data))

# 固定随机种子，保证复现
random.seed(42)
random.shuffle(data)

n = len(data)
n_train = int(n * SPLIT[0])
n_val = int(n * SPLIT[1])

train = data[:n_train]
val   = data[n_train:n_train + n_val]
test  = data[n_train + n_val:]


# ========================
# 保存为标准 JSONL
# ========================
def save(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


save(TRAIN, train)
save(VAL, val)
save(TEST, test)

print("Saved:")
print("  train =", len(train))
print("  val   =", len(val))
print("  test  =", len(test))
