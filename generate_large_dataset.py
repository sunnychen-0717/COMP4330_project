import json
import random

# 生成 10,000 筆隨機的問答資料
with open("train_huge.jsonl", "w", encoding="utf-8") as f:
    for i in range(10000):
        data = {
            "instruction": f"Random question number {i}?",
            "output": f"This is the answer for question {i}."
        }
        f.write(json.dumps(data) + "\n")

print("✅ 成功生成 train_huge.jsonl，包含 10,000 筆資料！")