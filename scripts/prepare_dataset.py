import os
import json
import random

def is_video_related(item):
    text_parts = [
        str(item.get("instruction", "")),
        str(item.get("input", "")),
        str(item.get("output", "")),
    ]
    text = " ".join(text_parts)

    keywords = [
        "视频", "短视频", "剧本", "脚本", "镜头", "画面", "场景",
        "分镜", "拍摄", "解说", "文案", "猫咪", "狗狗", "可爱风格"
    ]
    return any(k in text for k in keywords)

# 1. 定位项目根目录
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 2. 原始数据路径
input_path = os.path.join(base_dir, "data", "raw", "tigerbot-alpaca-zh-0.5m_2.json")
output_path = os.path.join(base_dir, "data", "processed", "train.jsonl")

print("正在读取文件：", input_path)

# 3. 逐行读取 JSONL
raw_data = []
with open(input_path, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            raw_data.append(item)
        except json.JSONDecodeError:
            print(f"第 {line_num} 行不是合法 JSON，已跳过")

print(f"原始数据读取完成，共 {len(raw_data)} 条")

# 4. 筛选视频相关数据
filtered = []
for item in raw_data:
    if is_video_related(item):
        filtered.append({
            "instruction": item.get("instruction", ""),
            "input": item.get("input", ""),
            "output": item.get("output", "")
        })

print(f"筛选后数据量: {len(filtered)}")

# 5. 打乱并截取
random.shuffle(filtered)
final_data = filtered[:2000]

print(f"最终用于训练的数据量: {len(final_data)}")

# 6. 保存为 jsonl
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    for item in final_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("✅ 数据集生成完成：", output_path)