import sys
import os

# ================== 修复路径 ==================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from core.parser import parse_script
from core.prompt_builder import build_image_prompt
from core.image_generator import load_pipeline, generate_first_frame, generate_next_frame
from core.tts_generator import tts
from core.video_generator import generate_video

# ================== 模型路径 ==================
model_dir = "D:/hf_cache/modelscope/Qwen/Qwen2___5-3B-Instruct"
lora_path = os.path.join(BASE_DIR, "scripts", "models", "lora")

print("BASE_DIR =", BASE_DIR)
print("lora_path =", lora_path)
print("lora exists =", os.path.exists(lora_path))

# ================== 文本模型加载（自动降级版） ==================
print("正在加载基础模型...")

TEXT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

try:
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=quant_config,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    print("✅ 4bit 文本模型加载成功")

except Exception as e:
    print("⚠️ 4bit 文本模型加载失败，自动切换到 CPU 模式")
    print("失败原因：", e)

    TEXT_DEVICE = "cpu"
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    print("✅ CPU 文本模型加载成功")

print("正在加载 LoRA...")
model = PeftModel.from_pretrained(base_model, lora_path)
model = model.merge_and_unload()

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print(f"✅ 文本模型加载完成！当前文本推理设备: {TEXT_DEVICE}\n")

# ================== 加载图像模型 ==================
txt2img_pipe, img2img_pipe = load_pipeline()

# ================== 去重 ==================
def remove_duplicate(text: str) -> str:
    parts = text.strip().split("\n\n")
    if len(parts) >= 2 and parts[0].strip() == parts[1].strip():
        return parts[0]

    half = len(text) // 2
    if text[:half].strip() in text[half:].strip():
        return text[:half]

    return text

# ================== 文本生成 ==================
def generate(text: str) -> str:
    inputs = tokenizer(text, return_tensors="pt")

    if TEXT_DEVICE == "cuda":
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True
    )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if result.startswith(text):
        result = result[len(text):].strip()

    return result

# ================== 帧动作提示 ==================
def get_motion_suffix(frame_index: int) -> str:
    motion_prompts = [
        "slightly turning head, subtle motion, natural movement",
        "slightly looking left, natural movement, subtle pose change",
        "slightly looking right, natural movement, subtle pose change",
        "slightly raising paw, subtle movement, natural pose",
        "slightly changing posture, natural movement, subtle body motion"
    ]
    return motion_prompts[frame_index % len(motion_prompts)]

# ================== 主循环 ==================
while True:
    user_input = input("请输入主题（输入 exit 退出）: ").strip()

    if user_input.lower() == "exit":
        break

    prompt = f"""
你是一个短视频脚本生成器。

请严格遵守以下规则：
1. 只输出结果，不要解释，不要开场白，不要总结。
2. 必须只有3个场景，不能出现场景4。
3. 每个场景必须包含且只包含这3行：
镜头：
画面：
旁白：
4. 禁止添加任何其他字段（如时间、人物、道具等）。
5. 禁止输出表情符号。

输出格式必须如下：

【标题】：
【时长】：10秒

【场景1】
镜头：
画面：
旁白：

【场景2】
镜头：
画面：
旁白：

【场景3】
镜头：
画面：
旁白：

现在生成：{user_input}
"""

    # ================== 1. 文本生成 ==================
    result = generate(prompt)
    result = remove_duplicate(result)

    print("\n================ AI输出 ================\n")
    print(result)

    # ================== 2. 解析 ==================
    parsed = parse_script(result)

    print("\n================ 解析结果 ================\n")
    print("标题：", parsed["title"])
    print("时长：", parsed["duration"])
    print("场景：")
    for item in parsed["scenes"]:
        print(item)

    # ================== 3. 多帧图像生成 ==================
    print("\n================ 多帧图像生成 ================\n")

    output_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    frame_groups = []
    FRAMES_PER_SCENE = 5
    GLOBAL_SEED = 42

    for i, scene in enumerate(parsed["scenes"], start=1):
        prompt_img, neg = build_image_prompt(scene)
        scene_frames = []

        print(f"\n--- 正在生成 场景{i} 的连续帧 ---")
        print("base prompt =", prompt_img)
        print("negative =", neg)

        # 本场景首帧
        first_frame_path = os.path.join(output_dir, f"scene_{i}_frame_0.png")
        generate_first_frame(
            txt2img_pipe,
            prompt_img,
            neg,
            GLOBAL_SEED,
            first_frame_path
        )
        scene_frames.append(first_frame_path)

        # 后续帧：参考本场景首帧，但加入轻微动作变化
        for j in range(1, FRAMES_PER_SCENE):
            save_path = os.path.join(output_dir, f"scene_{i}_frame_{j}.png")

            motion_suffix = get_motion_suffix(j)
            frame_prompt = f"{prompt_img}, {motion_suffix}"

            generate_next_frame(
                img2img_pipe,
                frame_prompt,
                neg,
                GLOBAL_SEED + j,
                first_frame_path,
                save_path,
                strength=0.20
            )

            scene_frames.append(save_path)

        frame_groups.append(scene_frames)

    # ================== 4. 语音生成 ==================
    print("\n================ 语音生成 ================\n")

    audio_paths = []

    for i, scene in enumerate(parsed["scenes"], start=1):
        text = scene["voice"]
        audio_path = os.path.join(output_dir, f"scene_{i}.wav")
        audio_path = tts(text, audio_path)
        audio_paths.append(audio_path)

    # ================== 5. 视频生成 ==================
    print("\n================ 视频生成 ================\n")

    texts = [scene["voice"] for scene in parsed["scenes"]]
    video_path = os.path.join(output_dir, "result.mp4")

    generate_video(frame_groups, audio_paths, texts, video_path)

    print("\n" + "=" * 60 + "\n")