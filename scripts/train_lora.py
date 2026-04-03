import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def main():
    # ====================== 1. 项目根目录 ======================
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # ====================== 2. 路径配置 ======================
    model_dir = "D:/hf_cache/modelscope/Qwen/Qwen2___5-3B-Instruct"

    # 第一轮训练：train.jsonl
    # 第二轮格式强化训练：改成 train_v2.jsonl
    data_path = os.path.join(base_dir, "data", "processed", "strict_format.jsonl")
    num_train_epochs = 2

    # 最终 LoRA 保存目录（和 inference.py 保持一致）
    save_dir = os.path.join(base_dir, "scripts", "models", "lora")

    print("base_dir =", base_dir)
    print("data_path =", data_path)
    print("save_dir =", save_dir)
    print("data exists =", os.path.exists(data_path))

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"训练数据不存在: {data_path}")

    # ====================== 3. 加载模型 ======================
    print(f"正在加载模型: {model_dir}")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    print("✅ 模型加载成功！")

    # ====================== 4. LoRA 配置 ======================
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ====================== 5. 加载数据 ======================
    dataset = load_dataset("json", data_files=data_path, split="train")
    print(f"✅ 数据集加载成功，共 {len(dataset)} 条")

    # ====================== 6. 数据格式化 ======================
    def format_data(example):
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "")).strip()
        output_text = str(example.get("output", "")).strip()

        if input_text:
            user_text = f"{instruction}\n{input_text}"
        else:
            user_text = instruction

        text = f"""<|im_start|>user
{user_text}<|im_end|>
<|im_start|>assistant
{output_text}<|im_end|>
"""

        tokenized = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
        )

        labels = tokenized["input_ids"].copy()
        labels = [-100 if token == tokenizer.pad_token_id else token for token in labels]
        tokenized["labels"] = labels

        return tokenized

    dataset = dataset.map(format_data, remove_columns=dataset.column_names)
    print("✅ 数据预处理完成")

    # ====================== 7. 训练参数 ======================
    os.makedirs(save_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=save_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=2,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=3,
        report_to="none",
        remove_unused_columns=False,
        optim="paged_adamw_8bit",
    )

    # ====================== 8. Trainer ======================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    print("🚀 开始训练 LoRA...")
    trainer.train()

    # ====================== 9. 保存最终 LoRA ======================
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    print(f"🎉 LoRA训练完成，已保存到: {save_dir}")


if __name__ == "__main__":
    main()