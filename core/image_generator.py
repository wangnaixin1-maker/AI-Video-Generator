import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from modelscope import snapshot_download
from peft import PeftModel

# ================== 角色 LoRA 路径 ==================
ROLE_LORA_DIR = r"D:\PycharmProjects\AI-Mvvie-Script-Generator\AI_ROLE_LORA\output\skscat_lora"


def load_pipeline():
    print("🚀 正在从 ModelScope 下载/加载 Stable Diffusion 模型...")

    model_dir = snapshot_download(
        "AI-ModelScope/stable-diffusion-v1-5",
        cache_dir="D:/AI_MODELS"
    )

    print("基础模型路径:", model_dir)
    print("角色 LoRA 路径:", ROLE_LORA_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    txt2img_pipe = StableDiffusionPipeline.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        safety_checker=None
    )

    img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        safety_checker=None
    )

    # ================== 加载角色 LoRA 到 UNet ==================
    txt2img_pipe.unet = PeftModel.from_pretrained(
        txt2img_pipe.unet,
        ROLE_LORA_DIR
    )
    txt2img_pipe.unet = txt2img_pipe.unet.merge_and_unload()

    img2img_pipe.unet = PeftModel.from_pretrained(
        img2img_pipe.unet,
        ROLE_LORA_DIR
    )
    img2img_pipe.unet = img2img_pipe.unet.merge_and_unload()

    if device == "cuda":
        txt2img_pipe = txt2img_pipe.to("cuda")
        img2img_pipe = img2img_pipe.to("cuda")

        txt2img_pipe.enable_attention_slicing()
        txt2img_pipe.enable_vae_slicing()
        txt2img_pipe.enable_sequential_cpu_offload()

        img2img_pipe.enable_attention_slicing()
        img2img_pipe.enable_vae_slicing()
        img2img_pipe.enable_sequential_cpu_offload()

    print("✅ SD模型 + 角色 LoRA 加载完成")
    return txt2img_pipe, img2img_pipe


def generate_first_frame(pipe, prompt, negative_prompt, seed, save_path):
    print(f"🎨 生成首帧: seed={seed}, prompt={prompt}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(seed)

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=512,
        width=512,
        num_inference_steps=15,
        guidance_scale=6.0,
        generator=generator
    ).images[0]

    image.save(save_path)
    print(f"✅ 首帧已保存: {save_path}")
    return save_path


def generate_next_frame(
    pipe,
    prompt,
    negative_prompt,
    seed,
    init_image_path,
    save_path,
    strength=0.16
):
    print(f"🎞️ 生成后续帧: seed={seed}, strength={strength}, init={init_image_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(seed)

    init_image = Image.open(init_image_path).convert("RGB").resize((512, 512))

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=init_image,
        strength=strength,
        num_inference_steps=12,
        guidance_scale=5.5,
        generator=generator
    ).images[0]

    image.save(save_path)
    print(f"✅ 后续帧已保存: {save_path}")
    return save_path