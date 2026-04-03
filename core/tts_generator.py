import asyncio
import os
import re
import subprocess
import tempfile

import edge_tts
import imageio_ffmpeg

VOICE = "zh-CN-XiaoyiNeural"


def clean_tts_text(text: str) -> str:
    """
    清洗 TTS 文本：
    1. 去掉首尾空白
    2. 如果只剩标点/空串，给一个兜底文本
    """
    if text is None:
        return "这是一段视频画面。"

    text = str(text).strip()

    # 去掉多余空白
    text = re.sub(r"\s+", " ", text)

    # 如果为空
    if not text:
        return "这是一段视频画面。"

    # 如果去掉中文英文标点后没有有效字符，也认为无效
    pure_text = re.sub(r"[，。！？；：、“”‘’（）()【】《》…,.!?;:\-—_~·\s]", "", text)
    if not pure_text:
        return "这是一段视频画面。"

    return text


async def generate_mp3(text: str, output_mp3: str):
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(output_mp3)


def tts(text: str, output_path: str):
    """
    先用 edge-tts 生成临时 mp3，
    再用 ffmpeg 转成标准 wav，避免 MoviePy 读 duration 失败。
    同时对空文本、纯标点文本做兜底。
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 最终强制输出标准 wav
    if not output_path.lower().endswith(".wav"):
        output_path = os.path.splitext(output_path)[0] + ".wav"

    text = clean_tts_text(text)

    # 临时 mp3 文件
    temp_dir = tempfile.gettempdir()
    temp_mp3 = os.path.join(temp_dir, "edge_tts_temp.mp3")

    # 最多重试 3 次
    last_error = None
    for attempt in range(3):
        try:
            # 1) 生成 mp3
            asyncio.run(generate_mp3(text, temp_mp3))

            # 检查是否真的生成了音频文件
            if not os.path.exists(temp_mp3) or os.path.getsize(temp_mp3) == 0:
                raise RuntimeError("edge-tts 没有生成有效的 mp3 文件。")

            # 2) 用 ffmpeg 转成标准 wav
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            cmd = [
                ffmpeg_exe,
                "-y",
                "-i", temp_mp3,
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                output_path
            ]

            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            # 3) 删除临时 mp3
            if os.path.exists(temp_mp3):
                os.remove(temp_mp3)

            print(f"🔊 语音生成: {output_path} | 文本: {text}")
            return output_path

        except Exception as e:
            last_error = e
            print(f"⚠️ 第 {attempt + 1} 次 TTS 失败: {e}")

            if os.path.exists(temp_mp3):
                try:
                    os.remove(temp_mp3)
                except Exception:
                    pass

    # 兜底：如果 3 次都失败，生成一个极短静音 wav，保证后续视频流程不断
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi",
        "-i", "anullsrc=r=16000:cl=mono",
        "-t", "1",
        "-acodec", "pcm_s16le",
        output_path
    ]
    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    print(f"⚠️ TTS 连续失败，已生成静音占位音频: {output_path}")
    print(f"最后一次错误: {last_error}")
    return output_path