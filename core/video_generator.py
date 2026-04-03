from moviepy.editor import (
    ImageClip,
    AudioFileClip,
    CompositeVideoClip,
    concatenate_videoclips
)
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os


def create_text_image(text, width=720, height=200):
    img = Image.new("RGB", (width, height), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("simhei.ttf", 40)
    except Exception:
        font = ImageFont.load_default()

    lines = []
    line = ""
    for char in text:
        if len(line) < 20:
            line += char
        else:
            lines.append(line)
            line = char
    if line:
        lines.append(line)

    y = 20
    for l in lines:
        draw.text((20, y), l, font=font, fill=(255, 255, 255))
        y += 50

    return np.array(img)


def generate_video(frame_groups, audio_paths, texts, output_path):
    """
    frame_groups: [
        [scene1_frame_0, scene1_frame_1, ...],
        [scene2_frame_0, scene2_frame_1, ...],
        [scene3_frame_0, scene3_frame_1, ...],
    ]
    """
    scene_clips = []

    for frames, audio, text in zip(frame_groups, audio_paths, texts):
        audio_clip = AudioFileClip(audio)
        total_duration = audio_clip.duration

        if len(frames) == 0:
            continue

        per_frame_duration = total_duration / len(frames)

        frame_clips = []
        for img in frames:
            # 这里只保留最稳定的写法，不做动态 resize
            clip = ImageClip(img).set_duration(per_frame_duration)
            frame_clips.append(clip)

        image_video = concatenate_videoclips(frame_clips, method="compose")

        txt_img = create_text_image(text)
        txt_clip = (
            ImageClip(txt_img)
            .set_duration(total_duration)
            .set_position(("center", "bottom"))
        )

        scene_video = CompositeVideoClip([image_video, txt_clip]).set_audio(audio_clip)
        scene_clips.append(scene_video)

    final_video = concatenate_videoclips(scene_clips, method="compose")
    final_video.write_videofile(output_path, fps=24)

    print(f"🎬 视频已生成: {output_path}")