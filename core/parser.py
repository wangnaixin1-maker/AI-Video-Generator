import re
from typing import List, Dict


def clean_script(text: str) -> str:
    text = text.strip()

    prefixes = [
        "当然可以，下面是",
        "当然可以",
        "好的，下面是",
        "下面是",
    ]
    for p in prefixes:
        if text.startswith(p):
            text = text[len(p):].strip("：: \n")

    stop_markers = [
        "注意：",
        "注意:",
        "以上就是",
        "这个剧本旨在",
        "希望对你有帮助",
        "如果需要更详细",
        "---",
    ]
    for marker in stop_markers:
        if marker in text:
            text = text.split(marker, 1)[0].strip()

    return text


def extract_title(text: str) -> str:
    m = re.search(r"【标题】[:：]?\s*(.*)", text)
    return m.group(1).strip() if m else ""


def extract_duration(text: str) -> str:
    m = re.search(r"【时长】[:：]?\s*(.*)", text)
    return m.group(1).strip() if m else ""


def parse_loose_blocks(text: str) -> List[Dict]:
    scenes = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    current = None
    last_key = None

    for line in lines:
        scene_match = re.match(r"【场景\s*([0-9一二三四五六七八九十]+)】", line)
        if scene_match:
            if current:
                scenes.append(current)

            current = {
                "scene": scene_match.group(1),
                "shot": "",
                "visual": "",
                "voice": ""
            }
            last_key = None
            continue

        if current is None:
            continue

        # 如果新一轮标题/时长又冒出来，直接停止当前场景追加
        if line.startswith("【标题】") or line.startswith("【时长】"):
            last_key = None
            continue

        if line.startswith("镜头"):
            value = line.split("：", 1)[-1].split(":", 1)[-1].strip()
            current["shot"] = value
            last_key = "shot"

        elif line.startswith("画面"):
            value = line.split("：", 1)[-1].split(":", 1)[-1].strip()
            current["visual"] = value
            last_key = "visual"

        elif line.startswith("旁白"):
            value = line.split("：", 1)[-1].split(":", 1)[-1].strip()
            current["voice"] = value
            last_key = "voice"

        else:
            if last_key and line:
                current[last_key] += " " + line

    if current:
        scenes.append(current)

    # 字段兜底
    for s in scenes:
        s["shot"] = s["shot"].strip()
        s["visual"] = s["visual"].strip()
        s["voice"] = s["voice"].strip()

        # 如果画面为空，但旁白有内容，就把旁白补到画面
        if not s["visual"] and s["voice"]:
            s["visual"] = s["voice"]

        # 如果旁白为空，先用画面兜底，保证后面视频流程能继续
        if not s["voice"] and s["visual"]:
            s["voice"] = s["visual"]

        # 如果镜头为空，给默认镜头
        if not s["shot"]:
            s["shot"] = "中景"

    return scenes


def parse_script(script: str) -> Dict:
    script = clean_script(script)

    if "【标题】" in script:
        first = script.find("【标题】")
        script = script[first:]

    # 如果后面又重复出现标题，只保留第一段
    second_title = script.find("【标题】", 1)
    if second_title != -1:
        script = script[:second_title].strip()

    title = extract_title(script)
    duration = extract_duration(script)

    scenes = parse_loose_blocks(script)

    return {
        "title": title,
        "duration": duration,
        "scenes": scenes
    }