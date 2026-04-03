def build_image_prompt(scene):
    visual = scene["visual"]

    prompt = f"""
a photo of skscat, same cat, same character,
a brown tabby cat, fluffy fur, round face, yellow eyes,
detailed cat face, detailed eyes, detailed head, consistent facial features,
{visual},
consistent character, realistic, cinematic lighting, warm light, high detail, 4k
"""

    negative_prompt = """
blurry, low quality, bad anatomy, deformed,
multiple cats, duplicate cat, different cat,
bad face, distorted face, asymmetrical eyes, malformed head,
text, watermark, logo, cropped
"""

    return prompt.strip(), negative_prompt.strip()