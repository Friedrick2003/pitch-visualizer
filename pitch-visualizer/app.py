"""
The Pitch Visualizer — From Words to Storyboard
Challenge 2: Ingests narrative text → decomposes into scenes →
             engineers prompts via Claude LLM → generates images → renders storyboard
"""

import os
import re
import json
import uuid
import base64
import requests
from flask import Flask, render_template, request, jsonify, send_from_directory
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# Optional NLP imports
# ─────────────────────────────────────────────────────────────
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
    NLTK_AVAILABLE = True
except Exception:
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        NLTK_AVAILABLE = True
    except Exception:
        NLTK_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# API Keys - set via environment variables
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
STABILITY_API_KEY = os.environ.get("STABILITY_API_KEY", "")
OPENAI_API_KEY    = os.environ.get("OPENAI_API_KEY", "")

# ─────────────────────────────────────────────────────────────
# VISUAL STYLE PROFILES
# ─────────────────────────────────────────────────────────────
STYLE_PROFILES = {
    "cinematic": {
        "label": "Cinematic",
        "emoji": "🎬",
        "suffix": "cinematic photography, anamorphic lens, dramatic lighting, golden hour, film grain, shallow depth of field, ultra-realistic, 8k resolution",
        "negative": "cartoon, anime, illustration, painting, low quality",
        "color_grade": "warm tones, teal and orange color grade"
    },
    "digital_art": {
        "label": "Digital Art",
        "emoji": "🎨",
        "suffix": "vibrant digital art, concept art, artstation trending, detailed illustration, professional digital painting, dramatic composition, vivid colors",
        "negative": "photograph, blurry, low quality, amateur",
        "color_grade": "rich saturated palette"
    },
    "corporate": {
        "label": "Corporate Clean",
        "emoji": "💼",
        "suffix": "professional corporate photography, clean modern office environment, bright natural lighting, business environment, stock photo quality, sharp focus",
        "negative": "dark, grungy, fantasy, sci-fi, distorted",
        "color_grade": "clean neutral tones, professional palette"
    },
    "comic": {
        "label": "Comic / Graphic Novel",
        "emoji": "💥",
        "suffix": "graphic novel style, bold comic book art, cel shading, strong outlines, dynamic composition, vibrant flat colors, Marvel/DC style illustration",
        "negative": "photograph, realistic, blurry, watercolor",
        "color_grade": "bold primary colors, high contrast"
    },
    "watercolor": {
        "label": "Watercolor",
        "emoji": "🖌️",
        "suffix": "soft watercolor painting, artistic brushstrokes, pastel palette, dreamy impressionistic style, fine art illustration, hand-painted texture",
        "negative": "photograph, digital, sharp, dark, grungy",
        "color_grade": "soft pastels, translucent washes"
    },
    "noir": {
        "label": "Noir / Dramatic",
        "emoji": "🌑",
        "suffix": "film noir, black and white photography, dramatic chiaroscuro lighting, deep shadows, moody atmosphere, high contrast monochrome, cinematic tension",
        "negative": "colorful, bright, cheerful, cartoon",
        "color_grade": "monochrome, deep blacks, stark whites"
    }
}

# ─────────────────────────────────────────────────────────────
# NARRATIVE SEGMENTATION
# ─────────────────────────────────────────────────────────────
def segment_narrative(text: str, max_scenes: int = 6) -> list[dict]:
    """
    Break narrative into scenes using NLP sentence tokenization.
    Groups short sentences together for better visual balance.
    """
    text = text.strip()

    # Try NLTK tokenization
    if NLTK_AVAILABLE:
        try:
            sentences = nltk.sent_tokenize(text)
        except Exception:
            sentences = _fallback_split(text)
    else:
        sentences = _fallback_split(text)

    # Filter empty
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    # Group very short sentences together
    scenes = []
    buffer = ""
    for sent in sentences:
        if buffer and len(buffer) > 80:
            scenes.append(buffer.strip())
            buffer = sent
        else:
            buffer = (buffer + " " + sent).strip() if buffer else sent

    if buffer:
        scenes.append(buffer.strip())

    # Cap at max_scenes
    if len(scenes) > max_scenes:
        # Merge excess into last scene
        scenes = scenes[:max_scenes - 1] + [" ".join(scenes[max_scenes - 1:])]

    # Ensure minimum 3 scenes
    if len(scenes) < 3 and len(scenes) > 0:
        # Split the longest scene
        scenes = _ensure_min_scenes(scenes, 3)

    return [{"id": i + 1, "text": s} for i, s in enumerate(scenes)]


def _fallback_split(text: str) -> list[str]:
    """Split on sentence-ending punctuation."""
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def _ensure_min_scenes(scenes: list, min_count: int) -> list:
    """Split longest scenes until we have enough."""
    while len(scenes) < min_count:
        longest_idx = max(range(len(scenes)), key=lambda i: len(scenes[i]))
        longest = scenes[longest_idx]
        mid = len(longest) // 2
        # Find nearest space to mid
        split_at = longest.rfind(' ', 0, mid) or mid
        left = longest[:split_at].strip()
        right = longest[split_at:].strip()
        if left and right:
            scenes = scenes[:longest_idx] + [left, right] + scenes[longest_idx + 1:]
        else:
            break
    return scenes


# ─────────────────────────────────────────────────────────────
# LLM PROMPT ENGINEER (Claude)
# ─────────────────────────────────────────────────────────────
def engineer_prompts_with_llm(scenes: list[dict], style: str, full_narrative: str) -> list[dict]:
    """
    Use Claude to transform plain scene text into rich visual image prompts.
    Returns scenes with an added 'prompt' field.
    """
    if not ANTHROPIC_AVAILABLE or not ANTHROPIC_API_KEY:
        return engineer_prompts_fallback(scenes, style)

    style_info = STYLE_PROFILES.get(style, STYLE_PROFILES["cinematic"])
    scenes_json = json.dumps([{"id": s["id"], "text": s["text"]} for s in scenes], indent=2)

    system_prompt = """You are a world-class visual director and prompt engineer for AI image generation. 
Your task is to transform narrative text segments into highly detailed, visually rich image generation prompts.

Rules:
- Each prompt must be 40-80 words of vivid visual description
- Focus on: composition, lighting, mood, key subjects, setting, action
- NEVER mention brand names or copyrighted characters
- Keep visual style consistent across all panels (same world, same characters)
- Describe characters by appearance (clothing, posture, expression) NOT by name
- Each scene should feel like a movie frame or illustration panel
- Include a brief "scene_title" (3-5 words max) for each scene
- Respond ONLY with valid JSON array, no other text"""

    user_prompt = f"""Full narrative for context:
"{full_narrative}"

Style to apply: {style_info['label']} — {style_info['suffix']}

Transform these {len(scenes)} scenes into image prompts:
{scenes_json}

Return a JSON array:
[
  {{
    "id": 1,
    "scene_title": "Brief Scene Title",
    "prompt": "Detailed visual image generation prompt here..."
  }},
  ...
]"""

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": user_prompt}],
            system=system_prompt
        )
        raw = response.content[0].text.strip()
        # Strip markdown fences if present
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'\s*```$', '', raw, flags=re.MULTILINE)
        engineered = json.loads(raw)

        # Merge back
        eng_map = {item["id"]: item for item in engineered}
        for scene in scenes:
            eng = eng_map.get(scene["id"], {})
            scene["scene_title"] = eng.get("scene_title", f"Scene {scene['id']}")
            base_prompt = eng.get("prompt", scene["text"])
            # Append style suffix + color grade for consistency
            scene["prompt"] = f"{base_prompt}, {style_info['suffix']}, {style_info['color_grade']}"
            scene["negative_prompt"] = style_info["negative"]

        return scenes

    except Exception as e:
        print(f"Claude prompt engineering failed: {e}")
        return engineer_prompts_fallback(scenes, style)


def engineer_prompts_fallback(scenes: list[dict], style: str) -> list[dict]:
    """
    Rule-based prompt engineering when LLM is unavailable.
    Enriches the original text with visual descriptors.
    """
    style_info = STYLE_PROFILES.get(style, STYLE_PROFILES["cinematic"])

    # Visual enhancement patterns
    location_cues = {
        "office": "modern open-plan office with floor-to-ceiling windows",
        "meeting": "sleek glass-walled conference room",
        "home": "warm contemporary living space with natural light",
        "city": "bustling urban cityscape at golden hour",
        "team": "diverse group of professionals gathered together",
        "customer": "satisfied client in a bright modern setting",
        "product": "premium product showcase with professional lighting",
        "data": "holographic data visualization in a futuristic interface",
        "success": "triumphant moment with warm celebratory lighting",
        "problem": "tense atmosphere, dramatic shadows, concerned expressions",
        "solution": "breakthrough moment, bright revealing light, hopeful atmosphere",
        "growth": "upward trajectory visualization, expanding horizons",
        "future": "sleek futuristic environment, clean lines, aspirational mood",
    }

    time_of_day = ["golden morning light", "midday sunlight", "warm afternoon glow", "evening blue hour"]

    for i, scene in enumerate(scenes):
        text = scene["text"].lower()

        # Find relevant visual cue
        visual_context = "professional modern setting"
        for keyword, description in location_cues.items():
            if keyword in text:
                visual_context = description
                break

        # Build enhanced prompt
        tod = time_of_day[i % len(time_of_day)]
        enhanced = (
            f"A visually striking scene showing: {scene['text']}. "
            f"Setting: {visual_context}, {tod}. "
            f"Composition: rule of thirds, professional cinematography. "
            f"Mood: engaging and purposeful."
        )

        scene["scene_title"] = _extract_title(scene["text"])
        scene["prompt"] = f"{enhanced}, {style_info['suffix']}, {style_info['color_grade']}"
        scene["negative_prompt"] = style_info["negative"]

    return scenes


def _extract_title(text: str, max_words: int = 5) -> str:
    """Extract a short title from scene text."""
    # Remove common filler words
    filler = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
    words = [w.strip('.,!?;:') for w in text.split()[:10]]
    key_words = [w for w in words if w.lower() not in filler and len(w) > 2][:max_words]
    return " ".join(key_words).title() if key_words else f"Scene"


# ─────────────────────────────────────────────────────────────
# IMAGE GENERATION
# ─────────────────────────────────────────────────────────────
def generate_image(prompt: str, negative_prompt: str = "", style: str = "cinematic") -> dict:
    """
    Attempt image generation via available APIs.
    Priority: Stability AI → OpenAI DALL-E → Placeholder
    Returns dict with 'url' or 'filename' and 'engine' used.
    """

    # 1. Try Stability AI (Stable Diffusion)
    if STABILITY_API_KEY:
        result = _generate_stability(prompt, negative_prompt)
        if result:
            return result

    # 2. Try OpenAI DALL-E 3
    if OPENAI_API_KEY:
        result = _generate_openai(prompt)
        if result:
            return result

    # 3. Placeholder (for demo without API keys)
    return _generate_placeholder(prompt, style)


def _generate_stability(prompt: str, negative_prompt: str) -> dict | None:
    """Call Stability AI API."""
    try:
        headers = {
            "Authorization": f"Bearer {STABILITY_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        payload = {
            "text_prompts": [
                {"text": prompt, "weight": 1.0},
                {"text": negative_prompt, "weight": -1.0}
            ],
            "cfg_scale": 7,
            "height": 512,
            "width": 768,
            "samples": 1,
            "steps": 30,
        }
        resp = requests.post(
            "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
            headers=headers, json=payload, timeout=60
        )
        if resp.status_code == 200:
            data = resp.json()
            img_b64 = data["artifacts"][0]["base64"]
            filename = f"scene_{uuid.uuid4().hex[:8]}.png"
            filepath = os.path.join(OUTPUT_DIR, filename)
            with open(filepath, "wb") as f:
                f.write(base64.b64decode(img_b64))
            return {"filename": filename, "engine": "Stability AI SDXL", "type": "file"}
    except Exception as e:
        print(f"Stability AI error: {e}")
    return None


def _generate_openai(prompt: str) -> dict | None:
    """Call OpenAI DALL-E 3 API."""
    try:
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "dall-e-3",
            "prompt": prompt[:4000],  # DALL-E 3 limit
            "n": 1,
            "size": "1792x1024",
            "quality": "standard",
            "response_format": "url"
        }
        resp = requests.post(
            "https://api.openai.com/v1/images/generations",
            headers=headers, json=payload, timeout=60
        )
        if resp.status_code == 200:
            url = resp.json()["data"][0]["url"]
            return {"url": url, "engine": "OpenAI DALL-E 3", "type": "url"}
    except Exception as e:
        print(f"OpenAI error: {e}")
    return None


def _generate_placeholder(prompt: str, style: str) -> dict:
    """
    Generate an SVG placeholder with prompt text when no API keys are set.
    Styled to look intentional, not broken.
    """
    style_colors = {
        "cinematic":   ("#1a1a2e", "#e94560", "#0f3460"),
        "digital_art": ("#0d0221", "#ff6b6b", "#4ecdc4"),
        "corporate":   ("#f8f9fa", "#2c3e50", "#3498db"),
        "comic":       ("#1a1a1a", "#ff4d4d", "#ffd93d"),
        "watercolor":  ("#fff9f0", "#c9a96e", "#87ceeb"),
        "noir":        ("#0a0a0a", "#e0e0e0", "#555555"),
    }
    bg, accent, secondary = style_colors.get(style, style_colors["cinematic"])

    # Word-wrap the prompt preview
    words = prompt[:120].split()
    lines = []
    line = ""
    for w in words:
        if len(line) + len(w) < 38:
            line += (" " if line else "") + w
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    lines = lines[:4]

    text_y_start = 260
    text_lines_svg = ""
    for i, ln in enumerate(lines):
        text_lines_svg += f'<text x="384" y="{text_y_start + i * 26}" text-anchor="middle" fill="{accent}" opacity="0.7" font-size="15" font-family="monospace">{ln}…</text>\n'

    # Style icon unicode rough mapping
    style_icons = {
        "cinematic": "🎬", "digital_art": "🎨", "corporate": "💼",
        "comic": "💥", "watercolor": "🖌️", "noir": "🌑"
    }
    icon = style_icons.get(style, "🖼️")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 768 432" width="768" height="432">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{bg}"/>
      <stop offset="100%" stop-color="{secondary}" stop-opacity="0.8"/>
    </linearGradient>
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="{accent}" stroke-width="0.3" opacity="0.2"/>
    </pattern>
  </defs>
  <rect width="768" height="432" fill="url(#bg)"/>
  <rect width="768" height="432" fill="url(#grid)"/>
  <rect x="1" y="1" width="766" height="430" fill="none" stroke="{accent}" stroke-width="2" opacity="0.4" rx="4"/>
  <!-- Corner accents -->
  <line x1="1" y1="30" x2="30" y2="1" stroke="{accent}" stroke-width="2" opacity="0.6"/>
  <line x1="738" y1="1" x2="767" y2="30" stroke="{accent}" stroke-width="2" opacity="0.6"/>
  <line x1="1" y1="402" x2="30" y2="431" stroke="{accent}" stroke-width="2" opacity="0.6"/>
  <line x1="738" y1="431" x2="767" y2="402" stroke="{accent}" stroke-width="2" opacity="0.6"/>
  <!-- Center icon area -->
  <circle cx="384" cy="180" r="60" fill="{accent}" opacity="0.1" stroke="{accent}" stroke-width="1" opacity="0.3"/>
  <circle cx="384" cy="180" r="40" fill="{accent}" opacity="0.12"/>
  <text x="384" y="192" text-anchor="middle" font-size="36" font-family="serif">{icon}</text>
  <!-- Label -->
  <text x="384" y="235" text-anchor="middle" fill="{accent}" font-size="11" font-family="monospace" letter-spacing="3" opacity="0.6">IMAGE PREVIEW — ADD API KEY TO GENERATE</text>
  <!-- Prompt preview -->
  {text_lines_svg}
</svg>"""

    filename = f"placeholder_{uuid.uuid4().hex[:8]}.svg"
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, "w") as f:
        f.write(svg)
    return {"filename": filename, "engine": "Placeholder (no API key)", "type": "file"}


# ─────────────────────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    api_status = {
        "anthropic": bool(ANTHROPIC_API_KEY),
        "stability": bool(STABILITY_API_KEY),
        "openai": bool(OPENAI_API_KEY),
        "nltk": NLTK_AVAILABLE,
    }
    return render_template("index.html",
                           styles=STYLE_PROFILES,
                           api_status=api_status)


@app.route("/segment", methods=["POST"])
def segment():
    """Preview how text will be segmented into scenes."""
    data = request.json
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    scenes = segment_narrative(text)
    return jsonify({"scenes": scenes, "count": len(scenes)})


@app.route("/generate", methods=["POST"])
def generate():
    """Full pipeline: segment → engineer prompts → generate images → return storyboard."""
    data = request.json
    text = (data.get("text") or "").strip()
    style = data.get("style", "cinematic")
    use_llm = data.get("use_llm", True)

    if not text:
        return jsonify({"error": "No text provided"}), 400
    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 chars)"}), 400
    if style not in STYLE_PROFILES:
        style = "cinematic"

    # Step 1: Segment
    scenes = segment_narrative(text)

    # Step 2: Engineer prompts
    if use_llm and ANTHROPIC_API_KEY:
        scenes = engineer_prompts_with_llm(scenes, style, text)
    else:
        scenes = engineer_prompts_fallback(scenes, style)

    # Step 3: Generate images for each scene
    results = []
    for scene in scenes:
        img = generate_image(scene["prompt"], scene.get("negative_prompt", ""), style)
        results.append({
            "id": scene["id"],
            "text": scene["text"],
            "scene_title": scene.get("scene_title", f"Scene {scene['id']}"),
            "prompt": scene["prompt"],
            "image": img,
        })

    return jsonify({
        "storyboard": results,
        "style": style,
        "style_label": STYLE_PROFILES[style]["label"],
        "total_scenes": len(results),
        "engines_used": list(set(r["image"]["engine"] for r in results)),
        "llm_used": ANTHROPIC_AVAILABLE and bool(ANTHROPIC_API_KEY) and use_llm,
    })


@app.route("/outputs/<filename>")
def serve_output(filename):
    if not re.match(r'^[\w.\-]+$', filename):
        return "Invalid", 400
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    print("\n🎬  Pitch Visualizer starting...")
    print(f"   Anthropic (Claude): {'✅' if ANTHROPIC_API_KEY else '❌ set ANTHROPIC_API_KEY'}")
    print(f"   Stability AI:       {'✅' if STABILITY_API_KEY else '❌ set STABILITY_API_KEY'}")
    print(f"   OpenAI DALL-E:      {'✅' if OPENAI_API_KEY else '❌ set OPENAI_API_KEY'}")
    print(f"   NLTK:               {'✅' if NLTK_AVAILABLE else '⚠️  install nltk'}")
    print("\n   Open http://localhost:5001\n")
    app.run(debug=True, port=5001)
