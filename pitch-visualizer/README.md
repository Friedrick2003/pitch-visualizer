# 🎬 Pitch Visualizer

> **From Words to Storyboard** — An AI pipeline that ingests narrative text, deconstructs it into visual scenes, engineers cinematic image prompts via Claude, and renders a multi-panel storyboard with generated images.

---

## 🌟 What It Does

The Pitch Visualizer turns any sales narrative, customer story, or pitch text into a compelling visual storyboard in seconds:

```
Narrative text
    ↓  NLTK sentence tokenization
Scene segments (3–6 panels)
    ↓  Claude LLM prompt engineering
Rich visual image prompts
    ↓  Stability AI SDXL / DALL-E 3
Generated images
    ↓  Flask + Jinja2
Interactive storyboard HTML
```

---

## ✅ All Requirements Covered

**Core (must-haves):**
- ✅ Text input via web UI (`POST /generate`) or CLI
- ✅ Narrative segmentation (NLTK sentence tokenization + smart grouping)
- ✅ Intelligent prompt engineering (Claude-powered + rule-based fallback)
- ✅ Image generation (Stability AI SDXL → DALL-E 3 → SVG placeholder)
- ✅ Storyboard presentation (HTML page with captioned panels)

**All bonus goals:**
- 🎨 **Visual Consistency** — style suffix appended to every prompt, same color grade
- 🎛️ **User-Selectable Styles** — 6 style profiles: Cinematic, Digital Art, Corporate, Comic, Watercolor, Noir
- 🧠 **LLM Prompt Refinement** — Claude transforms plain sentences into 60-80 word visual descriptions
- ⚡ **Dynamic UI** — panels appear with staggered animation, progress tracker, live status

---

## 🎨 6 Visual Style Profiles

| Style | Suffix Keywords |
|-------|----------------|
| 🎬 Cinematic | Anamorphic lens, dramatic lighting, film grain, 8k |
| 🎨 Digital Art | Concept art, artstation trending, vibrant illustration |
| 💼 Corporate Clean | Professional photography, bright natural lighting |
| 💥 Comic / Graphic Novel | Bold outlines, cel shading, Marvel/DC style |
| 🖌️ Watercolor | Soft brushstrokes, pastel palette, dreamy impressionistic |
| 🌑 Noir / Dramatic | Chiaroscuro, deep shadows, high contrast monochrome |

---

## 🧠 Prompt Engineering Methodology

### LLM-Powered (Claude)
Each scene text is sent to `claude-sonnet-4-20250514` with this system instruction:

> *"You are a world-class visual director. Transform narrative text into highly detailed, visually rich image generation prompts (40-80 words). Focus on: composition, lighting, mood, key subjects, setting, action. Keep visual style consistent across all panels."*

Claude returns structured JSON with `scene_title` + `prompt` for each scene, then the style suffix is appended for visual consistency.

### Rule-Based Fallback (no API key)
When Claude is unavailable:
1. Keywords in scene text map to visual context descriptions (e.g., "meeting" → "sleek glass-walled conference room")
2. Time-of-day rotation adds variety (golden hour → midday → blue hour)
3. Style suffix is appended for consistency

---

## 🗂️ Project Structure

```
pitch-visualizer/
├── app.py              ← Flask server + full pipeline
├── cli.py              ← Command-line interface
├── requirements.txt
├── README.md
├── templates/
│   └── index.html      ← Cinematic dark UI with storyboard renderer
└── outputs/            ← Generated images/SVGs (auto-created)
```

---

## 🚀 Setup & Installation

### 1. Install dependencies
```bash
cd pitch-visualizer
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

### 2. Set API keys (optional but recommended)
```bash
# Windows
set ANTHROPIC_API_KEY=sk-ant-...
set STABILITY_API_KEY=sk-...
set OPENAI_API_KEY=sk-...

# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
export STABILITY_API_KEY=sk-...
export OPENAI_API_KEY=sk-...
```

> ⚠️ **Works without any API keys** — uses rule-based prompts and SVG placeholders.

### 3. Run
```bash
python app.py
# → http://localhost:5001
```

---

## 💻 CLI Usage

```bash
# Demo mode
python cli.py --demo

# Custom text
python cli.py "Your narrative here"

# From file with style
python cli.py --file story.txt --style digital_art

# Skip LLM (use rule-based)
python cli.py --demo --no-llm
```

---

## 🔌 API Reference

### `POST /segment`
Preview how text will be split into scenes.
```json
{ "text": "Your narrative here." }
```

### `POST /generate`
Full pipeline — returns storyboard JSON.
```json
{
  "text": "Your narrative here.",
  "style": "cinematic",
  "use_llm": true
}
```

Response:
```json
{
  "storyboard": [
    {
      "id": 1,
      "text": "Original scene text.",
      "scene_title": "Opening Scene",
      "prompt": "Full engineered prompt + style suffix...",
      "image": {"type": "file", "filename": "scene_abc123.png", "engine": "Stability AI SDXL"}
    }
  ],
  "style": "cinematic",
  "total_scenes": 4,
  "llm_used": true
}
```

### `GET /outputs/<filename>`
Serve generated image files.

---

## 🎛️ Image Engine Priority

1. **Stability AI SDXL** (if `STABILITY_API_KEY` set) — 768×512, 30 steps
2. **OpenAI DALL-E 3** (if `OPENAI_API_KEY` set) — 1792×1024
3. **SVG Placeholder** — styled grid with prompt preview, no API needed

---

## 📄 License

MIT
