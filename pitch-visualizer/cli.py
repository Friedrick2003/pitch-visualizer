#!/usr/bin/env python3
"""
Pitch Visualizer — CLI
Usage: python cli.py "Your narrative text here"
       python cli.py --file story.txt --style cinematic
       python cli.py --demo
"""

import sys, os, argparse, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import (
    segment_narrative, engineer_prompts_with_llm, engineer_prompts_fallback,
    generate_image, STYLE_PROFILES, ANTHROPIC_API_KEY, STABILITY_API_KEY, OPENAI_API_KEY
)

BOLD="\033[1m"; RESET="\033[0m"; RED="\033[91m"; GREEN="\033[92m"
YELLOW="\033[93m"; CYAN="\033[96m"; BLUE="\033[94m"

DEMO_TEXT = """Acme Corp was bleeding customers at a 40% annual churn rate, threatening their entire business model. After discovering our platform, their engineering team integrated the full solution within a single two-week sprint. Within just 90 days, churn collapsed to 8% while monthly recurring revenue surged by 35%. Today, Acme proudly serves three times as many enterprise customers with the exact same headcount."""

def banner():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════╗
║  🎬  PITCH VISUALIZER — Words to Storyboard      ║
╚══════════════════════════════════════════════════╝{RESET}

  Anthropic (Claude): {'✅' if ANTHROPIC_API_KEY else '❌ set ANTHROPIC_API_KEY'}
  Stability AI:       {'✅' if STABILITY_API_KEY else '❌ set STABILITY_API_KEY'}
  OpenAI DALL-E:      {'✅' if OPENAI_API_KEY else '❌ set OPENAI_API_KEY'}
""")

def process(text, style="cinematic", use_llm=True):
    print(f"\n{BOLD}━━━ Step 1: Narrative Segmentation ━━━{RESET}")
    scenes = segment_narrative(text)
    print(f"  → {len(scenes)} scenes detected\n")
    for s in scenes:
        print(f"  {CYAN}Scene {s['id']}{RESET}: {s['text'][:80]}…")

    print(f"\n{BOLD}━━━ Step 2: Prompt Engineering ({'Claude LLM' if use_llm and ANTHROPIC_API_KEY else 'Rule-based'}) ━━━{RESET}")
    if use_llm and ANTHROPIC_API_KEY:
        scenes = engineer_prompts_with_llm(scenes, style, text)
    else:
        scenes = engineer_prompts_fallback(scenes, style)

    for s in scenes:
        print(f"\n  {YELLOW}{s['scene_title']}{RESET}")
        print(f"  {s['prompt'][:120]}…")

    print(f"\n{BOLD}━━━ Step 3: Image Generation ━━━{RESET}")
    results = []
    for scene in scenes:
        print(f"  Generating scene {scene['id']}…", end=" ", flush=True)
        img = generate_image(scene['prompt'], scene.get('negative_prompt',''), style)
        print(f"{GREEN}✅ {img['engine']}{RESET}")
        results.append({**scene, "image": img})

    print(f"\n{BOLD}━━━ Storyboard Complete ━━━{RESET}")
    print(f"\n  Style:  {STYLE_PROFILES[style]['label']}")
    print(f"  Scenes: {len(results)}")
    for r in results:
        src = r['image'].get('filename') or r['image'].get('url','')
        print(f"\n  {CYAN}[{r['id']}]{RESET} {r['scene_title']}")
        print(f"      {r['text'][:70]}…")
        print(f"      Output: {GREEN}{src}{RESET}")

    return results

def main():
    banner()
    parser = argparse.ArgumentParser(description="Pitch Visualizer CLI")
    parser.add_argument("text", nargs="?", help="Narrative text")
    parser.add_argument("--file", "-f", help="Read text from file")
    parser.add_argument("--style", "-s", default="cinematic", choices=list(STYLE_PROFILES.keys()))
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM prompt refinement")
    parser.add_argument("--demo", "-d", action="store_true", help="Run with demo text")
    args = parser.parse_args()

    if args.demo:
        text = DEMO_TEXT
    elif args.file:
        with open(args.file) as f:
            text = f.read().strip()
    elif args.text:
        text = args.text
    else:
        print("  Running demo (use --help for options)\n")
        text = DEMO_TEXT

    print(f"\n  Input: {BOLD}\"{text[:80]}…\"{RESET}")
    print(f"  Style: {STYLE_PROFILES[args.style]['label']} {STYLE_PROFILES[args.style]['emoji']}")

    process(text, args.style, not args.no_llm)

if __name__ == "__main__":
    main()
