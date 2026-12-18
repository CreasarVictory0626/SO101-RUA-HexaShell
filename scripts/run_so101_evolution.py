#!/usr/bin/env python3
"""Run Google's official X-Harness EvolutionLoop on SO-101 using Gemini 3.8 Flash + 5090D Grounding DINO & SAM 2.1.

Produces:
  - /home/zhuqs/rua-poster/evolved/gemini_3_8_flash_so101.py          (Gemini-written, SHA-256 frozen policy code)
  - /home/zhuqs/rua-poster/evolved/FROZEN.json                      (official X-Harness freeze manifest)
  - /home/zhuqs/rua-poster/evolved/gemini_3_8_flash_so101.rounds.json (round-by-round SelectionGate history)
  - /home/zhuqs/rua-poster/evolved/evolution_summary.json           (train + held-out test results + perception stats)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

SO101_ROOT = Path("/home/zhuqs/GeminiRobotics-SO101")
POSTER_ROOT = Path("/home/zhuqs/rua-poster")
for p in (str(SO101_ROOT), str(POSTER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import x_harness as xh
from x_harness.tools.perception import PerceptionClient
import so101_benchmark  # noqa: F401 - registers "so101_sim"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.5-flash")
    parser.add_argument("--effort", default="none")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--perception-url", default="http://127.0.0.1:8765")
    parser.add_argument("--out", default=str(POSTER_ROOT / "evolved" / "gemini_3_5_flash_so101.py"))
    args = parser.parse_args()
    effort = None if (not args.effort or args.effort.lower() == "none") else args.effort

    load_dotenv(SO101_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Missing GOOGLE_API_KEY / GEMINI_API_KEY in .env")
    os.environ["GEMINI_API_KEY"] = api_key

    # 1. Verify live RTX 5090D Grounding DINO + SAM 2.1 perception server
    perc_url = args.perception_url or None
    server_health = None
    if perc_url:
        pc = PerceptionClient(perc_url, timeout=60.0, check=True)
        server_health = pc.config
        print(f"[Perception] Connected to {perc_url}: {json.dumps(server_health)}", flush=True)
    else:
        print("[Perception] Using local ColorPerception fallback", flush=True)

    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing frozen file {out_path}; delete or pick a new --out.")

    # 2. Build official GeminiClient wrapped in CachedVLM
    raw_vlm = xh.make_vlm(
        "gemini",
        model=args.model,
        effort=effort,
        max_tokens=64000,
        timeout=120.0,
        retries=3,
    )
    vlm = xh.CachedVLM(raw_vlm, out_dir / "vlm_cache.jsonl")

    # 3. Build train benchmark (allow_test=False enforced by SplitGuard)
    train_bm = xh.make_benchmark("so101_sim", perception_url=perc_url, realtime=False, allow_test=False)

    print(f"\n=== Starting Official X-Harness EvolutionLoop ===", flush=True)
    print(f"Model: {args.model} (effort={effort}) | Train seeds: {train_bm.seeds('train')} | Max rounds: {args.rounds}", flush=True)
    t0 = time.monotonic()

    loop = xh.EvolutionLoop(
        train_bm,
        "pick_red_cube_left",
        vlm,
        rounds=args.rounds,
        form="freeform",
        start="draft",
        out=str(out_path),
        effort=effort,
        log=lambda msg: print(f"  [EvolutionLoop] {msg}", flush=True),
    )
    result = loop.run()
    evo_sec = time.monotonic() - t0
    train_bm.close()

    print(f"\n=== Evolution Finished in {evo_sec:.1f}s ===", flush=True)
    print(f"VLM calls: {loop.vlm_calls} (cache hits={vlm.hits}, misses={vlm.misses})", flush=True)
    print(f"Frozen file: {out_path} (sha256={result['sha256'][:16]}...)", flush=True)
    print(f"Train final: {result['evaluation']['successes']}/{result['evaluation']['n']} "
          f"(progress={result['evaluation']['progress']:.3f})", flush=True)
    for h in result["history"]:
        print(f"  Round {h['round']}: {h['verdict']} | fixed={h.get('fixed')} regressed={h.get('regressed')} "
              f"scores={h.get('after') or h.get('scores')}", flush=True)

    # 4. Reload via official SHA-256 verified load_frozen() and score on unseen held-out test seeds
    frozen_src, manifest_entry = xh.load_frozen(str(out_path))
    assert frozen_src == result["source"]
    print(f"\n=== Evaluating SHA-256 Verified Frozen Program on Unseen Held-Out Test Seeds ===", flush=True)
    test_bm = xh.make_benchmark(
        "so101_sim",
        perception_url=perc_url,
        realtime=False,
        allow_test=True,
        test_log=str(out_dir / "test_split_guard.log"),
    )
    t_test = time.monotonic()
    test_report = xh.evaluate(test_bm, frozen_src, "pick_red_cube_left", test_bm.seeds("test"), split="test")
    test_sec = time.monotonic() - t_test
    test_bm.close()

    print(f"Held-out Test: {test_report['successes']}/{test_report['n']} in {test_sec:.2f}s", flush=True)
    for ep in test_report["episodes"]:
        print(f"  test seed={ep['seed']} status={ep['status']} success={ep['success']} "
              f"steps={ep['steps']} vision={ep.get('vision')} latency={ep.get('latency')}", flush=True)

    summary = {
        "model": args.model,
        "effort": args.effort,
        "perception_url": perc_url,
        "perception_server": server_health,
        "evolution_seconds": round(evo_sec, 2),
        "vlm_calls": loop.vlm_calls,
        "frozen_file": str(out_path),
        "sha256": result["sha256"],
        "train_seeds": list(so101_benchmark.TRAIN_SEEDS),
        "test_seeds": list(so101_benchmark.TEST_SEEDS),
        "train_final": {
            "successes": result["evaluation"]["successes"],
            "n": result["evaluation"]["n"],
            "progress": round(result["evaluation"]["progress"], 4),
        },
        "history": result["history"],
        "test_final": {
            "successes": test_report["successes"],
            "n": test_report["n"],
            "episodes": [
                {
                    "seed": ep["seed"],
                    "status": ep["status"],
                    "success": ep["success"],
                    "steps": ep["steps"],
                    "vision": ep.get("vision"),
                    "latency": ep.get("latency"),
                }
                for ep in test_report["episodes"]
            ],
        },
    }
    summary_path = out_dir / "evolution_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
