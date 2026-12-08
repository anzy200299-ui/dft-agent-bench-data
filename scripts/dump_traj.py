#!/usr/bin/env python3
"""把 transcript.json 渲染成可读的逐轮摘要, 供挑选教学案例。
用法: python dump_traj.py <run_dir> [--full N] [--chars 400]
"""
import json
import sys
from pathlib import Path

rd = Path(sys.argv[1])
chars = 400
full = set()
args = sys.argv[2:]
for i, a in enumerate(args):
    if a == "--chars":
        chars = int(args[i + 1])
    if a == "--full":
        full = {int(x) for x in args[i + 1].split(",")}

t = json.loads((rd / "transcript.json").read_text())
rp = rd / "report.json"
if rp.exists():
    r = json.loads(rp.read_text())
    print(f"== {rd.name}")
    print(f"score={r.get('total_score')} raw={r.get('total_score_raw')} audit={r.get('audit_passed')} "
          f"status={r.get('solver_status')} fail={r.get('failure_reason','')} wall={r.get('solver_wall_clock_sec')}")
print(f"turns={len(t)}")
for i, x in enumerate(t):
    u = x.get("usage") or {}
    print(f"\n--- turn {i} (stop={x.get('stop_reason')}, in={u.get('input_tokens')}, out={u.get('output_tokens')})")
    for blk in x.get("content", []):
        ty = blk.get("type")
        if ty == "text":
            txt = blk.get("text", "")
            lim = 100000 if i in full else chars
            print(f"[text] {txt[:lim]}")
        elif ty == "tool_use":
            inp = blk.get("input", {})
            s = json.dumps(inp, ensure_ascii=False)
            lim = 100000 if i in full else chars
            print(f"[tool:{blk.get('name')}] {s[:lim]}")
        elif ty == "tool_result":
            c = blk.get("content", "")
            if isinstance(c, list):
                c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            lim = 100000 if i in full else chars
            print(f"[result] {str(c)[:lim]}")
        else:
            print(f"[{ty}] {str(blk)[:200]}")
