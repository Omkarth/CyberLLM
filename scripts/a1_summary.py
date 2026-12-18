#!/usr/bin/env python3
"""
CyberLLM: summarise experiment A1 against criteria fixed before the run.

Reads, from --results:
  val_history.json         next-token val loss during training (step 0 = before)
  val_full_final.json      the full val set, final model
  a0_probe_after_a1.json   scripts/a0_whitespace_baseline.py --offset 1 on the result

Criteria (judgement calls, set on 18 December 2026 before any A1 result):
  C1 objective recovered: final val loss on non-whitespace tokens <= 3.0 nats
     (3.0-3.4 borderline: consider extending to ~300M tokens before deciding;
     > 3.4 fail)
  C2 whitespace learnt:   final val loss on <0x0A> <0x09> <0x0D> <= C1's loss
  C3 newlines predicted:  mean top-1 rate of <0x0A> at newlines on the recon
     fixtures >= 0.5
  C4 generation keeps lines: the greedy nmap continuation emits >= 2 newlines

A is viable if C1-C4 pass. If C1 fails, recommend B.

Usage:
    python scripts/a1_summary.py --results /workspace/a1/results
"""

import argparse
import json
from pathlib import Path


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def verdict(ok, borderline=False):
    return "BORDERLINE" if borderline else ("PASS" if ok else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    r = args.results

    hist = load(r / "val_history.json") or []
    full = load(r / "val_full_final.json")
    probe = load(r / "a0_probe_after_a1.json")

    print("Experiment A1 summary\n")
    if hist:
        keys = sorted({k for h in hist for k in h if k.startswith("val/loss")})
        print("Val loss (next-token) during training, sampled windows:")
        print("  step   " + "  ".join(f"{k[4:]:>18}" for k in keys))
        for h in hist:
            print(f"  {h['step']:>5}  " + "  ".join(
                f"{h[k]:>18.4f}" if h.get(k) is not None else f"{'-':>18}" for k in keys))
        if len(hist) >= 5:
            drop = hist[-5]["val/loss"] - hist[-1]["val/loss"]
            print(f"\n  Drop over the last 4 evaluations: {drop:.4f} nats "
                  f"({'still falling' if drop > 0.02 else 'levelling off'})")
    print()

    res = {}
    final = full or (hist[-1] if hist else None)
    if final:
        other, ws = final.get("val/loss_other"), final.get("val/loss_ws")
        src = "full val set" if full else "last sampled evaluation"
        res["C1"] = verdict(other is not None and other <= 3.0,
                            borderline=other is not None and 3.0 < other <= 3.4)
        print(f"C1 objective recovered ({src}): loss_other {other:.4f} <= 3.0 -> {res['C1']}")
        res["C2"] = verdict(ws is not None and other is not None and ws <= other)
        ws_txt = f"{ws:.4f}" if ws is not None else "n/a"
        print(f"C2 whitespace learnt: loss_ws {ws_txt} <= loss_other {other:.4f} -> {res['C2']}")
    else:
        print("C1, C2: no val results found")

    if probe:
        recon = [d for d in probe["docs"] if d["kind"] == "recon" and d["newline_top1_rate"] is not None]
        rate = sum(d["newline_top1_rate"] for d in recon) / max(len(recon), 1)
        res["C3"] = verdict(rate >= 0.5)
        print(f"C3 newlines predicted on recon fixtures: mean top-1 rate {rate:.2f} >= 0.5 -> {res['C3']}")
        gen = probe.get("generations", {}).get("aplus", {})
        n = gen.get("newlines_emitted", 0)
        res["C4"] = verdict(n >= 2)
        print(f"C4 greedy nmap continuation: {n} newlines emitted >= 2 -> {res['C4']}")
        print("\nGreedy continuation (A+):\n" + gen.get("text", ""))
        print("\nPer-document probe (A+, next-token):")
        for d in probe["docs"]:
            print(f"  {d['doc']:30} loss_other {d['aplus_loss_other']:.3f}  loss_ws "
                  f"{d['aplus_loss_ws'] if d['aplus_loss_ws'] is None else round(d['aplus_loss_ws'], 3)}  "
                  f"newline top-1 {d['newline_top1_rate']}")
    else:
        print("C3, C4: no probe results found")

    print("\nOverall:", end=" ")
    if all(v == "PASS" for v in res.values()) and len(res) == 4:
        print("option A looks viable on these criteria.")
    elif res.get("C1") == "FAIL":
        print("the objective did not recover enough; recommend option B.")
    else:
        print("mixed; see the criteria above before choosing A or B.")


if __name__ == "__main__":
    main()
