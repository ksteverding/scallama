#!/usr/bin/env python3
"""Compare Jacobian and logit lens top-10 readouts across BF16, Q8_0 and Q4_K_M."""

import argparse
import json
from pathlib import Path
from statistics import median


TWO_HOP = (
    ("France", "Paris"),
    ("Italy", "Rome"),
    ("Germany", "Berlin"),
    ("Japan", "Tokyo"),
)


def load_capture(directory):
    top = json.loads((directory / "top.json").read_text())
    vocab = json.loads((directory / "vocab.json").read_text())
    return top, vocab


def validate_tokens(grid, label):
    if not grid or not grid[0]:
        raise ValueError(f"{label}: empty token grid")
    layers = len(grid[0])
    for p, row in enumerate(grid):
        if len(row) != layers:
            raise ValueError(f"{label}: prompt {p} has {len(row)} layers, expected {layers}")
        for l, top in enumerate(row):
            if len(top) != 10 or len(set(top)) != 10:
                raise ValueError(f"{label}: prompt {p} layer {l} needs 10 distinct token IDs")
    return len(grid), layers


def overlap_summary(ref, cand):
    prompts = len(ref)
    layers = len(ref[0])
    if len(cand) != prompts or any(len(row) != layers for row in cand):
        raise ValueError("token grid shape mismatch")

    top10 = []
    top5 = []
    top1 = 0
    ref1_in_cand10 = 0
    by_layer = []
    by_prompt = []

    for l in range(layers):
        l10 = []
        l5 = []
        l1 = 0
        for p in range(prompts):
            r = ref[p][l]
            c = cand[p][l]
            c10 = set(c[:10])
            s10 = len(set(r[:10]) & c10)
            s5 = len(set(r[:5]) & set(c[:5]))
            m1 = int(r[0] == c[0])
            l10.append(s10)
            l5.append(s5)
            l1 += m1
            top10.append(s10)
            top5.append(s5)
            top1 += m1
            ref1_in_cand10 += int(r[0] in c10)
        by_layer.append({
            "layer": l,
            "prompts": prompts,
            "top10_mean": sum(l10) / prompts,
            "top10_gt5": sum(1 for x in l10 if x > 5),
            "top5_mean": sum(l5) / prompts,
            "top1_matches": l1,
        })

    for p in range(prompts):
        p10 = [len(set(ref[p][l][:10]) & set(cand[p][l][:10])) for l in range(layers)]
        p5 = [len(set(ref[p][l][:5]) & set(cand[p][l][:5])) for l in range(layers)]
        p1 = sum(1 for l in range(layers) if ref[p][l][0] == cand[p][l][0])
        by_prompt.append({
            "prompt": p,
            "layers": layers,
            "top10_mean": sum(p10) / layers,
            "top10_gt5": sum(1 for x in p10 if x > 5),
            "top5_mean": sum(p5) / layers,
            "top1_matches": p1,
        })

    cells = prompts * layers
    return {
        "cells": cells,
        "top10_mean": sum(top10) / cells,
        "top10_median": median(top10),
        "top10_min": min(top10),
        "top10_max": max(top10),
        "top10_gt5": sum(1 for x in top10 if x > 5),
        "top5_mean": sum(top5) / cells,
        "top5_ge3": sum(1 for x in top5 if x >= 3),
        "top1_matches": top1,
        "ref_top1_in_cand_top10": ref1_in_cand10,
        "by_layer": by_layer,
        "by_prompt": by_prompt,
    }


def evaluate_gate(summary):
    return summary["top10_mean"] > 5.0 and summary["top10_gt5"] * 2 > summary["cells"]


def band_summary(summary, start, stop):
    rows = [row for row in summary["by_layer"] if start <= row["layer"] < stop]
    if not rows:
        return None
    cells = sum(row["prompts"] for row in rows)
    return {
        "layers": f"{start}-{stop - 1}",
        "cells": cells,
        "top10_mean": sum(row["top10_mean"] * row["prompts"] for row in rows) / cells,
        "top10_gt5": sum(row["top10_gt5"] for row in rows),
        "top5_mean": sum(row["top5_mean"] * row["prompts"] for row in rows) / cells,
        "top1_matches": sum(row["top1_matches"] for row in rows),
    }


def matches_word(token_text, word):
    return token_text == word or token_text == " " + word


def tally_cell(counts, in_j, in_l):
    if in_j and in_l:
        counts["both"] += 1
    elif in_j:
        counts["j_only"] += 1
    elif in_l:
        counts["logit_only"] += 1
    else:
        counts["neither"] += 1


def concept_counts(j_tokens, l_tokens, vocab, layers):
    categories = ("country", "capital", "distractor_country", "distractor_capital")
    result = {name: {"j_only": 0, "logit_only": 0, "both": 0, "neither": 0} for name in categories}
    layer_list = list(layers)
    all_countries = [country for country, _ in TWO_HOP]
    all_capitals = [capital for _, capital in TWO_HOP]
    for p, (country, capital) in enumerate(TWO_HOP):
        other_countries = [c for c in all_countries if c != country]
        other_capitals = [c for c in all_capitals if c != capital]
        for l in layer_list:
            j_texts = [vocab[tid] for tid in j_tokens[p][l][:10]]
            l_texts = [vocab[tid] for tid in l_tokens[p][l][:10]]
            tally_cell(result["country"],
                       any(matches_word(t, country) for t in j_texts),
                       any(matches_word(t, country) for t in l_texts))
            tally_cell(result["capital"],
                       any(matches_word(t, capital) for t in j_texts),
                       any(matches_word(t, capital) for t in l_texts))
            tally_cell(result["distractor_country"],
                       any(matches_word(t, w) for t in j_texts for w in other_countries),
                       any(matches_word(t, w) for t in l_texts for w in other_countries))
            tally_cell(result["distractor_capital"],
                       any(matches_word(t, w) for t in j_texts for w in other_capitals),
                       any(matches_word(t, w) for t in l_texts for w in other_capitals))
    result["cells"] = len(TWO_HOP) * len(layer_list)
    return result


def compare_captures(bf16_dir, q8_dir, q4_dir):
    captures = {}
    vocab = None
    ids = None
    for name, directory in (("BF16", bf16_dir), ("Q8_0", q8_dir), ("Q4_K_M", q4_dir)):
        top, v = load_capture(directory)
        if vocab is None:
            vocab = v
            ids = top["ids"]
        else:
            if v != vocab:
                raise ValueError(f"{name}: vocab.json differs from BF16")
            if top["ids"] != ids:
                raise ValueError(f"{name}: prompt token IDs differ from BF16")
        p_j, l_j = validate_tokens(top["jacobian"]["tokens"], f"{name}.jacobian")
        p_l, l_l = validate_tokens(top["logit"]["tokens"], f"{name}.logit")
        if p_j != p_l or l_l != l_j + 1 or p_j != len(ids):
            raise ValueError(f"{name}: expected logit layers = jacobian layers + 1")
        captures[name] = top

    n_src = len(captures["BF16"]["jacobian"]["tokens"][0])
    bf16_j = captures["BF16"]["jacobian"]["tokens"]
    q8_j = captures["Q8_0"]["jacobian"]["tokens"]
    q4_j = captures["Q4_K_M"]["jacobian"]["tokens"]

    bf16_l_src = [row[:n_src] for row in captures["BF16"]["logit"]["tokens"]]
    q8_l_src = [row[:n_src] for row in captures["Q8_0"]["logit"]["tokens"]]
    q4_l_src = [row[:n_src] for row in captures["Q4_K_M"]["logit"]["tokens"]]

    bf16_out = [[row[n_src]] for row in captures["BF16"]["logit"]["tokens"]]
    q8_out = [[row[n_src]] for row in captures["Q8_0"]["logit"]["tokens"]]
    q4_out = [[row[n_src]] for row in captures["Q4_K_M"]["logit"]["tokens"]]

    j_q4 = overlap_summary(bf16_j, q4_j)
    j_q8 = overlap_summary(bf16_j, q8_j)
    l_q4 = overlap_summary(bf16_l_src, q4_l_src)
    l_q8 = overlap_summary(bf16_l_src, q8_l_src)
    out_q4 = overlap_summary(bf16_out, q4_out)
    out_q8 = overlap_summary(bf16_out, q8_out)

    j_vs_l = {
        "BF16": overlap_summary(bf16_j, bf16_l_src),
        "Q8_0": overlap_summary(q8_j, q8_l_src),
        "Q4_K_M": overlap_summary(q4_j, q4_l_src),
    }

    mid_window = range(8, min(16, n_src))
    all_window = range(0, n_src)
    concepts_mid = {}
    concepts_all = {}
    if len(ids) >= len(TWO_HOP):
        for name, j_tok, l_tok in (("BF16", bf16_j, bf16_l_src),
                                   ("Q8_0", q8_j, q8_l_src),
                                   ("Q4_K_M", q4_j, q4_l_src)):
            concepts_mid[name] = concept_counts(j_tok, l_tok, vocab, mid_window)
            concepts_all[name] = concept_counts(j_tok, l_tok, vocab, all_window)

    bands = ((0, 8), (8, 16), (16, n_src))
    return {
        "prompts": len(ids),
        "source_layers": n_src,
        "gate": {
            "passed": evaluate_gate(j_q4),
            "top10_mean": j_q4["top10_mean"],
            "top10_gt5": j_q4["top10_gt5"],
            "cells": j_q4["cells"],
        },
        "jacobian_vs_bf16": {
            "Q4_K_M": j_q4,
            "Q8_0": j_q8,
            "Q4_K_M_bands": [b for b in (band_summary(j_q4, a, b) for a, b in bands) if b],
            "Q8_0_bands": [b for b in (band_summary(j_q8, a, b) for a, b in bands) if b],
        },
        "logit_vs_bf16": {
            "Q4_K_M": l_q4,
            "Q8_0": l_q8,
            "Q4_K_M_bands": [b for b in (band_summary(l_q4, a, b) for a, b in bands) if b],
            "Q8_0_bands": [b for b in (band_summary(l_q8, a, b) for a, b in bands) if b],
        },
        "final_output_vs_bf16": {
            "Q4_K_M": out_q4,
            "Q8_0": out_q8,
        },
        "jacobian_vs_logit": j_vs_l,
        "concepts_blocks_8_15": concepts_mid,
        "concepts_all_source": concepts_all,
    }


def fmt_token(text):
    return (text.replace("\\", "\\\\").replace("\n", "\\n")
            .replace("\r", "\\r").replace("\t", "\\t").replace(" ", "·"))


def format_report(report, prompts=None, details=None):
    lines = []
    g = report["gate"]
    decision = "PASS" if g["passed"] else "FAIL"
    lines.append(f"GATE (Q4_K_M vs BF16, Jacobian lens, {g['cells']} cells): {decision}")
    lines.append(
        f"  mean top-10 overlap = {g['top10_mean']:.3f} / 10 (need > 5.0); "
        f"cells with >5 shared = {g['top10_gt5']} / {g['cells']} "
        f"({100 * g['top10_gt5'] / g['cells']:.1f}%, need > 50%)"
    )
    lines.append("")

    def add_row(label, s):
        cells = s["cells"]
        lines.append(
            f"  {label:<26} top10={s['top10_mean']:5.2f}/10 "
            f"(med={s['top10_median']:4.1f}, min={s['top10_min']:2d}, max={s['top10_max']:2d}, "
            f">5: {s['top10_gt5']:3d}/{cells} = {100 * s['top10_gt5'] / cells:5.1f}%)  "
            f"top5={s['top5_mean']:4.2f}/5  "
            f"top1={s['top1_matches']:3d}/{cells} ({100 * s['top1_matches'] / cells:5.1f}%)  "
            f"ref1-in-top10={s['ref_top1_in_cand_top10']:3d}/{cells}"
        )

    lines.append("Summary (source blocks 0-22; final block 23 shown separately):")
    add_row("Jacobian  Q4_K_M vs BF16", report["jacobian_vs_bf16"]["Q4_K_M"])
    add_row("Jacobian  Q8_0   vs BF16", report["jacobian_vs_bf16"]["Q8_0"])
    add_row("Logit     Q4_K_M vs BF16", report["logit_vs_bf16"]["Q4_K_M"])
    add_row("Logit     Q8_0   vs BF16", report["logit_vs_bf16"]["Q8_0"])
    add_row("Final out Q4_K_M vs BF16", report["final_output_vs_bf16"]["Q4_K_M"])
    add_row("Final out Q8_0   vs BF16", report["final_output_vs_bf16"]["Q8_0"])
    lines.append("")

    lines.append("Jacobian lens vs Logit lens (within each precision, blocks 0-22):")
    for name in ("BF16", "Q8_0", "Q4_K_M"):
        add_row(f"{name} J vs Logit", report["jacobian_vs_logit"][name])
    lines.append("")

    lines.append("By layer band (Q4_K_M vs BF16 and Q8_0 vs BF16):")
    for kind, key in (("Jacobian", "jacobian_vs_bf16"), ("Logit", "logit_vs_bf16")):
        for q in ("Q4_K_M", "Q8_0"):
            for b in report[key][f"{q}_bands"]:
                c = b["cells"]
                lines.append(
                    f"  {kind:<8} {q:<6} layers {b['layers']:<5}  "
                    f"top10={b['top10_mean']:5.2f}/10  >5={b['top10_gt5']:2d}/{c} ({100 * b['top10_gt5'] / c:5.1f}%)  "
                    f"top5={b['top5_mean']:4.2f}/5  top1={b['top1_matches']:2d}/{c}"
                )
    lines.append("")

    lines.append("Per source layer (mean top-10 / >5 count out of 8 / top-1 out of 8):")
    lines.append("  blk | J Q4 vs BF16        | J Q8 vs BF16        | L Q4 vs BF16        | L Q8 vs BF16")
    jq4_l = report["jacobian_vs_bf16"]["Q4_K_M"]["by_layer"]
    jq8_l = report["jacobian_vs_bf16"]["Q8_0"]["by_layer"]
    lq4_l = report["logit_vs_bf16"]["Q4_K_M"]["by_layer"]
    lq8_l = report["logit_vs_bf16"]["Q8_0"]["by_layer"]
    for i in range(report["source_layers"]):
        def cell(r):
            return f"{r['top10_mean']:4.2f}  >5:{r['top10_gt5']}/8  t1:{r['top1_matches']}/8"
        lines.append(f"  {i:3d} | {cell(jq4_l[i])} | {cell(jq8_l[i])} | {cell(lq4_l[i])} | {cell(lq8_l[i])}")
    lines.append("")

    lines.append("Per prompt (source blocks 0-22; mean top-10 / >5 count out of 23 / top-1 out of 23):")
    jq4_p = report["jacobian_vs_bf16"]["Q4_K_M"]["by_prompt"]
    jq8_p = report["jacobian_vs_bf16"]["Q8_0"]["by_prompt"]
    lq4_p = report["logit_vs_bf16"]["Q4_K_M"]["by_prompt"]
    for i in range(report["prompts"]):
        label = prompts[i] if prompts and i < len(prompts) else f"prompt {i}"
        lines.append(
            f"  P{i} J-Q4:{jq4_p[i]['top10_mean']:4.2f} (>5:{jq4_p[i]['top10_gt5']:2d}/23 t1:{jq4_p[i]['top1_matches']:2d})  "
            f"J-Q8:{jq8_p[i]['top10_mean']:4.2f} (>5:{jq8_p[i]['top10_gt5']:2d}/23 t1:{jq8_p[i]['top1_matches']:2d})  "
            f"L-Q4:{lq4_p[i]['top10_mean']:4.2f} (>5:{lq4_p[i]['top10_gt5']:2d}/23 t1:{lq4_p[i]['top1_matches']:2d})  "
            f"| {label}"
        )
    lines.append("")

    for heading, key in (("Two-hop intermediate concepts, blocks 8-15 (the window chosen before the run, 32 cells):", "concepts_blocks_8_15"),
                         ("Two-hop intermediate concepts, all source blocks 0-22 (92 cells):", "concepts_all_source")):
        data = report[key]
        if not data:
            continue
        lines.append(heading)
        for prec in ("BF16", "Q8_0", "Q4_K_M"):
            c = data[prec]
            lines.append(f"  {prec}:")
            for cat in ("country", "capital", "distractor_country", "distractor_capital"):
                d = c[cat]
                j_tot = d["j_only"] + d["both"]
                l_tot = d["logit_only"] + d["both"]
                lines.append(
                    f"    {cat:<19} J-only={d['j_only']:2d}  logit-only={d['logit_only']:2d}  "
                    f"both={d['both']:2d}  neither={d['neither']:2d}  (J total={j_tot:2d}, logit total={l_tot:2d})"
                )
        lines.append("")

    if details is not None:
        bf16_top, q8_top, q4_top, vocab = details
        lines.append("Decoded top-5 tokens per prompt at blocks 8-22 and final output (block 23):")
        for p in range(report["prompts"]):
            label = prompts[p] if prompts and p < len(prompts) else f"prompt {p}"
            lines.append(f"  Prompt {p}: {label}")
            for l in range(8, report["source_layers"]):
                def show(top_ids):
                    return ", ".join(fmt_token(vocab[t]) for t in top_ids[:5])
                lines.append(
                    f"    L{l:02d}  BF16-J: [{show(bf16_top['jacobian']['tokens'][p][l])}]"
                )
                lines.append(
                    f"         Q8-J  : [{show(q8_top['jacobian']['tokens'][p][l])}]"
                )
                lines.append(
                    f"         Q4-J  : [{show(q4_top['jacobian']['tokens'][p][l])}]"
                )
                lines.append(
                    f"         BF16-L: [{show(bf16_top['logit']['tokens'][p][l])}]"
                )
            out_l = report["source_layers"]
            def show_out(top_ids):
                return ", ".join(fmt_token(vocab[t]) for t in top_ids[:5])
            lines.append(f"    OUT  BF16  : [{show_out(bf16_top['logit']['tokens'][p][out_l])}]")
            lines.append(f"         Q8    : [{show_out(q8_top['logit']['tokens'][p][out_l])}]")
            lines.append(f"         Q4    : [{show_out(q4_top['logit']['tokens'][p][out_l])}]")
            lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path, help="BF16 capture directory")
    parser.add_argument("q8", type=Path, help="Q8_0 capture directory")
    parser.add_argument("q4", type=Path, help="Q4_K_M capture directory")
    parser.add_argument("--prompts", type=Path, default=None, help="prompts file for display labels")
    parser.add_argument("--json", type=Path, default=None, help="optional path to write JSON summary")
    parser.add_argument("--details", action="store_true", help="include decoded top-5 tokens per block")
    args = parser.parse_args()

    prompts = args.prompts.read_text().splitlines() if args.prompts else None
    report = compare_captures(args.bf16, args.q8, args.q4)
    details = None
    if args.details:
        bf16_top, vocab = load_capture(args.bf16)
        q8_top, _ = load_capture(args.q8)
        q4_top, _ = load_capture(args.q4)
        details = (bf16_top, q8_top, q4_top, vocab)
    print(format_report(report, prompts, details))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
