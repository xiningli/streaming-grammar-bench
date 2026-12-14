"""The paper's numbers and tables, from the result files: every figure quoted in the text is a
macro written here, so the text cannot drift from the results.

    python -m grammar_bench.paper paper/     # numbers.tex, table-*.tex
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from grammar_bench import paths
from grammar_bench.figures import DEPTHS, SETS, load

VARIANTS = (("", "pruned"), ("h", "healed, KL"), ("m", "healed, margin"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}\\%"


def macros(g: dict) -> dict[str, str]:
    so, sg, bench = g["speechocean"], g["speechocean_grammar"], g["benchmark"]
    bands = {b["accuracy"]: b for b in so["by_expert_accuracy"]}
    eligible = sg["utterances"] - sg["script_flagged"]
    n = sg["recognition_flags"]
    ug, tg = sg["policies"]["utterance gate"], sg["policies"]["targeted gate"]
    lo, hi = wilson(ug["false_corrections"], n)
    err = {pol: [bench[s]["policies"][pol] for s in ("corpus", "natural")] for pol in ("no gate", "utterance gate", "targeted gate")}
    right = {pol: sum(x["corrections_right"] for x in v) for pol, v in err.items()}
    asked = {pol: sum(x["questions_on_errors"] for x in v) for pol, v in err.items()}
    clean = bench["clean"]["policies"]
    m = {
        "Tau": f"{g['threshold']:.2f}",
        "WordAuroc": f"{so['word_level']['auroc']:.3f}",
        "UttAuroc": f"{so['utterance_auroc']:.3f}",
        "WordPrec": f"{so['word_level']['precision']:.2f}",
        "WordRec": f"{so['word_level']['recall']:.2f}",
        "SOTest": f"{so['test_utterances']:,}".replace(",", "{,}"),
        "SOGarbled": f"{so['garbled']:,}".replace(",", "{,}"),
        "SOGarbledPct": pct(so["garbled"] / so["test_utterances"]),
        "SOWords": f"{so['word_level']['words']:,}".replace(",", "{,}"),
        "SOWrongWords": f"{so['word_level']['wrong']:,}".replace(",", "{,}"),
        "BandLowBelow": pct(bands["0-4"]["below"]),
        "BandLowWrong": pct(bands["0-4"]["wrong"]),
        "BandHighBelow": pct(bands["9-10"]["below"]),
        "BandHighWrong": pct(bands["9-10"]["wrong"]),
        "SOScriptFlagged": str(sg["script_flagged"]),
        "SOEligible": f"{eligible:,}".replace(",", "{,}"),
        "SOFlags": str(n),
        "SOFlagRate": pct(n / eligible, 1),
        "SOFiredWellRead": str(sg["fired_well_read"]),
        "SOFiredMisread": str(sg["fired_misread"]),
        "SOScriptFlaggedPct": pct(sg["script_flagged"] / sg["utterances"]),
        "SOUttLeft": str(ug["false_corrections"]),
        "SOUttLeftRate": pct(ug["false_corrections"] / eligible, 1),
        "SOUttRemoved": pct(1 - ug["false_corrections"] / n),
        "SOUttLeftCI": f"{pct(lo, 1)}--{pct(hi, 1)}",
        "SOUttAsks": str(ug["questions"]),
        "SOUttAskRight": pct(ug["questions_on_a_misheard_word"] / ug["questions"]),
        "SOTgtLeft": str(tg["false_corrections"]),
        "SOTgtAskRight": pct(tg["questions_on_a_misheard_word"] / tg["questions"]),
        "BenchErrors": str(sum(bench[s]["errors"] for s in ("corpus", "natural"))),
        "BenchRightNone": str(right["no gate"]),
        "BenchRightUtt": str(right["utterance gate"]),
        "BenchAskUtt": str(asked["utterance gate"]),
        "BenchKeptUtt": pct(right["utterance gate"] / right["no gate"]),
        "BenchRightTgt": str(right["targeted gate"]),
        "BenchKeptTgt": pct(right["targeted gate"] / right["no gate"]),
        "CleanUtts": f"{bench['clean']['utterances']:,}".replace(",", "{,}"),
        "CleanFalseNone": str(clean["no gate"]["false_corrections"]),
        "CleanFalseMisheard": str(clean["no gate"]["false_corrections_misheard"]),
        "CleanFalseUtt": str(clean["utterance gate"]["false_corrections"]),
        "CleanFalseTgt": str(clean["targeted gate"]["false_corrections"]),
        "CleanRemovedUtt": str(clean["no gate"]["false_corrections"] - clean["utterance gate"]["false_corrections"]),
        "CleanMisheardUtt": str(clean["utterance gate"]["false_corrections_misheard"]),
    }
    return m


def prune_macros() -> dict[str, str]:
    m = {}
    reports = {name: load(f) for name, f in SETS}
    words = {0: "Zero", 4: "Four", 8: "Eight", 12: "Twelve", 16: "Sixteen"}
    for name, _ in SETS:
        cap = name.capitalize()
        for k in DEPTHS:
            for suffix, _ in VARIANTS:
                key = "probe" if k == 0 else f"probe-p{k}{suffix}"
                if k == 0 and suffix:
                    continue
                r = reports[name].get(f"{key}-logit@0.98")
                tag = ("Full" if k == 0 else f"P{words[k]}") + {"": "", "h": "H", "m": "M"}[suffix]
                if r is None:
                    m[f"Recall{tag}{cap}"] = "--"
                    m[f"Fpr{tag}{cap}"] = "--"
                    continue
                m[f"Recall{tag}{cap}"] = f"{r['recall']:.3f}"
                m[f"Fpr{tag}{cap}"] = pct(r["fpr"], 1)
    lat = load("prune-latency")
    for k in DEPTHS:
        v = lat.get(f"probe-p{k}")
        if v:
            m[f"Ms{words[k]}"] = f"{v['ms_median']:.1f}"
            m[f"Gib{words[k]}"] = f"{v['weights_mib'] / 1024:.2f}"
    for k in DEPTHS:
        v = lat.get(f"probe-p{k}m")
        if v:
            m[f"Ms{words[k]}M"] = f"{v['ms_median']:.1f}"
    m["ProbeMs"] = m.get("MsZero", "26")
    boot = load("opcurve").get("_bootstrap", {})
    tags = {"probe-logit": "Full", "probe-p8-logit": "PEight", "probe-p12-logit": "PTwelve", "probe-p16-logit": "PSixteen",
            "probe-p8h-logit": "PEightH", "probe-p12h-logit": "PTwelveH", "probe-p16h-logit": "PSixteenH",
            "probe-p8m-logit": "PEightM", "probe-p12m-logit": "PTwelveM", "probe-p16m-logit": "PSixteenM"}
    for name, tag in tags.items():
        for b, bt in (("0.02", "Two"), ("0.05", "Five")):
            x = boot.get(name, {}).get(b)
            if not x:
                continue
            m[f"Op{tag}{bt}"] = f"{x['recall']:.3f}"
            m[f"Op{tag}{bt}CI"] = f"[{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"
            m[f"Op{tag}{bt}Diff"] = f"{x['diff_vs_base']:+.3f}"
            m[f"Op{tag}{bt}DiffCI"] = f"[{x['diff_ci'][0]:+.2f}, {x['diff_ci'][1]:+.2f}]"
    return m


def table_op() -> str:
    boot = load("opcurve").get("_bootstrap", {})
    rows = [("probe-logit", "full (36)"), ("probe-p8-logit", "8 removed"), ("probe-p8m-logit", "8 removed, margin"),
            ("probe-p12-logit", "12 removed"), ("probe-p12h-logit", "12 removed, KL"), ("probe-p12m-logit", "12 removed, margin"),
            ("probe-p16-logit", "16 removed"), ("probe-p16h-logit", "16 removed, KL"), ("probe-p16m-logit", "16 removed, margin")]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Recall on natural errors at a fixed false-alarm budget on the clean set (threshold-free"
             r" comparison; scores are Yes--No logit margins). Brackets: 95\% paired bootstrap intervals (2{,}000"
             r" resamples of both sets); $\Delta$: difference from the full probe.}", r"\label{tab:op}",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{FPR $\leq$ 2\%} & \multicolumn{2}{c}{FPR $\leq$ 5\%} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Model & recall & $\Delta$ & recall & $\Delta$ \\", r"\midrule"]
    for name, label in rows:
        d = boot.get(name)
        if not d:
            continue
        cells = []
        for b in ("0.02", "0.05"):
            x = d[b]
            cells.append(f"{x['recall']:.3f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]")
            cells.append("--" if name == "probe-logit" else f"{x['diff_vs_base']:+.3f} [{x['diff_ci'][0]:+.2f}, {x['diff_ci'][1]:+.2f}]")
        lines.append((f"{label} & " + " & ".join(cells) + r" \\").replace("-0.", "$-$0.").replace("[-", "[$-$"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def table_gate(g: dict) -> str:
    sg, bench = g["speechocean_grammar"], g["benchmark"]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{What the learner hears, by gate policy ($\tau=" + f"{g['threshold']:.2f}" + r"$). Read L2 speech:"
             r" utterances whose script passes the corrector, so every correction is false and made on a transcript that differs from the script;"
             r" ``on misheard'' counts questions whose word was indeed misrecognized. Benchmark: test split,"
             r" synthesized speech.}", r"\label{tab:gate}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Read L2 speech (SpeechOcean762)} & \multicolumn{2}{c}{Benchmark, ungrammatical} & \multicolumn{2}{c}{Benchmark, grammatical} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Gate & false corr. & questions (on misheard) & corrections & questions & false corr. & questions \\", r"\midrule"]
    for pol in ("no gate", "utterance gate", "targeted gate"):
        p = sg["policies"][pol]
        e = [bench[s]["policies"][pol] for s in ("corpus", "natural")]
        c = bench["clean"]["policies"][pol]
        q = f"{p['questions']} ({p['questions_on_a_misheard_word']})" if p["questions"] else "0"
        lines.append(f"{pol} & {p['false_corrections']} & {q} & {sum(x['corrections_right'] for x in e)} & "
                     f"{sum(x['questions_on_errors'] for x in e)} & {c['false_corrections']} & {c['questions_on_clean']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def table_prune() -> str:
    reports = {name: load(f) for name, f in SETS}
    lat = load("prune-latency")
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Depth-pruned probe at target precision 0.98 (threshold fitted on the corpus train and dev"
             r" splits; ``--'': no threshold reaches the target). Scores are Yes--No logit margins. Latency: one"
             r" 12-word prefix, batch 1, median, in ms; margin-healed rows with the LoRA adapter unmerged.}",
             r"\label{tab:prune}", r"\begin{tabular}{rlrrrrrr}", r"\toprule",
             r"Removed & Model & \multicolumn{2}{c}{Corpus} & \multicolumn{2}{c}{Natural} & Clean & ms \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r" & & P & R & P & R & FPR & \\", r"\midrule"]
    for k in DEPTHS:
        for suffix, label in VARIANTS:
            if k == 0 and suffix:
                continue
            key = ("probe" if k == 0 else f"probe-p{k}{suffix}") + "-logit"
            cells = []
            any_row = False
            for name, _ in SETS:
                r = reports[name].get(f"{key}@0.98")
                any_row |= r is not None
                if name == "clean":
                    cells.append(pct(r["fpr"], 1) if r else "--")
                else:
                    cells += [f"{r['precision']:.3f}", f"{r['recall']:.3f}"] if r else ["--", "--"]
            if not any_row and suffix:
                continue
            ms = lat.get(f"probe-p{k}{'m' if suffix == 'm' else ''}", {}).get("ms_median") if suffix != "h" else None
            lines.append(f"{k} & {'full' if k == 0 else label} & " + " & ".join(cells) + f" & {ms if ms is not None else ''} \\\\")
        if k != DEPTHS[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def fit(table: str) -> str:
    """Scale a table's tabular to the text width when it is wider."""
    a, b = table.index(r"\begin{tabular}"), table.index(r"\end{tabular}") + len(r"\end{tabular}")
    return table[:a] + r"\resizebox{\linewidth}{!}{" + table[a:b] + "}" + table[b:]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    g = json.loads((paths.RESULTS / "gate.json").read_text())
    m = macros(g) | prune_macros()
    (out / "numbers.tex").write_text("% Generated by grammar_bench/paper.py; do not edit.\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    (out / "table-gate.tex").write_text(fit(table_gate(g)))
    (out / "table-prune.tex").write_text(table_prune())
    (out / "table-op.tex").write_text(fit(table_op()))
    print(f"{len(m)} macros ->", out)


if __name__ == "__main__":
    main()
