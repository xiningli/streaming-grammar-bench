"""The paper's figures, from the result files (no GPU, no network).

    python -m grammar_bench.figures      # -> results/figures/*.pdf, *.png, *.csv

Each figure is also written as a CSV table, so the numbers are readable without the colors.
"""

from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from grammar_bench import gate, paths  # noqa: E402

OUT = paths.RESULTS / "figures"

# Categorical slots in fixed order (validated: CVD-safe on white; below 3:1 contrast for
# orange/aqua/yellow, so every series also has a marker shape and a direct label).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DEPTHS = (0, 4, 8, 12, 16)
SETS = (("corpus", "report"), ("natural", "report-natural"), ("clean", "report-clean"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name: str, header: list[str], rows: list[list]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name)


def load(name: str) -> dict:
    p = paths.RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---- confidence ----

def fig_bands(g: dict) -> None:
    bands = g["speechocean"]["by_expert_accuracy"]
    thr = g["threshold"]
    labels = [b["accuracy"] for b in bands]
    x = range(len(bands))
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    w = 0.38
    a = ax.bar([i - w / 2 - 0.01 for i in x], [100 * b["below"] for b in bands], w, color=BLUE, label=f"held below τ={thr:.2f}")
    b = ax.bar([i + w / 2 + 0.01 for i in x], [100 * b["wrong"] for b in bands], w, color=ORANGE, hatch="///",
               edgecolor="white", linewidth=0, label="misrecognized")
    for bars in (a, b):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(x), [f"{l}\n(n={b['words']})" for l, b in zip(labels, bands)])
    ax.set_xlabel("experts' word accuracy (SpeechOcean762 test)")
    ax.set_ylabel("% of recognized words")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "confidence-by-accuracy", ["accuracy", "words", "mean_conf", "below_tau", "misrecognized"],
         [[b["accuracy"], b["words"], round(b["mean_conf"], 3), round(b["below"], 3), round(b["wrong"], 3)] for b in bands])


def fig_roc(g: dict, test: list[dict]) -> None:
    table = gate.so_words(test)
    y = [int(w["wrong"]) for w in table]
    s = [1 - w["conf"] for w in table]
    fpr, tpr, _ = roc_curve(y, s)
    uy = [int(r["garbled"]) for r in test]
    us = [1 - min((c for _, c in r["hyp"]), default=0.0) for r in test]
    ufpr, utpr, _ = roc_curve(uy, us)
    thr = g["threshold"]
    tp = sum(w["conf"] < thr and w["wrong"] for w in table)
    fp = sum(w["conf"] < thr and not w["wrong"] for w in table)
    pt = (fp / (len(y) - sum(y)), tp / sum(y))
    wl, ul = g["speechocean"]["word_level"]["auroc"], g["speechocean"]["utterance_auroc"]

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls="--")
    ax.plot(fpr, tpr, color=BLUE, label=f"word misrecognized\n(AUROC {wl:.3f})")
    ax.plot(ufpr, utpr, color=ORANGE, ls="-.", label=f"utterance has an error,\nmin. word conf. (AUROC {ul:.3f})")
    ax.plot(*pt, "o", color=BLUE, ms=8, mec="white", mew=2)
    ax.annotate(f"τ={thr:.2f}", pt, xytext=(-34, 6), textcoords="offset points", fontsize=8, color=INK)
    ax.legend(loc="lower right", fontsize=7)
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    step = max(1, len(fpr) // 200)
    save(fig, "confidence-roc", ["level", "fpr", "tpr"],
         [["word", round(a, 4), round(b, 4)] for a, b in zip(fpr[::step], tpr[::step])]
         + [["utterance", round(a, 4), round(b, 4)] for a, b in zip(ufpr, utpr)])


def fig_sweep(g: dict) -> None:
    sw = g["speechocean"]["sweep"]
    thr = g["threshold"]
    t = [r["threshold"] for r in sw]
    p = [r["precision"] for r in sw]
    r_ = [r["recall"] for r in sw]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    ax.axvline(thr, color=BASE, lw=1)
    ax.text(thr + 0.01, 0.04, f"τ={thr:.3f} (fit on train)", fontsize=7, color=INK2)
    ax.plot(t, p, color=BLUE, marker="o", ms=4)
    ax.plot(t, r_, color=ORANGE, marker="s", ms=4, ls="--")
    ax.text(t[-1] + 0.01, p[-1], "precision", fontsize=8, va="center")
    ax.text(t[-1] + 0.01, r_[-1], "recall", fontsize=8, va="center")
    ax.set_xlabel("confidence threshold τ (word held if conf < τ)")
    ax.set_ylabel("misrecognized-word detection")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.02)
    save(fig, "confidence-sweep", ["threshold", "precision", "recall"],
         [[a, round(b or 0, 4), round(c or 0, 4)] for a, b, c in zip(t, p, r_)])


POLICIES = (("no gate", "none"), ("utterance gate", "utterance"), ("targeted gate", "targeted"))
Q = "question (in panel 1: on a misheard word)"


def stack(ax, i, segs, n, rows, panel, pol):
    bottom = 0
    for label, v, color, hatch in segs:
        ax.bar(i, 100 * v / n, 0.62, bottom=100 * bottom / n, color=color, hatch=hatch, edgecolor="white",
               linewidth=1.5, label=label)
        if v / n > 0.07:
            ax.text(i, 100 * (bottom + v / 2) / n, f"{v}", ha="center", va="center", fontsize=7, color=INK)
        bottom += v
        rows.append([panel, pol, label, v, n])


def fig_gate(g: dict) -> None:
    """What the learner hears, by policy: read L2 speech (SpeechOcean762) and the benchmark sets."""
    so = g["speechocean_grammar"]
    bench = g["benchmark"]
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    rows = []
    # Read L2 speech: every flag is false and on a transcript that differs from the script (which passes the corrector).
    ax = axes[0]
    n = so["recognition_flags"]
    for i, (pol, _) in enumerate(POLICIES):
        p = so["policies"][pol]
        stack(ax, i, [("false correction, misheard (panel 1: or misread)", p["false_corrections"], ORANGE, ""),
                      (Q, p["questions_on_a_misheard_word"], YELLOW, "..."),
                      ("question on a word heard right (panel 1)", p["questions"] - p["questions_on_a_misheard_word"], AQUA, "//")],
              n, rows, "speechocean", pol)
    ax.set_title(f"read L2 speech (SpeechOcean762):\nfalse corrections, n={n}", fontsize=8)
    # Benchmark: right corrections on the two error sets, false ones on the clean set.
    ax = axes[1]
    err = sum(bench[s]["errors"] for s in ("corpus", "natural"))
    for i, (pol, _) in enumerate(POLICIES):
        p = [bench[s]["policies"][pol] for s in ("corpus", "natural")]
        right, asked = sum(x["corrections_right"] for x in p), sum(x["questions_on_errors"] for x in p)
        stack(ax, i, [("correction", right, BLUE, ""), (Q, asked, YELLOW, "..."),
                      ("missed", err - right - asked, GRID, "")], err, rows, "benchmark-errors", pol)
    ax.set_title(f"benchmark, ungrammatical:\ncorpus + natural, n={err}", fontsize=8)
    ax = axes[2]
    c = bench["clean"]
    fired = c["policies"]["no gate"]["false_corrections"]
    for i, (pol, _) in enumerate(POLICIES):
        p = c["policies"][pol]
        stack(ax, i, [("false correction, misheard (panel 1: or misread)", p["false_corrections_misheard"], ORANGE, ""),
                      ("false correction, corrector", p["false_corrections"] - p["false_corrections_misheard"], ORANGE, "xx"),
                      (Q, p["questions_on_clean"], YELLOW, "...")], fired, rows, "benchmark-clean", pol)
    ax.set_title(f"benchmark, grammatical: flags\nof {c['utterances']} utterances, n={fired}", fontsize=8)
    for ax in axes[:3]:
        ax.set_xticks(range(3), [s for _, s in POLICIES], fontsize=7)
        ax.set_xlabel("gate", fontsize=8)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of the panel's n")
    # Legend panel: one entry per outcome, in the order they stack.
    axes[3].axis("off")
    seen = {}
    for ax in axes[:3]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    axes[3].legend(list(seen.values()), list(seen.keys()), loc="center left", fontsize=7, title="what the learner hears",
                   title_fontsize=7)
    fig.tight_layout()
    save(fig, "gate-outcomes", ["panel", "policy", "outcome", "count", "of"], rows)


def fig_tradeoff(g: dict) -> None:
    """Utterance gate: what each threshold removes and what it costs."""
    so = g["speechocean_grammar"]["fired_cases"]
    bench = [c for s in ("corpus", "natural", "clean") for c in g["benchmark"][s]["fired_cases"]]
    taus = [x / 100 for x in range(0, 61)]
    series = [
        ("read L2 speech: false corrections left", BLUE, "-", "o",
         lambda t: sum(c["conf_u"] >= t for c in so) / len(so)),
        ("benchmark: right corrections kept", ORANGE, "--", "s",
         lambda t: sum(c["conf_u"] >= t for c in bench if c["error"]) / sum(c["error"] for c in bench)),
        ("benchmark: false corrections left", AQUA, "-.", "^",
         lambda t: sum(c["conf_u"] >= t for c in bench if not c["error"]) / sum(not c["error"] for c in bench)),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    thr = g["threshold"]
    ax.axvline(thr, color=BASE, lw=1)
    ax.text(thr + 0.005, 3, f"τ={thr:.2f}", fontsize=7, color=INK2)
    rows = []
    for label, color, ls, marker, f in series:
        ys = [100 * f(t) for t in taus]
        ax.plot(taus, ys, color=color, ls=ls, marker=marker, markevery=10, mec="white", label=label)
        rows += [[label, t, round(y, 2)] for t, y in zip(taus, ys)]
    ax.set_xlim(0, 0.6)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(0, 102)
    ax.set_xlabel("confidence threshold τ (ask if any word < τ)")
    ax.set_ylabel("% of the no-gate count")
    save(fig, "gate-tradeoff", ["series", "tau", "percent"], rows)


# ---- pruning ----

def fig_influence() -> None:
    order = json.loads((paths.RESULTS / "prune-order.json").read_text())
    bi, drop = order["bi"], order["order"]
    removed = {l: i for i, l in enumerate(drop[:16])}
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    colors = [ORANGE if l in removed else BLUE for l in range(len(bi))]
    ax.bar(range(len(bi)), bi, 0.75, color=colors)
    for l, rank in removed.items():
        ax.text(l, bi[l] + 0.012, str(rank + 1), ha="center", fontsize=6, color=INK2)
    ax.set_yscale("log")
    ax.set_xlabel("decoder layer (Qwen3-4B-Instruct-2507)")
    ax.set_ylabel("block influence (log)")
    ax.set_xticks(range(0, len(bi), 2))
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=ORANGE), Patch(color=BLUE)], ["removed in the 16-layer cut (number = order)", "kept"],
              fontsize=7, loc="upper right")
    save(fig, "block-influence", ["layer", "bi", "removal_rank"],
         [[l, round(v, 5), removed.get(l, -1) + 1 if l in removed else ""] for l, v in enumerate(bi)])


def prune_points(report: dict, healed: str, target: str = "0.98") -> list[tuple[int, dict | None]]:
    """Scored by the Yes-No logit margin (no saturation near P = 1); healed: "", "h" or "m"."""
    out = []
    for k in DEPTHS:
        if healed and 0 < k < 8:
            continue
        name = "probe" if k == 0 else f"probe-p{k}{healed}"
        out.append((k, report.get(f"{name}-logit@{target}")))
    return out


def fig_prune() -> None:
    reports = {name: load(f) for name, f in SETS}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    rows = []
    for ax, (name, _) in zip(axes, SETS):
        rep = reports[name]
        metric = "fpr" if name == "clean" else "recall"
        for healed, color, marker, ls, label in (("", BLUE, "o", "-", "pruned"), ("h", ORANGE, "s", "--", "healed, KL"),
                                                 ("m", AQUA, "^", "-.", "healed, margin")):
            pts = [(k, r[metric]) for k, r in prune_points(rep, healed) if r and r.get(metric) is not None]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, [100 * y for y in ys], color=color, marker=marker, ls=ls, mec="white", mew=1, label=label)
            for k, v in pts:
                rows.append([name, label, k, metric, round(v, 4)])
        # Depths where no threshold reached the target precision.
        miss = [k for k, r in prune_points(rep, "") if r is None and k > 0]
        for k in miss:
            ax.text(k, 2, "×", ha="center", color=INK2, fontsize=9)
        ax.set_xticks(DEPTHS)
        ax.set_xlim(-1, 17)
        ax.set_xlabel("layers removed (of 36)")
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("false-alarm rate (%)" if name == "clean" else "recall at precision ≥ 0.98 (%)")
        ax.set_ylim(0, 100 if name != "clean" else max(12, ax.get_ylim()[1]))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.06, "× = no threshold reaches the target precision on the tuning split", ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "prune-recall", ["set", "model", "layers_removed", "metric", "value"], rows)


def fig_cost() -> None:
    lat = load("prune-latency")
    if not lat:
        print("skip prune-cost (run: python -m grammar_bench.prune latency)")
        return
    pts = sorted((int(k.rsplit("-p", 1)[-1]), v) for k, v in lat.items() if not k.endswith("m"))
    healed = sorted((int(k.rsplit("-p", 1)[-1][:-1]), v) for k, v in lat.items() if k.endswith("m"))
    ks = [k for k, _ in pts]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    axes[0].plot(ks, [v["ms_median"] for _, v in pts], color=BLUE, marker="o", mec="white")
    for k, v in pts:
        axes[0].annotate(f"{v['ms_median']:.1f}", (k, v["ms_median"]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7)
    if healed:
        axes[0].plot([k for k, _ in healed], [v["ms_median"] for _, v in healed], color=AQUA, marker="^", ls="-.", mec="white",
                     label="healed, LoRA unmerged")
        axes[0].plot([], [], color=BLUE, marker="o", label="pruned")
        axes[0].legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("latency, batch 1 (ms, median)")
    axes[1].plot(ks, [v["weights_mib"] / 1024 for _, v in pts], color=BLUE, marker="o", mec="white")
    for k, v in pts:
        axes[1].annotate(f"{v['weights_mib'] / 1024:.2f}", (k, v["weights_mib"] / 1024), xytext=(0, 6), textcoords="offset points",
                         ha="center", fontsize=7)
    axes[1].set_ylabel("weights (GiB, nf4)")
    for ax in axes:
        ax.set_xticks(ks)
        ax.set_xlabel("layers removed (of 36)")
        lo, hi = ax.get_ylim()
        ax.set_ylim(0, hi * 1.12)
    fig.tight_layout()
    save(fig, "prune-cost", ["model", "layers_removed", "ms_median", "ms_p90", "weights_mib"],
         [["pruned", k, v["ms_median"], v.get("ms_p90"), v["weights_mib"]] for k, v in pts]
         + [["healed-margin", k, v["ms_median"], v.get("ms_p90"), v["weights_mib"]] for k, v in healed])


def fig_opcurve() -> None:
    """Recall on natural errors against the clean false-alarm rate, threshold swept."""
    oc = load("opcurve")
    if not oc:
        print("skip opcurve (run: python -m grammar_bench.opcurve ...)")
        return
    sfx = "-logit" if "probe-logit" in oc else ""
    panels = [
        ("depth (no healing)", [("probe", "full (36 layers)"), ("probe-p8", "8 removed"), ("probe-p12", "12 removed"),
                                ("probe-p16", "16 removed")]),
        ("16 removed: healing", [("probe", "full (36 layers)"), ("probe-p16", "pruned"), ("probe-p16h", "healed, KL"),
                                 ("probe-p16m", "healed, margin")]),
    ]
    styles = [(BLUE, "-"), (ORANGE, "--"), (AQUA, "-."), (YELLOW, ":")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    rows = []
    for ax, (title, models) in zip(axes, panels):
        for (name, label), (color, ls) in zip(models, styles):
            key = name + sfx
            if key not in oc:
                continue
            pts = oc[key]["curve"]
            xs, ys = [100 * f for f, _ in pts], [100 * r for _, r in pts]
            ax.step(xs, ys, where="post", color=color, ls=ls, label=label)
            rows += [[title, key, x, y] for x, y in zip(xs, ys)]
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("false alarms on grammatical speech (%)")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("recall on natural errors (%)")
    fig.tight_layout()
    save(fig, "prune-opcurve", ["panel", "model", "fpr_pct", "recall_pct"], rows)


def main() -> None:
    fig_influence()
    fig_prune()
    fig_cost()
    fig_opcurve()
    g = load("gate")
    if g:
        fig_bands(g)
        fig_sweep(g)
        fig_roc(g, gate.so_load("test"))
        if "benchmark" in g:
            fig_gate(g)
            fig_tradeoff(g)


if __name__ == "__main__":
    main()
