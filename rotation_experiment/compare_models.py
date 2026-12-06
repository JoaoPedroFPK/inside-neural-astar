"""Compare the original and the rotation-resistant Neural A* on the rotation experiment.

Classical A* is the reference. Internally the models keep the keys of the
files they come from: A = **original model**, C = **rotation-resistant model**,
B = the paper recipe retrained by us (optional, ``--models A B C``).


* **A** - the checkpoint released with the paper;
* **B** - retrained with the paper's recipe (does B reproduce A, including A's
  orientation bias?);
* **C** - the same recipe on training data holding all four quarter turns of
  every map (does rotation augmentation remove the bias?).

Inputs: ``astar_rotation_experiment.csv`` and whichever of
``neural_astar_rotation_experiment.csv`` (A), ``neural_astar_B_...`` and
``neural_astar_C_...`` exist in ``rotation_experiment/results/``.

Per model:

* **paper metrics** on every execution, against classical A* on the same
  execution (upstream's definitions, `neural_astar.utils.training`):
  ``Opt`` = share of paths as short as A*'s, ``Exp`` = mean of
  ``max(0, (E_A* - E) / E_A*)``, ``Hmean`` = their harmonic mean - per rotation
  and pooled;
* **orientation bias** - per configuration, the *quarter-turn gap*
  ``mean(M_90, M_270) - mean(M_0, M_180)`` and the *half-turn gap*
  ``M_180 - M_0`` for E and for optimality (0/1), with bootstrap 95 % CIs and
  Wilcoxon p; Friedman's test and Kendall's W of E over the four rotations;
* **rotation dispersion** - mean within-configuration relative range of E and
  the share of configurations with the same E on all four copies.

Between models (paired by configuration, Holm-corrected Wilcoxon): the
quarter-turn gap of E, the relative range of E, and the mean E over the four
rotations.

Training-set caveat: B and C were trained on the 800 ``train`` maps (C on their
four turns), so on those maps C has seen every rotated copy. ``--splits test``
restricts everything to the 100 test maps, which no model saw in any
orientation - that is the clean comparison.

Usage:
    python rotation_experiment/compare_models.py
    python rotation_experiment/compare_models.py --splits test

Writes ``rotation_experiment/results/compare_models{_test}.{md,json}`` and
figures in ``results/figures_models{_test}/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rotation_experiment.analysis import (  # noqa: E402
    bootstrap_ci,
    fmt_p,
    friedman,
    holm,
    load_results,
    strip_private,
    wide,
    wilcoxon_p,
)
from rotation_experiment.core import ROTATIONS_DEG, SEP  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"
MODEL_FILES = {"A": "neural_astar_rotation_experiment.csv",
               "B": "neural_astar_B_rotation_experiment.csv",
               "C": "neural_astar_C_rotation_experiment.csv"}
ASTAR_FILE = "astar_rotation_experiment.csv"
LABEL = {"A*": "A* (classical)", "A": "Original model", "B": "Model B (retrained, paper recipe)",
         "C": "Rotation-resistant model"}
#: short names for the tables
SHORT = {"A": "original", "B": "B", "C": "rotation-resistant"}
#: dataviz reference palette, categorical slots 1-4 in fixed order
COLORS = {"A*": "#257de0", "A": "#f47230", "B": "#00b894", "C": "#f2a600"}
MARKERS = {"A*": "s", "A": "o", "B": "^", "C": "D"}
ROMAN = {0: "I (0°)", 90: "II (90°)", 180: "III (180°)", 270: "IV (270°)"}


def paper_metrics(j: pd.DataFrame) -> Dict[str, float]:
    """Upstream's Opt / Exp / Hmean on joined rows (``*_m`` model, ``*_a`` A*)."""
    p_opt = float((j["L_m"] == j["L_a"]).mean())
    p_exp = float(np.maximum((j["E_a"] - j["E_m"]) / j["E_a"], 0.0).mean())
    h = 2.0 / (1.0 / (p_opt + 1e-10) + 1.0 / (p_exp + 1e-10))
    return {"opt": p_opt, "exp": p_exp, "hmean": float(h), "e_mean": float(j["E_m"].mean()),
            "o_mean": float(j["O_m"].mean()), "e_ratio": float((j["E_m"] / j["E_a"]).mean())}


def gaps(w: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Per-configuration quarter-turn and half-turn gaps of a wide ``ID x ROT`` table."""
    return {"quarter": ((w[90] + w[270]) / 2 - (w[0] + w[180]) / 2).values,
            "half": (w[180] - w[0]).values}


def describe(x: np.ndarray, rng) -> Dict[str, object]:
    """Mean, bootstrap CI and Wilcoxon p (vs 0) of a per-configuration quantity."""
    lo, hi = bootstrap_ci(x, rng)
    return {"mean": float(np.mean(x)), "ci95": [lo, hi], "wilcoxon_p": wilcoxon_p(x)}


def model_summary(j: pd.DataFrame, rng) -> Dict[str, object]:
    """Everything reported for one model (rows of the model joined to A*)."""
    out: Dict[str, object] = {"paper": {"pooled": paper_metrics(j)}}
    out["paper"]["per_rotation"] = {int(d): paper_metrics(j[j["ROT"] == d]) for d in ROTATIONS_DEG}
    e = wide(j.rename(columns={"E_m": "E"}), "E")
    opt = j.assign(OPT=(j["L_m"] == j["D_OPT"]).astype(float)).pivot(index="ID", columns="ROT", values="OPT")[list(ROTATIONS_DEG)]
    ge, go = gaps(e), gaps(opt)
    base = (e[0] + e[180]).mean() / 2
    out["bias"] = {
        "E_quarter_gap": describe(ge["quarter"], rng), "E_half_gap": describe(ge["half"], rng),
        "E_quarter_gap_relative": float(ge["quarter"].mean() / base) if base else 0.0,
        "opt_quarter_gap": describe(go["quarter"], rng), "opt_half_gap": describe(go["half"], rng),
        "E_friedman": friedman(e),
    }
    vals = e.values
    rel = (vals.max(axis=1) - vals.min(axis=1)) / vals.mean(axis=1)
    out["dispersion"] = {"E_relative_range_mean": float(rel.mean()),
                         "E_invariance_rate": float((vals.max(axis=1) == vals.min(axis=1)).mean())}
    means = {int(d): describe(e[d].values, rng) for d in ROTATIONS_DEG}
    out["E_per_rotation"] = {d: {"mean": m["mean"], "ci95": m["ci95"]} for d, m in means.items()}
    out["opt_per_rotation"] = {int(d): float(opt[d].mean()) for d in ROTATIONS_DEG}
    out["_per_config"] = {"E_quarter_gap": pd.Series(ge["quarter"], index=e.index),
                          "E_relative_range": pd.Series(rel, index=e.index),
                          "E_mean": pd.Series(vals.mean(axis=1), index=e.index)}
    return out


def astar_reference(a: pd.DataFrame, rng) -> Dict[str, object]:
    """The same E statistics for classical A* (the no-bias reference)."""
    e = wide(a, "E")
    ge = gaps(e)
    vals = e.values
    return {"E_per_rotation": {int(d): {"mean": float(e[d].mean()), "ci95": list(bootstrap_ci(e[d].values, rng))}
                               for d in ROTATIONS_DEG},
            "E_quarter_gap": describe(ge["quarter"], rng),
            "E_relative_range_mean": float(((vals.max(axis=1) - vals.min(axis=1)) / vals.mean(axis=1)).mean()),
            "opt_per_rotation": {int(d): float((a[a["ROT"] == d]["L"] == a[a["ROT"] == d]["D_OPT"]).mean())
                                 for d in ROTATIONS_DEG}}


def pairwise(summaries: Dict[str, Dict]) -> List[Dict[str, object]]:
    """Paired Wilcoxon between every two models on three per-configuration quantities (Holm)."""
    models = list(summaries)
    rows = []
    for key in ("E_quarter_gap", "E_relative_range", "E_mean"):
        block = []
        for i in range(len(models)):
            for k in range(i + 1, len(models)):
                x, y = models[i], models[k]
                sx, sy = summaries[x]["_per_config"][key], summaries[y]["_per_config"][key]
                ids = sx.index.intersection(sy.index)
                d = (sy.loc[ids] - sx.loc[ids]).values
                block.append({"quantity": key, "pair": f"{SHORT[y]} - {SHORT[x]}", "mean_diff": float(d.mean()),
                              "share_second_lower": float((d < 0).mean()), "wilcoxon_p": wilcoxon_p(d)})
        for row, p in zip(block, holm([r["wilcoxon_p"] for r in block])):
            row["wilcoxon_p_holm"] = p
        rows += block
    return rows


def report(summaries: Dict, ref: Dict, pairs: List[Dict], n: int, splits) -> str:
    """Markdown report."""
    scope = "maps of the test split only (never seen in training, in any orientation)" if splits == ["test"] else (
        f"maps of split(s) {', '.join(splits)}" if splits else "all 1000 maps (800 of them are training maps)")
    L = [f"# Original vs rotation-resistant Neural A* under rotation - {scope}", "",
         f"Configurations: {n} (x 4 rotations). Opt/Exp/Hmean as in upstream (vs classical A* on the same execution). "
         "Quarter-turn gap = mean(90°, 270°) - mean(0°, 180°) per configuration; half-turn gap = 180° - 0°.", "",
         "## Paper metrics per rotation", "", "| model | rotation | Opt | Exp | Hmean | E mean | E / E(A*) |",
         "|---|---|---|---|---|---|---|"]
    for m, s in summaries.items():
        for d in list(ROTATIONS_DEG) + ["pooled"]:
            r = s["paper"]["pooled"] if d == "pooled" else s["paper"]["per_rotation"][d]
            L.append(f"| {SHORT[m]} | {'pooled' if d == 'pooled' else ROMAN[d]} | {r['opt']:.3f} | {r['exp']:.3f} | "
                     f"{r['hmean']:.3f} | {r['e_mean']:.1f} | {r['e_ratio']:.3f} |")
    L += ["", f"Classical A*: E mean per rotation " + ", ".join(
        f"{ROMAN[d]} {ref['E_per_rotation'][d]['mean']:.1f}" for d in ROTATIONS_DEG) +
        f"; quarter-turn gap {ref['E_quarter_gap']['mean']:+.2f}; optimal routes " +
        ", ".join(f"{ROMAN[d]} {ref['opt_per_rotation'][d]:.1%}" for d in ROTATIONS_DEG) + ".", "",
        "## Orientation bias", "",
        "| model | E quarter-turn gap [95% CI] | relative | p | E half-turn gap [95% CI] | p | optimal-share quarter-turn gap | p | Friedman W (E) | E rel. range | E invariant |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in summaries.items():
        b, dsp = s["bias"], s["dispersion"]
        q, h, oq = b["E_quarter_gap"], b["E_half_gap"], b["opt_quarter_gap"]
        w = b["E_friedman"]["kendall_w"]
        L.append(f"| {SHORT[m]} | {q['mean']:+.2f} [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}] | {b['E_quarter_gap_relative']:+.1%} | "
                 f"{fmt_p(q['wilcoxon_p'])} | {h['mean']:+.2f} [{h['ci95'][0]:+.2f}, {h['ci95'][1]:+.2f}] | {fmt_p(h['wilcoxon_p'])} | "
                 f"{oq['mean']:+.3f} | {fmt_p(oq['wilcoxon_p'])} | {'n/a' if w is None else f'{w:.3f}'} | "
                 f"{dsp['E_relative_range_mean']:.1%} | {dsp['E_invariance_rate']:.1%} |")
    L += ["", f"Classical A* reference: quarter-turn gap {ref['E_quarter_gap']['mean']:+.3f}, "
          f"E relative range {ref['E_relative_range_mean']:.2%}.", "", "## Between models (paired by configuration)", "",
          "| quantity | difference | mean | share where the second is lower | p (Holm) |", "|---|---|---|---|---|"]
    for r in pairs:
        L.append(f"| {r['quantity']} | {r['pair']} | {r['mean_diff']:+.3f} | {r['share_second_lower']:.1%} | {fmt_p(r['wilcoxon_p_holm'])} |")
    L.append("")
    return "\n".join(L)


def figures(summaries: Dict, ref: Dict, out_dir: Path) -> List[Path]:
    """E per rotation and optimal share per rotation, one marker series per model."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9})
    series = {"A*": {"E": ref["E_per_rotation"], "opt": ref["opt_per_rotation"]}}
    for m, s in summaries.items():
        series[m] = {"E": s["E_per_rotation"], "opt": s["opt_per_rotation"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    offs = dict(zip(series, np.linspace(-0.18, 0.18, len(series))))
    for key, s in series.items():
        xs = np.arange(4) + offs[key]
        mean = [s["E"][d]["mean"] for d in ROTATIONS_DEG]
        err = [[mean[i] - s["E"][d]["ci95"][0] for i, d in enumerate(ROTATIONS_DEG)],
               [s["E"][d]["ci95"][1] - mean[i] for i, d in enumerate(ROTATIONS_DEG)]]
        ax1.errorbar(xs, mean, yerr=err, fmt=MARKERS[key], ms=8, lw=2, capsize=0, color=COLORS[key], label=LABEL[key])
        ax2.plot(xs, [100 * s["opt"][d] for d in ROTATIONS_DEG], MARKERS[key], ms=8, color=COLORS[key], label=LABEL[key])
    for ax in (ax1, ax2):
        ax.set_xticks(range(4), [ROMAN[d] for d in ROTATIONS_DEG])
    ax1.set_title("Expanded nodes E (mean, 95% CI)")
    ax2.set_title("Optimal routes (% of configurations)")
    ax1.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    path = out_dir / "models_per_rotation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=OUT_DIR)
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_FILES), default=["A", "C"],
                        help="A = original model, C = rotation-resistant model (default); B = paper recipe retrained")
    parser.add_argument("--splits", nargs="+", choices=("train", "valid", "test"), default=None)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rng = np.random.default_rng(args.seed)
    configs = pd.read_csv(args.dir / "configurations.csv", sep=SEP)
    tag = ""
    if args.splits:
        configs = configs[configs["SPLIT"].isin(args.splits)]
        tag = "_" + "_".join(sorted(args.splits))
    models = args.models
    missing = [m for m in models if not (args.dir / MODEL_FILES[m]).exists()]
    if not models or missing:
        print(f"missing results for model(s) {missing or list(MODEL_FILES)}", file=sys.stderr)
        return 1
    keep = lambda df: df[df["ID"].isin(configs["ID"])]  # noqa: E731
    a = keep(load_results(args.dir / ASTAR_FILE, configs))
    summaries = {}
    for m in models:
        nm = keep(load_results(args.dir / MODEL_FILES[m], configs))
        j = nm.merge(a[["ID", "ROT", "O", "E", "L"]], on=["ID", "ROT"], suffixes=("_m", "_a"))
        summaries[m] = model_summary(j, rng)
    ref = astar_reference(a, rng)
    pairs = pairwise(summaries) if len(summaries) > 1 else []
    md = report(summaries, ref, pairs, int(a["ID"].nunique()), args.splits)
    figs = [] if args.no_figures else figures(summaries, ref, args.dir / f"figures_models{tag}")
    if figs:
        md += "\n" + "\n".join(f"![{p.stem}]({p.parent.name}/{p.name})" for p in figs) + "\n"
    out_md = args.dir / f"compare_models{tag}.md"
    out_md.write_text(md, encoding="utf-8")
    out_md.with_suffix(".json").write_text(json.dumps(strip_private(
        {"models": models, "splits": args.splits, "summaries": summaries, "astar": ref, "pairwise": pairs}), indent=2))
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
