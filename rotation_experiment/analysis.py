"""Rotation experiment, step 3: statistics of O, E and L across the four rotations.

Reads the outputs of ``rotation_experiment/run.py`` (one or both planners) and
the configuration file, and compares every configuration with its own rotated
copies - rotation I (0 deg), II (90), III (180), IV (270). The unit of analysis
is the base configuration (10 000 of them), so every test is paired / repeated
measures over the four copies of the same problem.

Per planner and per metric (O opened, E expanded, L path moves):

* **descriptives per rotation** - mean, sd, median, IQR;
* **within-configuration dispersion** - range (max - min over the 4 copies),
  relative range (range / mean), sd, and the share of configurations whose
  four values are identical (*invariance rate*);
* **variance share** - within-configuration (rotation) sum of squares over the
  total: how much of the metric's variation is due to turning the map rather
  than to which problem it is;
* **paired differences vs 0 deg** - mean and median of ``M(k) - M(0)``, a
  bootstrap 95 % CI of the mean (resampling configurations), Wilcoxon
  signed-rank p (Holm-corrected over the three rotations);
* **Friedman test** over the four rotations with Kendall's W (effect size)
  and the mean rank of each rotation - a systematic orientation preference
  (e.g. the encoder favouring the orientation it was trained in) shows here;
* **best rotation** - how often each rotation gives the smallest value.

For L also: the share of optimal routes (``L == D_OPT``) per rotation and the
mean ``L / D_OPT``; for classical A* every violation of Assumption I
(``L != D_OPT``) is listed. Routes are compared in the original frame
(``P`` rotated back): the share of configurations whose four routes are the
same cells.

With both planners: Neural A* vs A* on the same execution (``E`` ratio) and on
the same configuration (is the within-configuration range of Neural A* larger
than A*'s? paired Wilcoxon). Everything is also split by map split (train /
valid / test: seen in training or not) and by ``D_OPT`` tercile.

Usage:
    python rotation_experiment/analysis.py
    python rotation_experiment/analysis.py --planners astar   # only one CSV
    python rotation_experiment/analysis.py --splits test      # only maps of the test split
    python rotation_experiment/analysis.py --model B          # a retrained model

Writes ``rotation_experiment/results/rotation_analysis.{md,json}`` and figures in
``rotation_experiment/results/figures/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from rotation_experiment.core import ROTATIONS_DEG, SEP, parse_path, parse_rc, unrotate_rc_deg  # noqa: E402

try:  # scipy is pinned in requirements.txt; tests are skipped (p = None) without it
    from scipy import stats as sps
except ImportError:  # pragma: no cover
    sps = None

OUT_DIR = Path(__file__).resolve().parent / "results"
METRICS = ("O", "E", "L")
NAMES = {"astar": "A*", "neural": "Neural A*"}
FILES = {"astar": "astar_rotation_experiment.csv", "neural": "neural_astar_rotation_experiment.csv"}
ROMAN = {0: "I (0°)", 90: "II (90°)", 180: "III (180°)", 270: "IV (270°)"}
COLORS = {"astar": "#257de0", "neural": "#f47230"}  # dataviz palette, slots 1-2 (validated pair)
SHAPE = (config.MAP_SIZE, config.MAP_SIZE)


# --------------------------------------------------------------------------- loading
def load_results(path: Path, configs: pd.DataFrame) -> pd.DataFrame:
    """One planner's CSV, checked (4 rotations per ID) and joined to the configurations."""
    df = pd.read_csv(path, sep=SEP, dtype={"P": str}, keep_default_na=False)
    counts = df.groupby("ID")["ROT"].nunique()
    incomplete = counts[counts != len(ROTATIONS_DEG)]
    if len(incomplete):
        print(f"warning: {path.name}: {len(incomplete)} configuration(s) without all 4 rotations dropped",
              file=sys.stderr)
        df = df[~df["ID"].isin(incomplete.index)]
    return df.merge(configs[["ID", "SPLIT", "D_OPT"]], on="ID", how="left")


def wide(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """``ID x ROT`` table of one metric, columns in `ROTATIONS_DEG` order."""
    return df.pivot(index="ID", columns="ROT", values=metric)[list(ROTATIONS_DEG)].astype(float)


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n: int = 2000, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean."""
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def holm(pvalues: List[Optional[float]]) -> List[Optional[float]]:
    """Holm-Bonferroni adjusted p-values (None passes through)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    order = sorted(idx, key=lambda i: pvalues[i])
    out: List[Optional[float]] = list(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[i]))
        out[i] = running
    return out


def _wilcoxon_normal(d: np.ndarray) -> float:
    """Wilcoxon signed-rank, zeros dropped, normal approximation with tie correction (scipy-free)."""
    d = d[d != 0]
    n = len(d)
    ranks = pd.Series(np.abs(d)).rank(method="average").values
    w_plus = ranks[d > 0].sum()
    _, t = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (t ** 3 - t).sum() / 48.0
    z = (w_plus - n * (n + 1) / 4.0) / math.sqrt(var) if var > 0 else 0.0
    return math.erfc(abs(z) / math.sqrt(2.0))


def _chi2_sf(x: float, df: int) -> float:
    """Survival function of chi2 for integer df (closed forms; scipy-free)."""
    if df % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, df // 2):
            term *= (x / 2) / i
            total += term
        return math.exp(-x / 2) * total
    total = math.erfc(math.sqrt(x / 2))
    term = math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    for i in range(1, (df + 1) // 2):
        total += term
        term *= x / (2 * i + 1)
    return total


def wilcoxon_p(d: np.ndarray) -> Optional[float]:
    """Two-sided Wilcoxon signed-rank p of paired differences (1.0 if all zero)."""
    if not np.any(d != 0):
        return 1.0
    if sps is None:
        return _wilcoxon_normal(np.asarray(d, dtype=float))
    return float(sps.wilcoxon(d, zero_method="wilcox").pvalue)


def friedman(w: pd.DataFrame) -> Dict:
    """Friedman test over the rotations, Kendall's W, mean rank per rotation."""
    ranks = w.rank(axis=1).mean().to_dict()
    out = {"mean_rank": {int(k): float(v) for k, v in ranks.items()}, "chi2": None, "p": None, "kendall_w": None}
    if len(w) < 2 or not np.any(w.nunique(axis=1) > 1):
        return out
    n, k = w.shape
    if sps is not None:
        res = sps.friedmanchisquare(*[w[c].values for c in w.columns])
        chi2, p = float(res.statistic), float(res.pvalue)
    else:  # same statistic as scipy (tie-corrected), chi2 tail in closed form
        r = w.rank(axis=1).values
        chi2 = 12.0 / (n * k * (k + 1)) * (r.sum(axis=0) ** 2).sum() - 3.0 * n * (k + 1)
        ties = sum((c ** 3 - c).sum() for c in (np.unique(row, return_counts=True)[1] for row in w.values))
        chi2 /= 1.0 - ties / (n * k * (k * k - 1))
        p = _chi2_sf(chi2, k - 1)
    out.update(chi2=chi2, p=p, kendall_w=chi2 / (n * (k - 1)))
    return out


def metric_summary(w: pd.DataFrame, rng: np.random.Generator) -> Dict:
    """Every statistic of one metric for one planner (see the module docstring)."""
    values = w.values
    mean_c = values.mean(axis=1, keepdims=True)
    rng_c = values.max(axis=1) - values.min(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(mean_c[:, 0] > 0, rng_c / mean_c[:, 0], 0.0)
    ss_within = float(((values - mean_c) ** 2).sum())
    ss_total = float(((values - values.mean()) ** 2).sum())
    per_rot = {}
    for deg in ROTATIONS_DEG:
        x = w[deg].values
        per_rot[deg] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                        "median": float(np.median(x)), "q1": float(np.quantile(x, .25)),
                        "q3": float(np.quantile(x, .75))}
    deltas, ps = {}, []
    for deg in ROTATIONS_DEG[1:]:
        d = (w[deg] - w[0]).values
        lo, hi = bootstrap_ci(d, rng)
        p = wilcoxon_p(d)
        ps.append(p)
        deltas[deg] = {"mean": float(d.mean()), "median": float(np.median(d)), "ci95": [lo, hi],
                       "share_higher": float((d > 0).mean()), "share_lower": float((d < 0).mean()),
                       "share_equal": float((d == 0).mean()), "wilcoxon_p": p}
    for deg, p in zip(ROTATIONS_DEG[1:], holm(ps)):
        deltas[deg]["wilcoxon_p_holm"] = p
    minimum = values.min(axis=1, keepdims=True)
    is_best = values == minimum
    best = (is_best / is_best.sum(axis=1, keepdims=True)).mean(axis=0)  # ties shared
    return {
        "n_configs": int(len(w)),
        "per_rotation": per_rot,
        "invariance_rate": float((rng_c == 0).mean()),
        "range": {"mean": float(rng_c.mean()), "median": float(np.median(rng_c)),
                  "p90": float(np.quantile(rng_c, .9)), "max": float(rng_c.max())},
        "relative_range": {"mean": float(rel.mean()), "median": float(np.median(rel)),
                           "p90": float(np.quantile(rel, .9))},
        "within_sd_mean": float(values.std(axis=1, ddof=1).mean()),
        "variance_share_within": ss_within / ss_total if ss_total > 0 else 0.0,
        "delta_vs_0": deltas,
        "friedman": friedman(w),
        "best_rotation_share": {int(d): float(b) for d, b in zip(ROTATIONS_DEG, best)},
        "_range": rng_c, "_rel": rel,  # kept for figures and comparisons, not serialised
    }


def route_summary(df: pd.DataFrame) -> Dict:
    """Optimality of L and identity of the four routes in the original frame."""
    l_opt = {}
    for deg in ROTATIONS_DEG:
        sub = df[df["ROT"] == deg]
        solved = sub["L"] >= 0
        l_opt[deg] = {"optimal_share": float((sub["L"] == sub["D_OPT"]).mean()),
                      "mean_opt_ratio": float((sub.loc[solved, "L"] / sub.loc[solved, "D_OPT"]).mean()),
                      "no_path": int((~solved).sum())}
    same_len = df.groupby("ID")["L"].nunique().eq(1).mean()
    same_route = []
    for _, grp in df.groupby("ID"):
        routes = set()
        for deg, p in zip(grp["ROT"], grp["P"]):
            cells = parse_path(p)
            routes.add(frozenset(unrotate_rc_deg(rc, int(deg), SHAPE) for rc in cells))
        same_route.append(len(routes) == 1)
    violations = df[df["L"] != df["D_OPT"]][["ID", "ROT", "L", "D_OPT"]]
    return {"per_rotation": l_opt, "same_length_share": float(same_len),
            "same_route_share": float(np.mean(same_route)),
            "suboptimal_executions": int(len(violations)),
            "suboptimal_examples": violations.head(20).to_dict("records")}


def strata(df: pd.DataFrame, rng: np.random.Generator) -> Dict:
    """Invariance rate and mean relative range of E (and optimal share) by split and D_OPT tercile."""
    cfg = df.groupby("ID")[["SPLIT", "D_OPT"]].first()
    cfg["seen"] = np.where(cfg["SPLIT"] == "train", "train (seen)", "valid+test (unseen)")
    cfg["dist"] = pd.qcut(cfg["D_OPT"], 3, labels=["short", "medium", "long"], duplicates="drop").astype(str)
    out = {}
    for col in ("seen", "dist"):
        out[col] = {}
        for level, ids in cfg.groupby(col).groups.items():
            sub = df[df["ID"].isin(ids)]
            row = {"n_configs": int(len(ids))}
            for m in METRICS:
                s = metric_summary(wide(sub, m), rng)
                row[m] = {"invariance_rate": s["invariance_rate"], "relative_range_mean": s["relative_range"]["mean"],
                          "variance_share_within": s["variance_share_within"]}
            row["L_optimal_share"] = float((sub["L"] == sub["D_OPT"]).mean())
            out[col][str(level)] = row
    return out


def compare(dfs: Dict[str, pd.DataFrame], summaries: Dict) -> Dict:
    """Neural A* against A* on the same executions and the same configurations."""
    a, n = dfs["astar"], dfs["neural"]
    j = a.merge(n, on=["ID", "ROT"], suffixes=("_a", "_n"))
    out = {"n_executions": int(len(j))}
    for m in ("O", "E"):
        ratio = j[f"{m}_n"] / j[f"{m}_a"]
        out[f"{m}_ratio_neural_over_astar"] = {
            "mean": float(ratio.mean()), "median": float(ratio.median()),
            "per_rotation": {int(d): float(ratio[j["ROT"] == d].mean()) for d in ROTATIONS_DEG},
            "share_neural_more": float((ratio > 1).mean())}
    for m in METRICS:
        ids = sorted(set(a["ID"]) & set(n["ID"]))
        ra = pd.Series(summaries["astar"][m]["_rel"], index=wide(a, m).index).loc[ids].values
        rn = pd.Series(summaries["neural"][m]["_rel"], index=wide(n, m).index).loc[ids].values
        d = rn - ra
        out[f"{m}_relative_range"] = {"neural_mean": float(rn.mean()), "astar_mean": float(ra.mean()),
                                      "share_neural_larger": float((d > 0).mean()),
                                      "share_equal": float((d == 0).mean()), "wilcoxon_p": wilcoxon_p(d)}
    return out


# --------------------------------------------------------------------------- report
def fmt_p(p: Optional[float]) -> str:
    return "n/a" if p is None else ("< 1e-300" if p == 0 else f"{p:.2g}")


def report(summaries: Dict, routes: Dict, strat: Dict, comp: Optional[Dict]) -> str:
    """Markdown report."""
    lines = ["# Rotation experiment: O, E and L under quarter turns", "",
             "Unit: base configuration (map, S, G); each seen at rotations I (0°), II (90°), III (180°), IV (270°). "
             "O = opened nodes, E = expanded nodes, L = path moves. Paired tests over configurations.", ""]
    for key, summ in summaries.items():
        name = NAMES[key]
        lines += [f"## {name}", "", f"Configurations: {summ['E']['n_configs']}.", ""]
        lines += ["| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for m in METRICS:
            s = summ[m]
            for deg in ROTATIONS_DEG:
                r = s["per_rotation"][deg]
                if deg == 0:
                    dtxt, dmed, ptxt = "-", "-", "-"
                else:
                    d = s["delta_vs_0"][deg]
                    dtxt = f"{d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
                    dmed, ptxt = f"{d['median']:+.1f}", fmt_p(d["wilcoxon_p_holm"])
                lines.append(f"| {m} | {ROMAN[deg]} | {r['mean']:.2f} | {r['sd']:.2f} | {r['median']:.1f} | {dtxt} | "
                             f"{dmed} | {ptxt} | {s['friedman']['mean_rank'][deg]:.3f} |")
        lines += ["", "| metric | invariance rate | mean range | median range | p90 range | mean rel. range | "
                  "within-config variance share | Friedman p | Kendall's W |", "|---|---|---|---|---|---|---|---|---|"]
        for m in METRICS:
            s = summ[m]
            f = s["friedman"]
            w = "n/a" if f["kendall_w"] is None else f"{f['kendall_w']:.4f}"
            lines.append(f"| {m} | {s['invariance_rate']:.1%} | {s['range']['mean']:.2f} | {s['range']['median']:.1f} | "
                         f"{s['range']['p90']:.1f} | {s['relative_range']['mean']:.2%} | "
                         f"{s['variance_share_within']:.2%} | {fmt_p(f['p'])} | {w} |")
        r = routes[key]
        lines += ["", "Routes: " + ", ".join(
            f"{ROMAN[d]} optimal {r['per_rotation'][d]['optimal_share']:.1%} "
            f"(L/D_OPT {r['per_rotation'][d]['mean_opt_ratio']:.4f})" for d in ROTATIONS_DEG) + ".",
            f"Same length on all four copies: {r['same_length_share']:.1%}; same cells (original frame): "
            f"{r['same_route_share']:.1%}; suboptimal executions: {r['suboptimal_executions']}.", ""]
        if key == "astar":
            verdict = "holds" if r["suboptimal_executions"] == 0 else "VIOLATED - see JSON for examples"
            lines += [f"**Assumption I (A* optimal on every copy): {verdict}.**", ""]
        best = summ["E"]["best_rotation_share"]
        lines += ["Rotation with the fewest expansions (ties shared): " +
                  ", ".join(f"{ROMAN[d]} {best[d]:.1%}" for d in ROTATIONS_DEG) + ".", ""]
        lines += ["### By split and by distance", "", "| stratum | n | E invariance | E mean rel. range | "
                  "O mean rel. range | L invariance | L optimal |", "|---|---|---|---|---|---|---|"]
        for col in ("seen", "dist"):
            for level, row in strat[key][col].items():
                lines.append(f"| {level} | {row['n_configs']} | {row['E']['invariance_rate']:.1%} | "
                             f"{row['E']['relative_range_mean']:.2%} | {row['O']['relative_range_mean']:.2%} | "
                             f"{row['L']['invariance_rate']:.1%} | {row['L_optimal_share']:.1%} |")
        lines.append("")
    if comp:
        lines += ["## Neural A* vs A*", "", f"Executions matched: {comp['n_executions']}.", ""]
        for m in ("O", "E"):
            c = comp[f"{m}_ratio_neural_over_astar"]
            lines.append(f"- {m} ratio Neural/A*: mean {c['mean']:.3f}, median {c['median']:.3f}; Neural opens/expands "
                         f"more in {c['share_neural_more']:.1%} of executions; per rotation " +
                         ", ".join(f"{ROMAN[d]} {c['per_rotation'][d]:.3f}" for d in ROTATIONS_DEG) + ".")
        for m in METRICS:
            c = comp[f"{m}_relative_range"]
            lines.append(f"- {m} within-configuration relative range: Neural {c['neural_mean']:.2%} vs A* "
                         f"{c['astar_mean']:.2%}; Neural larger in {c['share_neural_larger']:.1%} of configurations, "
                         f"equal in {c['share_equal']:.1%} (Wilcoxon p {fmt_p(c['wilcoxon_p'])}).")
        lines.append("")
    return "\n".join(lines)


def figures(summaries: Dict, out_dir: Path) -> List[str]:
    """ECDF of the within-configuration relative range, and mean Δ vs 0° with 95 % CIs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9})
    paths = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, m in zip(axes, METRICS):
        for key, summ in summaries.items():
            x = np.sort(summ[m]["_rel"] * 100)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=2, color=COLORS[key], label=NAMES[key])
        ax.set_title(f"{m}: spread over the 4 rotations")
        ax.set_xlabel("range / mean within configuration (%)")
    axes[0].set_ylabel("share of configurations ≤ x")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    p = out_dir / "relative_range_ecdf.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    offsets = {k: o for k, o in zip(summaries, np.linspace(-0.12, 0.12, len(summaries)))}
    for ax, m in zip(axes, METRICS):
        for key, summ in summaries.items():
            degs = ROTATIONS_DEG[1:]
            mean = [summ[m]["delta_vs_0"][d]["mean"] for d in degs]
            lo = [mean[i] - summ[m]["delta_vs_0"][d]["ci95"][0] for i, d in enumerate(degs)]
            hi = [summ[m]["delta_vs_0"][d]["ci95"][1] - mean[i] for i, d in enumerate(degs)]
            xs = np.arange(len(degs)) + offsets[key]
            ax.errorbar(xs, mean, yerr=[lo, hi], fmt="o", ms=8, lw=2, capsize=0, color=COLORS[key], label=NAMES[key])
        ax.axhline(0, color="#9c9c9c", lw=1)
        ax.set_xticks(range(3), [ROMAN[d] for d in ROTATIONS_DEG[1:]])
        ax.set_title(f"{m}: mean change vs rotation I (0°)")
    axes[0].set_ylabel("M(rotation) − M(0°), 95% CI")
    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    p = out_dir / "delta_vs_0.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))
    return paths


def strip_private(obj):
    """Drop the ``_``-prefixed arrays before JSON serialisation."""
    if isinstance(obj, dict):
        return {str(k): strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=OUT_DIR, help="folder with the CSVs")
    parser.add_argument("--configs", type=Path, default=None)
    parser.add_argument("--planners", nargs="+", choices=("astar", "neural"), default=None,
                        help="default: every planner whose CSV exists")
    parser.add_argument("--out", type=Path, default=None, help="report path (.md); JSON beside it")
    parser.add_argument("--splits", nargs="+", choices=("train", "valid", "test"), default=None,
                        help="only configurations on maps of these splits (e.g. --splits test)")
    parser.add_argument("--model", choices=("A", "B", "C"), default="A",
                        help="which Neural A* results to analyse (A = released checkpoint, default)")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252 (no Δ, °)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rng = np.random.default_rng(args.seed)
    if args.model == "A":
        NAMES["neural"] = "Neural A* (original model)"
    else:
        FILES["neural"] = f"neural_astar_{args.model}_rotation_experiment.csv"
        NAMES["neural"] = {"B": "Neural A* (model B, paper recipe retrained)",
                           "C": "Neural A* (rotation-resistant model)"}[args.model]
    cfg_path = args.configs or args.dir / "configurations.csv"
    configs = pd.read_csv(cfg_path, sep=SEP)
    tag = "" if args.model == "A" else f"_{args.model}"
    if args.splits:
        configs = configs[configs["SPLIT"].isin(args.splits)]
        tag += "_" + "_".join(sorted(args.splits))
    planners = args.planners or [k for k in FILES if (args.dir / FILES[k]).exists()]
    if args.model != "A" and "neural" not in planners:
        print(f"no results for model {args.model} ({FILES['neural']}); run rotation_experiment/run.py "
              f"--planner neural --model {args.model} first", file=sys.stderr)
        return 1
    if not planners:
        print(f"no experiment CSV in {args.dir}", file=sys.stderr)
        return 1
    dfs = {k: load_results(args.dir / FILES[k], configs) for k in planners}
    if args.splits:
        dfs = {k: df[df["ID"].isin(configs["ID"])] for k, df in dfs.items()}
    summaries = {k: {m: metric_summary(wide(df, m), rng) for m in METRICS} for k, df in dfs.items()}
    routes = {k: route_summary(df) for k, df in dfs.items()}
    strat = {k: strata(df, rng) for k, df in dfs.items()}
    comp = compare(dfs, summaries) if {"astar", "neural"} <= set(dfs) else None

    out_md = args.out or args.dir / f"rotation_analysis{tag}.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    md = report(summaries, routes, strat, comp)
    if args.splits:
        md = md.replace("# Rotation experiment: O, E and L under quarter turns",
                        f"# Rotation experiment: O, E and L under quarter turns - maps of split(s) {', '.join(args.splits)} only", 1)
    fig_dir = out_md.parent / ("figures" + tag)
    figs = [] if args.no_figures else figures(summaries, fig_dir)
    if figs:
        md += "\n" + "\n".join(f"![{Path(p).stem}]({fig_dir.name}/{Path(p).name})" for p in figs) + "\n"
    out_md.write_text(md, encoding="utf-8")
    out_md.with_suffix(".json").write_text(json.dumps(strip_private(
        {"metrics": summaries, "routes": routes, "strata": strat, "neural_vs_astar": comp,
         "scipy": sps is not None, "splits": args.splits}), indent=2))
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
