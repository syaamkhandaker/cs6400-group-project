#!/usr/bin/env python3
"""Print Tables 1-4 of the final report as LaTeX, from the saved result files.

Every number in the four tables is read from the JSON files that
``experiments/run_final.sh`` copies to ``experiments/final_results/``:

* Table 1 (retrieval quality): ``test`` in ``results_qasper_paper_test.json``,
  ``results_qasper_global_test.json`` and ``results_scifact_global_final.json``.
* Table 2 (which component helps): the ``[ndcg@10]`` entries of
  ``paired_bootstrap_test`` in the same three files.
* Table 3 (end-to-end QA): ``metrics`` in ``qa_results_qasper_test.json``.
* Table 4 (cost of each stage): ``corpus``, ``n_queries``, ``latency`` and
  ``rerank.pairs_per_query`` in the three retrieval files, and
  ``latency_ms_per_question`` in the QA file.

The code names methods differently from the report (``Hybrid + CE rerank (n=20)``
is "Union + CE (ours)"); ``NAMES`` maps them. ``\\best`` is the report's bold macro.
Only the ``tabular`` environments are printed; captions stay in the report.

Examples::
    python scripts/report_tables.py
    python scripts/report_tables.py --results-dir results --out results/report_tables.tex
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("paper", "global", "scifact")

# Code label without its "(alpha=...)" or "(n=...)" suffix -> name in the report.
NAMES = {
    "BM25": "BM25",
    "Dense (MiniLM)": "Dense",
    "Hybrid weighted": "Weighted fusion",
    "Hybrid RRF": "RRF",
    "BM25 + CE rerank": "BM25 + CE",
    "Dense + CE rerank": "Dense + CE",
    "Weighted + CE rerank": "Weighted + CE",
    "RRF + CE rerank": "RRF + CE",
    "Hybrid + CE rerank": "Union + CE (ours)",
}

# Table 1: top block (one retriever, or the two fused), bottom block (cross-encoder rows).
TABLE1_BLOCKS = [
    ["BM25", "Dense (MiniLM)", "Hybrid weighted", "Hybrid RRF"],
    ["BM25 + CE rerank", "Dense + CE rerank", "Weighted + CE rerank", "RRF + CE rerank", "Hybrid + CE rerank"],
]
TABLE1_METRICS = {
    "paper": ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"],
    "global": ["recall@10", "ndcg@10"],
    "scifact": ["recall@1", "recall@10", "mrr@10", "ndcg@10"],
}

# Table 2: block title, then rows of (label in the report, method, baseline); nDCG@10 differences.
TABLE2_BLOCKS = [
    ("Fusion, no reranking", [
        ("Weighted $-$ BM25", "Hybrid weighted", "BM25"),
        ("Weighted $-$ Dense", "Hybrid weighted", "Dense (MiniLM)"),
        ("RRF $-$ BM25", "Hybrid RRF", "BM25"),
        ("RRF $-$ Dense", "Hybrid RRF", "Dense (MiniLM)"),
        ("Weighted $-$ RRF", "Hybrid weighted", "Hybrid RRF"),
    ]),
    ("Cross-encoder on each fused list", [
        ("Weighted+CE $-$ Weighted", "Weighted + CE rerank", "Hybrid weighted"),
        ("RRF+CE $-$ RRF", "RRF + CE rerank", "Hybrid RRF"),
    ]),
    ("Union of both lists under the cross-encoder", [
        ("Union+CE $-$ Weighted+CE", "Hybrid + CE rerank", "Weighted + CE rerank"),
        ("Union+CE $-$ RRF+CE", "Hybrid + CE rerank", "RRF + CE rerank"),
    ]),
    ("Full system", [
        ("Union+CE $-$ BM25", "Hybrid + CE rerank", "BM25"),
        ("Union+CE $-$ Dense", "Hybrid + CE rerank", "Dense (MiniLM)"),
        ("Union+CE $-$ Weighted", "Hybrid + CE rerank", "Hybrid weighted"),
    ]),
]

# Table 3: methods in run order, and the columns F1, Extr., Abstr., Y/N, Unans., Ctx, Cite.
QA_METHODS = ["BM25", "Dense (MiniLM)", "Hybrid weighted", "Hybrid RRF", "RRF + CE rerank", "Hybrid + CE rerank"]
QA_METRICS = ["answer_f1", "f1_extractive", "f1_abstractive", "yes_no_em", "unanswerable_acc",
              "context_has_gold_rate", "cites_gold_rate"]
# The last QA method usually sends the same prompt as the one before it, so Ollama
# answers it from its prompt cache; Table 4 leaves it out of the generation time.
CACHED_QA_METHOD = "Hybrid + CE rerank"


def base_label(label: str) -> str:
    """'Hybrid weighted (alpha=0.70)' -> 'Hybrid weighted'; labels without the suffix are unchanged."""
    return re.sub(r" \((?:alpha|n)=[^)]*\)$", "", label)


def full_labels(run: dict) -> dict[str, str]:
    """Base label -> full label, for every method in one run_eval.py results file."""
    labels: dict[str, str] = {}
    for label in run["test"]:
        base = base_label(label)
        if base in labels:
            raise SystemExit(f"Two methods share the label {base!r}: {labels[base]!r} and {label!r}")
        labels[base] = label
    return labels


def bold_best(values: list[float]) -> list[str]:
    """Three decimals; every cell equal to the column's best (after rounding) goes in \\best{}."""
    cells = [f"{v:.3f}" for v in values]
    best = max(cells, key=float)
    return [f"\\best{{{c}}}" if c == best else c for c in cells]


def row(name: str, cells: list[str]) -> str:
    return " & ".join([name, *cells]) + " \\\\"


def table1(runs: dict[str, dict]) -> str:
    """Retrieval quality on the held-out queries; best value per column in bold."""
    methods = [m for block in TABLE1_BLOCKS for m in block]
    columns = []
    for scope, metrics in TABLE1_METRICS.items():
        labels = full_labels(runs[scope])
        for metric in metrics:
            columns.append(bold_best([runs[scope]["test"][labels[m]][metric] for m in methods]))
    lines = [
        "\\begin{tabular}{lccccc@{\\hskip 10pt}cc@{\\hskip 10pt}cccc}",
        "\\toprule",
        " & \\multicolumn{5}{c}{QASPER test, paper scope} & \\multicolumn{2}{c}{QASPER, global} "
        "& \\multicolumn{4}{c}{SciFact test} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-12}",
        "Method & R@1 & R@5 & R@10 & MRR@10 & nDCG@10 & R@10 & nDCG@10 & R@1 & R@10 & MRR@10 & nDCG@10 \\\\",
        "\\midrule",
    ]
    for i, method in enumerate(methods):
        if i == len(TABLE1_BLOCKS[0]):
            lines.append("\\midrule")
        lines.append(row(NAMES[method], [column[i] for column in columns]))
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def ci_cell(boot: dict) -> str:
    """'+0.067 [+0.052, +0.082]'; the difference is bold when its 95% interval excludes zero."""
    diff = f"{boot['mean_diff']:+.3f}"
    if boot["ci_low"] > 0 or boot["ci_high"] < 0:
        diff = f"\\textbf{{{diff}}}"
    return f"{diff} {{\\scriptsize[{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]}}"


def table2(runs: dict[str, dict]) -> str:
    """nDCG@10 differences with paired-bootstrap 95% intervals, as run_eval.py saved them."""
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Difference in nDCG@10 & QASPER test, paper scope & QASPER test, global scope & SciFact test \\\\",
        "\\midrule",
    ]
    labels = {scope: full_labels(runs[scope]) for scope in SCOPES}
    for title, rows in TABLE2_BLOCKS:
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for name, method, base in rows:
            cells = []
            for scope in SCOPES:
                key = f"{labels[scope][method]} - {labels[scope][base]} [ndcg@10]"
                cells.append(ci_cell(runs[scope]["paired_bootstrap_test"][key]))
            lines.append(row(f"\\quad {name}", cells))
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def table3(qa: dict) -> str:
    """End-to-end QA, one row per retriever; best value per column in bold."""
    metrics = qa["metrics"]
    columns = [bold_best([metrics[m][key] for m in QA_METHODS]) for key in QA_METRICS]
    lines = [
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & F1 & Extr. & Abstr. & Y/N & Unans. & Ctx & Cite \\\\",
        "\\midrule",
    ]
    lines += [row(NAMES[m], [column[i] for column in columns]) for i, m in enumerate(QA_METHODS)]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def query_embedding_ms(run: dict) -> float:
    """Query embedding is timed once for the whole batch of tune and test queries."""
    n_queries = run["n_queries"]["tune"] + run["n_queries"]["test"]
    return 1000 * run["latency"]["query_embedding_total_s"] / n_queries


def ce_rerank(run: dict) -> str:
    """'ms (pairs)' for Union + CE. run_eval.py times the largest n it ran; Table 1 uses the selected n."""
    n = max(run["args"]["rerank_n"])
    if n != run["rerank"]["selected_n"]:
        raise SystemExit(f"The CE time is for n={n} but n={run['rerank']['selected_n']} was selected; "
                         "rerun run_eval.py with only the selected --rerank-n.")
    pairs = run["rerank"]["pairs_per_query"][f"rerank[hybrid,n={n}]"]
    return f"{run['latency']['hybrid_rerank_ms_per_query_at_max_n']:.0f} ({pairs:.0f})"


def generation_range(qa: dict) -> str:
    """Range of the mean generation time over the QA methods, rounded to 100 ms."""
    times = [t["generate"] for m, t in qa["latency_ms_per_question"].items() if m != CACHED_QA_METHOD]
    return f"{round(min(times), -2):,.0f}--{round(max(times), -2):,.0f}"


def table4(runs: dict[str, dict], qa: dict) -> str:
    """Offline indexing cost and per-query time of each stage."""
    each = [runs[scope] for scope in SCOPES]
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        " & QASPER paper & QASPER global & SciFact \\\\",
        "\\midrule",
        row("Chunks indexed", [f"{r['corpus']['chunks']:,}" for r in each]),
        row("BM25 index build (s)", [f"{r['latency']['bm25_index_build_s']:.1f}" for r in each]),
        "\\midrule",
        "\\multicolumn{4}{l}{\\emph{Per query (ms)}} \\\\",
        row("\\quad Query embedding", [f"{query_embedding_ms(r):.1f}" for r in each]),
        row("\\quad Dense scoring", [f"{r['latency']['dense_score_ms_per_query']:.2f}" for r in each]),
        row("\\quad BM25 scoring", [f"{r['latency']['bm25_score_ms_per_query']:.2f}" for r in each]),
        row("\\quad CE rerank (pairs)", [ce_rerank(r) for r in each]),
        # Generation is timed only in the QA run, which uses QASPER paper scope.
        row("\\quad LLM generation", [generation_range(qa), "--", "--"]),
    ]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"])


def settings(runs: dict[str, dict], qa: dict) -> str:
    """LaTeX comments with the settings and counts the captions mention, for checking them."""
    lines = []
    for scope in SCOPES:
        r = runs[scope]
        lines.append(f"% {scope}: alpha={r['selected_alpha']}, n={r['rerank']['selected_n']}, "
                     f"test queries={r['n_queries']['test']}, documents={r['corpus']['docs']}")
    first = qa["metrics"][QA_METHODS[0]]
    lines.append(f"% QA: {first['n']} questions, {first['n_yes_no']} yes/no, top-{qa['k']} paragraphs, "
                 f"{qa['llm']['model']} at T={qa['llm']['temperature']}")
    return "\n".join(lines)


def load(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run experiments/run_final.sh first, or pass --results-dir.")
    return json.loads(path.read_text())


def main() -> None:
    args = _parse_args()
    d = args.results_dir
    runs = {
        "paper": load(d / f"results_qasper_paper_{args.qasper_tag}.json"),
        "global": load(d / f"results_qasper_global_{args.qasper_tag}.json"),
        "scifact": load(d / f"results_scifact_global_{args.scifact_tag}.json"),
    }
    qa = load(d / f"qa_results_qasper_{args.qa_tag}.json")
    # Repo-relative when possible, so a saved file does not record a local path.
    source = d.resolve().relative_to(REPO_ROOT) if d.resolve().is_relative_to(REPO_ROOT) else d
    text = "\n\n".join([
        f"% Generated by scripts/report_tables.py from {source}",
        settings(runs, qa),
        "% Table 1: retrieval quality (Section 4.1)\n" + table1(runs),
        "% Table 2: which component helps (Section 4.2)\n" + table2(runs),
        "% Table 3: end-to-end QA (Section 4.3)\n" + table3(qa),
        "% Table 4: cost of each stage (Section 4.4)\n" + table4(runs, qa),
    ]) + "\n"
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "experiments" / "final_results",
                   help="Folder with the result JSON files (default: experiments/final_results)")
    p.add_argument("--qasper-tag", default="test", help="Tag of the QASPER retrieval runs")
    p.add_argument("--scifact-tag", default="final", help="Tag of the SciFact retrieval run")
    p.add_argument("--qa-tag", default="test", help="Tag of the QA run")
    p.add_argument("--out", type=Path, help="Also write the tables to this file")
    return p.parse_args()


if __name__ == "__main__":
    main()
