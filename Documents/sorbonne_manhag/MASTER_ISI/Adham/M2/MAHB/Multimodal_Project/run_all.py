"""Run all four plain-Python notebooks in isolated processes, without rewriting them."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BOOKS = {"baseline": "multimodal_fusion_lab_student.ipynb", "H1": "02_H1_Robustness.ipynb",
         "H2": "03_H2_Missing_Modalities.ipynb", "H3": "04_H3_Light_Adaptation.ipynb"}


def execute(which, mode):
    """The supplied cells are plain Python. Show last expressions as Jupyter would."""
    os.chdir(ROOT)
    os.environ["MULTIMODAL_MODE"] = mode
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    import pandas as pd

    nb_path = ROOT / BOOKS[which]
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    results = ROOT/"results"/mode/which
    figures = ROOT/"figures"/mode/which
    for target in (results, figures):
        target.mkdir(parents=True, exist_ok=True)
    table_count = figure_count = 0

    def display(*items):
        nonlocal table_count
        for item in items:
            if item is None:
                continue
            if which == "baseline" and isinstance(item, (pd.Series, pd.DataFrame)):
                table_count += 1
                item.to_csv(results / f"table_{table_count:02d}.csv")
            print(item)

    def save_plots(*args, **kwargs):
        nonlocal figure_count
        for number in plt.get_fignums():
            fig = plt.figure(number)
            figure_count += 1
            fig.savefig(figures / f"figure_{figure_count:02d}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    if which == "baseline":
        plt.show = save_plots
    ns = {"__name__": "__main__", "display": display}
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        # Quick mode loads just the TP definitions, then uses a 100-sample smoke test.
        if which == "baseline" and mode == "quick" and i not in (1, 8, 14, 16, 17, 19, 20):
            continue
        source = "".join(cell["source"])
        tag = f"{nb_path.name} / cell {i+1}"
        print(tag, flush=True)
        tree = ast.parse(source, filename=tag)
        if which == "baseline" and mode == "quick" and i == 20:
            # Load the original training functions, skipping the large example below them.
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, tag, "exec"), ns)
        if which == "baseline" and i == 1:
            # Only the legacy notebook's numeric models require this filter.
            # Leave MODALITIES, the generator, and the notebook file untouched.
            ns["MODS"] = [m for m in ns["MODALITIES"] if m in ("img", "sig", "tab")]
            print("Original TP numeric models:", ns["MODS"], "| data:", ns["MODALITIES"])
        if last is not None:
            display(eval(compile(ast.Expression(last.value), tag, "eval"), ns))
    if which == "baseline":
        if mode == "quick":
            # Use the generator's own 224 px default, the TP model and the TP fit function.
            dataset = ns["make_dataset"]("A", n=100, seed=0)
            assert dataset.img.shape == (100, 1, 224, 224)
            assert len(dataset.text) == 100
            train, _, test = ns["split_dataset"](dataset, seed=0)
            print("Quick baseline", dataset.img.shape, dataset.text[0])
            ns["plot_samples"](train, n=2)
            net = ns["FusionNet"]("concat", ns["MODS"], head="linear")
            ns["fit"](net, train, epochs=2, bs=16)
            logits = ns["predict_logits"](net, test, bs=16)
            display(pd.DataFrame([{"test_accuracy": ns["acc"](logits, test.y),
                                   "pixels_per_side": dataset.img.shape[-1]}]))
        save_plots()
    print(f"Finished {which} ({mode})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Run the full TP and three-seed experiments")
    modes.add_argument("--quick", action="store_true", help="Smoke test and short H1–H3 runs (default)")
    parser.add_argument("--only", choices=BOOKS, help="Run only this notebook")
    parser.add_argument("--worker", choices=BOOKS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    mode = "full" if args.full else "quick"
    if args.worker:
        execute(args.worker, mode)
        return
    for key in ([args.only] if args.only else BOOKS):
        target = ROOT/"results"/mode/key
        target.mkdir(parents=True,exist_ok=True)
        print(f"Running {BOOKS[key]}  →  {target}",flush=True)
        with (target/"run.log").open("w",encoding="utf-8") as log:
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--"+mode, "--worker", key]
            with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                  errors="replace", env={**os.environ,"PYTHONIOENCODING":"utf-8"}) as proc:
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise SystemExit(f"Failed in {key}. See {target / 'run.log'}")
    print(f"Done. Check results/{mode} and figures/{mode}.")


if __name__ == "__main__":
    main()
