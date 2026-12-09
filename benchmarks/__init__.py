"""The four open-ended benchmarks: prompt sets (benchmarks/data, the exact prompts and order behind the paper's
tables) and each benchmark's official checker.

    ifeval    541 prompts, google/IFEval, prompt-level strict accuracy (checker from lm_eval)
    ifbench   300 prompts, allenai/IFBench test set, prompt-level strict accuracy (checker from the IFBench repo)
    muldimif  500 prompts, Junjie-Ye/MulDimIF, seed-42 stratified 125 per difficulty, all constraints must pass
    collie    300 prompts, COLLIE-v1 paragraph and passage structures, seed-42 stratified, programmatic checker

Checkers that are not pip packages are found through environment variables pointing at a clone of their repository:
IFBENCH_DIR (github.com/allenai/IFBench) and MULDIMIF_DIR (github.com/Junjie-Ye/MulDimIF). COLLIE needs the
`collie` package from github.com/princeton-nlp/Collie and `dill` (each record stores its pickled constraint).
"""
import base64
import json
import os
import sys

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NAMES = ("ifeval", "ifbench", "muldimif", "collie")


def load(name, limit=None):
    """List of records, each a dict with 'question' plus the fields its checker needs."""
    if name not in NAMES:
        raise ValueError(f"unknown benchmark {name}: choose from {NAMES}")
    with open(os.path.join(DATA, f"{name}.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def _repo(var):
    path = os.environ.get(var)
    if not path:
        raise RuntimeError(f"set {var} to a clone of the benchmark's repository (see benchmarks/__init__.py)")
    return path


def _ifeval(text, r):
    from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict
    inp = InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"], prompt=r["question"],
                       kwargs=r["kwargs"])
    return bool(test_instruction_following_strict(inp, text).follow_all_instructions)


def _ifbench(text, r):
    path = _repo("IFBENCH_DIR")
    if path not in sys.path:
        sys.path.insert(0, path)
    import evaluation_lib
    inp = evaluation_lib.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"],
                                      prompt=r["question"], kwargs=r["kwargs"])
    return bool(evaluation_lib.test_instruction_following_strict(inp, {r["question"]: text}).follow_all_instructions)


def _muldimif(text, r):
    root = _repo("MULDIMIF_DIR")
    for path in (os.path.join(root, "Code"), os.path.join(root, "Code", "evaluation")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import evaluation
    # the official check() judges each constraint by its original name
    verdicts = [bool(evaluation.get_instance(f"{c[0]}_{c[1]}").check(c[-1], text)) for c in r["constraints"]]
    return bool(verdicts) and all(verdicts)


def _collie(text, r):
    import collie  # noqa: F401  (fail loudly here: unpickling the constraint needs the package)
    import dill
    constraint = dill.loads(base64.b64decode(r["constraint_b64"]))
    try:
        return bool(constraint.check(text, r["targets"]))
    except Exception:  # a checker error on a response counts as a failure
        return False


_CHECKERS = {"ifeval": _ifeval, "ifbench": _ifbench, "muldimif": _muldimif, "collie": _collie}


def is_correct(name, text, record):
    """The benchmark's official verdict on a response. An empty response always counts as a failure."""
    if not text.strip():
        return False
    return _CHECKERS[name](text, record)
