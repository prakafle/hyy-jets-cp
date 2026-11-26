"""Matrix element behind the optimal observables OO1, OO2: CPHJJ_OO_ME = EFT (heavy-top, default) or OL (one-loop, m_t).

Both are cached per event (columns OO{1,2}_{OL,EFT}_{level}). Runs for the EFT observables carry the suffix _eft;
scripts taking --run stop if the run and CPHJJ_OO_ME disagree.
"""
import os
import sys

ME = os.environ.get("CPHJJ_OO_ME", "EFT").strip().upper()
if ME not in ("EFT", "OL"):
    raise SystemExit(f"oo_me: CPHJJ_OO_ME must be EFT or OL, not {ME!r}")

SUFFIX = "_eft" if ME == "EFT" else ""
BASE_RUN = os.environ.get("CPHJJ_BASE_RUN", "nominal")
PAPER_RUN = BASE_RUN + SUFFIX                     # default --run of the scripts
LABEL = {"EFT": "heavy-top (EFT) matrix element", "OL": "one-loop matrix element"}[ME]
SHORT = {"EFT": "EFT", "OL": "one-loop"}[ME]
OTHER = "OL" if ME == "EFT" else "EFT"


def col(var, level="reco_grp", me=None):
    """col("OO1") -> "OO1_EFT_reco_grp";  col("OO2", "hs_pt", "OL") -> "OO2_OL_hs_pt"."""
    return f"{var}_{me or ME}_{level}"


def short_col(var, me=None):
    """Cache key without level: "OO1_EFT"."""
    return f"{var}_{me or ME}"


def run_is_eft(name):
    return os.path.basename(str(name).rstrip("/")).endswith("_eft")


def check_run(name):
    """Stop if the run directory and the selected matrix element disagree."""
    if name is None:
        return
    want = "EFT" if run_is_eft(name) else "OL"
    if want != ME:
        raise SystemExit(f"oo_me: run {os.path.basename(str(name).rstrip('/'))} belongs to CPHJJ_OO_ME={want}, "
                         f"but CPHJJ_OO_ME={ME}. EFT results go to the derived run {BASE_RUN}_eft.")


def _check_argv():
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--run" and i + 1 < len(a):
            check_run(a[i + 1])
        elif x.startswith("--run="):
            check_run(x.split("=", 1)[1])


_check_argv()
