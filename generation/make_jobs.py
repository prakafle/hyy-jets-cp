#!/usr/bin/env python3
"""Write MG5 + Pythia8 + Delphes batch jobs for a sample of samples.py.

  python3 make_jobs.py bkg_vbf                    # all jobs -> condor/bkg_vbf/
  python3 make_jobs.py bkg_vbf --smoke 5000       # one test job, 5000 LHE events, seed first_seed-1000
  python3 make_jobs.py signal_paper --outdir DIR  # write the cards only
  python3 make_jobs.py bkg_aajj --build-gridpack  # gridpack samples: build the gridpack first (one job)

Gridpack jobs unpack the gridpack on scratch, run ./run.sh and then call the Pythia8 interface and Delphes
themselves, writing the same files MG5 would (Events/run_01/..., Cards/run_card.dat, results.dat, and the
"Matched cross-section" line). Re-shower samples (reshower_from) run Pythia8 + Delphes on the LHE files of an
existing production. Every job writes STATUS_OK or STATUS_SHORT: MG5 exits 0 even when it cannot reach nevents.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import samples  # noqa: E402
import scheduler  # noqa: E402

MG5_TEMPLATE = """{nb_core}import model {model}

{defines}

{processes}

output {run_dir}
shell cp {py8_clean} {run_dir}/Cards/pythia8_card_default.dat

launch {run_dir}
shower=Pythia8
detector=Delphes
reweight={reweight}
0

set nevents {nevents}
set iseed {seed}
{run_card}

set use_syst False

{pythia8_card}
{delphes_card}
{reweight_card}0
"""

# gridpack build: parton level only
MG5_GRIDPACK_TEMPLATE = """{nb_core}import model {model}

{defines}

{processes}

output {run_dir}
shell cp {py8_clean} {run_dir}/Cards/pythia8_card_default.dat

launch {run_dir}
shower=OFF
detector=OFF
reweight=OFF
0

set gridpack True
set nevents 10000
set iseed {seed}
{run_card}

set use_syst False

0
"""

# loop-induced samples: parton level (+ reweighting) only; the job script showers with SHOWER_TAIL
MG5_LOOP_TEMPLATE = """set acknowledged_v3.1_syntax True --no_save
{nb_core}import model {model}

{defines}

{processes}

output {run_dir}
shell cp {py8_clean} {run_dir}/Cards/pythia8_card_default.dat

launch {run_dir}
shower=OFF
detector=OFF
reweight={reweight}
0

set nevents {nevents}
set iseed {seed}
{run_card}

set use_syst False

{reweight_card}0
"""

PY8_SEED = """
! --- Random seed (per job, same as the MG5 iseed) ---
Random:setSeed           = on
Random:seed              = {seed}
"""

# what MG5 3.5.5 appends to the Pythia8 card for an LHEF + MLM run; Main:subrun and Beams:LHEF must come last
PY8_LHEF = """
! --- Technical settings MG5 adds when it runs the shower (gridpack jobs call the interface directly) ---
Beams:frameType          = 4
Beams:setProductionScalesFromLHEF = on
Check:epTolErr           = 1.0000000000e-02
{qweed}LHEFInputs:nSubruns      = 1
Main:subrun              = 0
Beams:LHEF               = unweighted_events.lhe.gz
"""

SH_TEMPLATE = """#!/bin/bash
{mg5_env}
cd {mg5_dir}
./bin/mg5_aMC {txt}

# MG5 exits 0 even when it cannot reach the requested number of events: flag short jobs
RUN={run_dir}
LHE=$RUN/Events/run_01/unweighted_events.lhe.gz
N=0
[ -f "$LHE" ] && N=$(zcat "$LHE" | grep -c "<event>")
rm -f "$RUN/STATUS_OK" "$RUN/STATUS_SHORT"
if [ "$N" -ge {nevents} ]; then echo "$N" > "$RUN/STATUS_OK"; else echo "$N of {nevents}" > "$RUN/STATUS_SHORT"; fi
echo "LHE events: $N (target {nevents})"
"""

GP_BUILD_SH_TEMPLATE = """#!/bin/bash
{mg5_env}
# MG5 3.5.5 runs 'ulimit -n' as a program; without one it splits combine_events and, in gridpack mode,
# deletes the survey events before merging them. generation/bin/ulimit wraps the shell builtin.
export PATH={wrapper_dir}:$PATH
PROC={run_dir}
[ -e "$PROC" ] && {{ echo "$PROC exists: remove it before rebuilding the gridpack"; exit 1; }}
cd {mg5_dir}
./bin/mg5_aMC {txt}
TAR=$PROC/run_01_gridpack.tar.gz
[ -s "$TAR" ] || {{ echo "no gridpack produced ($TAR)"; exit 1; }}
cp "$TAR" {gridpack}
# MG5 3.5.5 gridrun divides by an unfilled cross section with >= 80 channels: patch the gridpack
python3 {patcher} {gridpack} || {{ echo "patch_gridpack.py failed"; exit 1; }}
echo "gridpack: {gridpack} ($(du -h {gridpack} | cut -f1))"
{rwgt_build}"""

# MG5 3.5.5 gridpack runs never apply the reweight card, so the jobs reweight explicitly (GP_REWEIGHT) with
# matrix elements compiled once here on a 200-event test run
GP_RWGT_BUILD = """# reweighting MEs, compiled once into {rwgt_dir} (jobs reuse them)
RW={rwgt_dir}
[ -e "$RW" ] && {{ echo "$RW exists: keep it (remove by hand only to rebuild)"; exit 0; }}
T=$(mktemp -d /tmp/rwgt_build_XXXXXX)
cd "$T" && tar xzf {gridpack} && ./run.sh 200 1 > gridrun_test.log 2>&1
mkdir -p madevent/Events/GridRun_1 && cp events.lhe.gz madevent/Events/GridRun_1/unweighted_events.lhe.gz
{{ echo "change rwgt_dir $RW"; cat {rwgt_card}; }} > madevent/Cards/reweight_card.dat
(cd madevent && echo "reweight GridRun_1 -f" | ./bin/madevent) > {rwgt_log} 2>&1
echo "reweight test exit code: $?"
zcat madevent/Events/GridRun_1/unweighted_events.lhe.gz | grep -c "<wgt id=" | sed 's/^/rwgt weights in the test file: /'
ls "$RW" | head
echo "test dir kept: $T"
"""

GP_REWEIGHT = """
# 1b. CP reweighting with the precompiled MEs. Each job uses its own copy of rwgt_dir: MG5 writes the param card
# of each reweighting point into it, so a shared one would mix the couplings of concurrent jobs.
[ -d {rwgt_dir} ] || {{ echo "no {rwgt_dir}: rebuild the gridpack (make_jobs.py --build-gridpack)"; exit 1; }}
cp -r {rwgt_dir} "$WORK/rwgt_dir"
mkdir -p madevent/Events/GridRun_{seed}
mv events.lhe.gz madevent/Events/GridRun_{seed}/unweighted_events.lhe.gz
{{ echo "change rwgt_dir $WORK/rwgt_dir"; cat {rwgt_card}; }} > madevent/Cards/reweight_card.dat
cp madevent/Cards/reweight_card.dat "$RUN/Cards/reweight_card.dat"
(cd madevent && echo "reweight GridRun_{seed} -f" | ./bin/madevent) > "$RUN/reweight.log" 2>&1
echo "reweight exit code: $?"
mv madevent/Events/GridRun_{seed}/unweighted_events.lhe.gz events.lhe.gz
zcat events.lhe.gz | head -c 2000000 | grep -q "<wgt id=" && echo "LHE has reweighting weights" \
  || {{ echo "REWEIGHT FAILED: no <wgt> in the LHE file (see $RUN/reweight.log)"; exit 1; }}
"""

# Jobs that shower outside MG5 (gridpack and re-shower samples): <header> + <parton part> + SHOWER_TAIL
EXT_SH_HEAD = """#!/bin/bash
{mg5_env}
RUN={run_dir}
EV=$RUN/Events/run_01
{check}
[ -e "$RUN" ] && {{ echo "$RUN exists: remove it before rerunning this job"; exit 1; }}
mkdir -p "$EV" "$RUN/Cards"
WORK=$(mktemp -d "${{_CONDOR_SCRATCH_DIR:-/tmp}}/{base}_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
"""

GP_PARTON = """
# 1. parton level from the gridpack (log to a file: its summary prints a meaningless "Cross-section : 0")
cd "$WORK"
tar xzf "$GRIDPACK"
./run.sh {nevents} {seed} > "$RUN/gridrun.log" 2>&1
echo "gridrun exit code: $?"
grep -q "fail to reach target" "$RUN/gridrun.log" && echo "fail to reach target (see $RUN/gridrun.log)"
{reweight}mv events.lhe.gz "$EV/unweighted_events.lhe.gz"
cp madevent/Cards/run_card.dat "$RUN/Cards/run_card.dat"
sed -i -E 's/^[[:space:]]*[0-9]+[[:space:]]*=[[:space:]]*nevents/ {nevents} = nevents/' "$RUN/Cards/run_card.dat"
(cd madevent && find SubProcesses -name results.dat | tar cf - -T -) | tar xf - -C "$RUN"
"""

RESHOWER_PARTON = """
# 1. parton level: the LHE file (and cards, channel results, STATUS) of the original MG5 job, linked
SRC={src_dir}
ln -s "$SRC/Events/run_01/unweighted_events.lhe.gz" "$EV/unweighted_events.lhe.gz"
cp "$SRC/Cards/run_card.dat" "$SRC/Cards/param_card.dat" "$RUN/Cards/"
[ -f "$SRC/Cards/reweight_card.dat" ] && cp "$SRC/Cards/reweight_card.dat" "$RUN/Cards/"
(cd "$SRC" && find SubProcesses -name results.dat | tar cf - -T -) | tar xf - -C "$RUN"
"""

# loop-induced jobs: MG5 in its own environment (the compiler of CutTools/ninja) in a subshell, then SHOWER_TAIL
LOOP_SH_HEAD = """#!/bin/bash
RUN={run_dir}
EV=$RUN/Events/run_01
[ -e "$RUN" ] && {{ echo "$RUN exists: remove it before rerunning this job"; exit 1; }}
# 1. parton level (loop-induced, MadLoop)
(
{mg5_loop_env}
echo "MG5 environment: gcc $(gcc -dumpversion), $(python3 -V 2>&1)"
cd {mg5_dir} && python3 ./bin/mg5_aMC {txt}
)
echo "MG5 exit code: $?"
[ -s "$EV/unweighted_events.lhe.gz" ] || {{ echo "no LHE file $EV/unweighted_events.lhe.gz"; exit 1; }}
zcat "$EV/unweighted_events.lhe.gz" | grep -q -m1 "<wgt id=" && echo "LHE has reweighting weights" || echo "no reweighting weights in the LHE file"
{mg5_env}
"""

SHOWER_TAIL = """cp {delphes_card} "$RUN/Cards/delphes_card.dat"
# with a pile-up card, copy the min-bias library to local scratch (reading it over NFS made Delphes crash)
DCARD="$RUN/Cards/delphes_card_run.dat"
cp "$RUN/Cards/delphes_card.dat" "$DCARD"
PUF=$(awk '$1 == "set" && $2 == "PileUpFile" {{print $3}}' "$DCARD")
if [ -n "$PUF" ]; then
  LOCALPU="${{_CONDOR_SCRATCH_DIR:-/tmp}}/$(basename "$PUF")"
  cp "$PUF" "$LOCALPU" && sed -i -E "s#^([[:space:]]*set PileUpFile[[:space:]]+).*#\\1$LOCALPU#" "$DCARD"
  echo "pile-up library copied to $LOCALPU ($(stat -c %s "$LOCALPU") bytes)"
fi

# MG5 exits 0 even when it cannot reach the requested number of events: flag short jobs
LHE=$EV/unweighted_events.lhe.gz
N=0
[ -f "$LHE" ] && N=$(zcat "$LHE" | grep -c "<event>")
rm -f "$RUN/STATUS_OK" "$RUN/STATUS_SHORT"
if [ "$N" -ge {nevents} ]; then echo "$N" > "$RUN/STATUS_OK"; else echo "$N of {nevents}" > "$RUN/STATUS_SHORT"; fi
echo "LHE events: $N (target {nevents})"
# sigma before matching = mean LHE weight (event_norm average); <init> XSECUP is unreliable for gridpack runs
ERR=$(zcat "$LHE" | awk '/<init>/ {{i=1; next}} /<\\/init>|<generator/ {{i=0}} i && NF == 4 {{e+=$2*$2}} END {{print sqrt(e)}}')
zcat "$LHE" | awk -v err="$ERR" '/^<event/ {{getline; s+=$3; n++}}
    END {{printf "     Cross-section :   %.6g +- %.6g pb\\n     Nb of events :  %d\\n", s/n, err, n}}'

# 2.+3. Pythia8 streams HepMC through a named pipe (tag_1_pythia8_events.hepmc) into Delphes
cd "$EV"
cp {py8_card} tag_1_pythia8.cmd
# the interface divides weights and sigma by Main:numberOfEvents: use the events really showered and
# HEPMCoutput:scaling = 1e9 x that, so the weights stay LHE weights also for short jobs
NSH=$(( N < {nevents} ? N : {nevents} ))
sed -i -E "s/^Main:numberOfEvents[[:space:]]*=.*/Main:numberOfEvents      = $NSH/; s/^HEPMCoutput:scaling[[:space:]]*=.*/HEPMCoutput:scaling      = ${{NSH}}e9/" tag_1_pythia8.cmd
echo "showering $NSH events (Main:numberOfEvents, HEPMCoutput:scaling = $NSH x 1e9)"
mkfifo tag_1_pythia8_events.hepmc
{delphes} "$DCARD" tag_1_delphes_events.root < tag_1_pythia8_events.hepmc > tag_1_delphes.log 2>&1 &
DPID=$!
LD_LIBRARY_PATH={py8_libs}:$LD_LIBRARY_PATH {py8_interface} tag_1_pythia8.cmd > tag_1_pythia8.log 2>&1 &
PYPID=$!
# if Delphes dies, stop Pythia (it would keep showering into the broken pipe)
while kill -0 $PYPID 2> /dev/null; do
  if ! kill -0 $DPID 2> /dev/null; then echo "Delphes died while Pythia was running: stopping Pythia"; kill $PYPID; break; fi
  sleep 20
done
wait $PYPID
PY_RC=$?
echo "Pythia8 exit code: $PY_RC"
# if Pythia died before opening the pipe, Delphes still waits for a writer: open and close it once
kill -0 $DPID 2> /dev/null && timeout 10 bash -c ': > tag_1_pythia8_events.hepmc'
wait $DPID
DE_RC=$?
echo "Delphes exit code: $DE_RC"
rm -f tag_1_pythia8_events.hepmc
[ -f djrs.dat ] && mv djrs.dat tag_1_djrs.dat
[ -f pts.dat ] && mv pts.dat tag_1_pts.dat
# same number MG5 reports (it reads "Inclusive cross section" from the Pythia log), in pb
awk '/^Inclusive cross section:/ {{printf "     Matched cross-section :   %.6g +- %.6g pb\\n", $4*1e9, $6*1e9}}' tag_1_pythia8.log
# a failed shower still leaves a small, empty Delphes file: judge by Pythia
if [ "$PY_RC" -ne 0 ] || ! grep -q "^Inclusive cross section:" tag_1_pythia8.log; then
  echo "Pythia8 failed (see $EV/tag_1_pythia8.log)"; exit 1
fi
# Delphes can crash and still leave a small file
[ "$DE_RC" -eq 0 ] || {{ echo "Delphes failed with exit code $DE_RC (see $EV/tag_1_delphes.log)"; exit 1; }}
[ -s tag_1_delphes_events.root ] || {{ echo "no Delphes output"; exit 1; }}
echo "done: $EV/tag_1_delphes_events.root"
"""

JOB_TEMPLATE = """Universe   = vanilla
Executable = {sh}
Initialdir = {shdir}
getenv     = True
output     = {out}
error      = {err}
log        = {log}
request_cpus   = {cpus}
request_memory = 4096
{job_class_line}
queue
"""
# site-specific HTCondor job-class flags
JOB_CLASS_LINE = {"long": "+IsLongJob = true", "medium": "+IsMediumJob = true", "short": ""}


def gridpack_path(s):
    g = s.get("gridpack_name", s["name"])     # extra batches of a sample share its gridpack
    return os.path.join(paths.DATA_GRIDPACKS, g, g + "_gridpack.tar.gz")


def pythia8_card(s, nevents, gridpack, scale_weights):
    """Sample card with Main:numberOfEvents set; scale_weights adds HEPMCoutput:scaling for unsplit showers."""
    with open(s["pythia8_card"]) as f:
        py8_base = f.read()
    # with nb_core 1 MG5 passes the card unchanged and Pythia 8.316 rejects Main:numberOfEvents = -1
    py8_card = re.sub(r"^Main:numberOfEvents\s*=.*$", f"Main:numberOfEvents      = {nevents}",
                      py8_base, flags=re.M)
    if py8_card == py8_base:
        py8_card = py8_base.rstrip("\n") + f"\nMain:numberOfEvents      = {nevents}\n"
    if scale_weights:
        # The PY8 interface divides the HepMC weights by Main:numberOfEvents; MG5 undoes this only when it
        # splits the shower. Restore LHE weights (sigma = sum w / N_LHE) for unsplit showers.
        py8_card = py8_card.rstrip("\n") + (
            "\n! --- HepMC weights on the LHE scale for an unsplit shower (make_jobs.py) ---\n"
            f"HEPMCoutput:scaling      = {1e9 * nevents:.10e}\n")
    if gridpack:
        # 'hepmcremove' etc. are MG5 keywords; the interface needs a file name
        py8_card = re.sub(r"^HEPMCoutput:file\s*=.*$", "HEPMCoutput:file         = tag_1_pythia8_events.hepmc",
                          py8_card, flags=re.M)
        if "HEPMCoutput:file" not in py8_card:
            py8_card = py8_card.rstrip("\n") + "\nHEPMCoutput:file         = tag_1_pythia8_events.hepmc\n"
    return py8_card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--smoke", type=int, default=0, help="one test job with this many LHE events")
    ap.add_argument("--job-class", choices=("long", "medium", "short"), default="long",
                    help="HTCondor job class")
    ap.add_argument("--build-gridpack", action="store_true", help="one job that builds the sample's gridpack")
    ap.add_argument("--outdir", default=None, help="write the MG5/Pythia cards only, into this directory")
    ap.add_argument("--scheduler", default=paths.SCHEDULER, choices=["condor", "slurm"],
                    help="batch system (default: CPHJJ_SCHEDULER)")
    args = ap.parse_args()
    s = samples.get(args.sample)
    if "processes" not in s:
        sys.exit(f"{args.sample} has no generation settings")
    gp = bool(s.get("gridpack"))
    rs = s.get("reshower_from")          # data_dir of the sample whose LHE files are re-showered
    li = bool(s.get("loop_induced"))     # MadLoop: MG5 in paths.MG5_LOOP_ENV, shower by the job script
    ext = gp or bool(rs) or li           # Pythia8 + Delphes called by the job script, not by MG5
    if li and (gp or rs):
        sys.exit("loop-induced gridpack / re-shower jobs are not implemented yet")
    if args.build_gridpack and not gp:
        sys.exit(f"{args.sample} is not a gridpack sample (gridpack=True in samples.py)")
    if args.build_gridpack and args.smoke:
        sys.exit("--build-gridpack and --smoke exclude each other")

    if args.build_gridpack:
        name = s["name"] + "_gridpack"
        seeds = [s["first_seed"] + paths.SEED_OFFSET - 2000]
        nevents = 0
        data_dir = os.path.dirname(gridpack_path(s))
    else:
        name = s["name"] + ("_smoke" if args.smoke else "")
        nevents = args.smoke or s["nevents"]
        first = s["first_seed"] + paths.SEED_OFFSET
        seeds = list(range(first, first + s["n_jobs"]))
        if args.smoke:   # re-shower smoke: the first job's LHE (its source must exist)
            seeds = [first] if rs else [first - 1000]
        data_dir = s["data_dir"] + ("_smoke" if args.smoke else "")
    cdir = args.outdir or os.path.join(paths.CONDOR, name)
    dirs = {k: os.path.join(cdir, k) for k in ("txts", "shs", "jobs", "outs", "errs", "logs")}
    for d in (dirs.values() if not args.outdir else [cdir]):
        os.makedirs(d, exist_ok=True)
    if not args.outdir:
        os.makedirs(data_dir, exist_ok=True)
    if not args.build_gridpack:
        py8_card = pythia8_card(s, nevents, ext, scale_weights=ext or s.get("nb_core") == 1)
        m = re.search(r"set xqcut\s+([\d.eE+-]+)", "\n".join(s["run_card"]))
        qweed = f"SysCalc:qWeed            = {float(m.group(1)):.10e}\n" if m else ""
    ncore = s.get("build_nb_core") if args.build_gridpack and s.get("build_nb_core") else s.get("nb_core")
    rwgt_dir = os.path.join(os.path.dirname(gridpack_path(s)), "rwgt_dir")
    fmt = dict(nb_core=f"set nb_core {ncore}\n" if ncore else "",
               model=s["model"], defines="\n".join(s["defines"]), processes="\n".join(s["processes"]),
               py8_clean=paths.PYTHIA8_DEFAULT_CLEAN, run_card="\n".join(samples.COMMON_RUN + s["run_card"]))

    for seed in seeds:
        base = f"{name}_{seed}"
        txtdir = cdir if args.outdir else dirs["txts"]
        txt = os.path.join(txtdir, base + ".txt")
        if args.build_gridpack:
            run_dir = os.path.join(data_dir, "proc")
            with open(txt, "w") as f:
                f.write(MG5_GRIDPACK_TEMPLATE.format(run_dir=run_dir, seed=seed, **fmt))
            sh_text = GP_BUILD_SH_TEMPLATE.format(mg5_env=paths.MG5_ENV_SETUP,
                                                  mg5_dir=paths.MG5_DIR, txt=txt, run_dir=run_dir,
                                                  gridpack=gridpack_path(s),
                                                  wrapper_dir=os.path.join(paths.GENERATION, "bin"),
                                                  patcher=os.path.join(paths.GENERATION, "patch_gridpack.py"),
                                                  rwgt_build=GP_RWGT_BUILD.format(
                                                      rwgt_dir=rwgt_dir, gridpack=gridpack_path(s), rwgt_card=s["rwgt_card"],
                                                      rwgt_log=os.path.join(os.path.dirname(gridpack_path(s)), "rwgt_build.log"))
                                                  if s["rwgt_card"] else "")
        else:
            run_dir = os.path.join(data_dir, f"{s['job_prefix']}{seed}")
            py8 = os.path.join(txtdir, base + "_pythia8_card.dat")
            with open(py8, "w") as f:
                f.write(py8_card.rstrip("\n") + "\n" + PY8_SEED.format(seed=seed)
                        + (PY8_LHEF.format(qweed=qweed) if ext else ""))
            if ext:
                if gp:
                    check = (f'GRIDPACK={gridpack_path(s)}\n[ -s "$GRIDPACK" ] || {{ echo "no gridpack $GRIDPACK: '
                             f'run make_jobs.py {s["name"]} --build-gridpack first"; exit 1; }}')
                    rw = (GP_REWEIGHT.format(rwgt_dir=rwgt_dir, rwgt_card=s["rwgt_card"], seed=seed)
                          if s["rwgt_card"] else "")
                    parton = GP_PARTON.format(nevents=nevents, seed=seed, reweight=rw)
                elif rs:
                    src = os.path.join(rs, f"{s['job_prefix']}{seed}")
                    check = (f'[ -s {src}/Events/run_01/unweighted_events.lhe.gz ] || '
                             f'{{ echo "no LHE file in {src}"; exit 1; }}')
                    parton = RESHOWER_PARTON.format(src_dir=src)
                if li:
                    with open(txt, "w") as f:
                        f.write(MG5_LOOP_TEMPLATE.format(
                            run_dir=run_dir, reweight="ON" if s["rwgt_card"] else "OFF", nevents=nevents, seed=seed,
                            reweight_card=(s["rwgt_card"] + "\n") if s["rwgt_card"] else "", **fmt))
                    head = LOOP_SH_HEAD.format(run_dir=run_dir, mg5_loop_env=paths.MG5_LOOP_ENV, mg5_dir=paths.MG5_DIR,
                                               txt=txt, mg5_env=paths.MG5_ENV_SETUP)
                    parton = ""
                else:
                    head = EXT_SH_HEAD.format(mg5_env=paths.MG5_ENV_SETUP,
                                              run_dir=run_dir, check=check, base=base)
                tail = SHOWER_TAIL.format(nevents=nevents, py8_card=py8, py8_libs=paths.PY8_LIBS,
                                          py8_interface=paths.PY8_INTERFACE, delphes=paths.DELPHES_HEPMC2,
                                          delphes_card=s.get("delphes_card", paths.DELPHES_CARD_PROD))
                sh_text = head + parton + "\n" + tail
            else:
                with open(txt, "w") as f:
                    f.write(MG5_TEMPLATE.format(
                        run_dir=run_dir, reweight="ON" if s["rwgt_card"] else "OFF", nevents=nevents, seed=seed,
                        pythia8_card=py8, delphes_card=s.get("delphes_card", paths.DELPHES_CARD_PROD),
                        reweight_card=(s["rwgt_card"] + "\n") if s["rwgt_card"] else "", **fmt))
                sh_text = SH_TEMPLATE.format(mg5_env=paths.MG5_ENV_SETUP,
                                             mg5_dir=paths.MG5_DIR, txt=txt, run_dir=run_dir, nevents=nevents)
        if args.outdir:
            continue
        sh = os.path.join(dirs["shs"], base + ".sh")
        with open(sh, "w") as f:
            f.write(sh_text)
        os.chmod(sh, 0o755)
        if args.scheduler == "slurm":
            scheduler.write_sbatch(os.path.join(dirs["jobs"], base + ".sbatch"), sh, dirs["shs"],
                                   out=os.path.join(dirs["outs"], base + ".out"),
                                   err=os.path.join(dirs["errs"], base + ".err"), cpus=s.get("nb_core") or 1)
            continue
        with open(os.path.join(dirs["jobs"], base + ".job"), "w") as f:
            f.write(JOB_TEMPLATE.format(sh=sh, shdir=dirs["shs"], out=os.path.join(dirs["outs"], base + ".out"),
                                        err=os.path.join(dirs["errs"], base + ".err"),
                                        log=os.path.join(dirs["logs"], base + ".log"),
                                        cpus=s.get("nb_core") or 1, job_class_line=JOB_CLASS_LINE[args.job_class]))
    if args.build_gridpack:
        print(f"{name}: 1 job, seed {seeds[0]}, gridpack -> {gridpack_path(s)}")
    else:
        print(f"{name}: {len(seeds)} job(s), {nevents} LHE events each, seeds {seeds[0]}-{seeds[-1]}"
              + (f", from {gridpack_path(s)}" if gp else f", re-showering {rs}" if rs
                 else ", loop-induced (MG5 in MG5_LOOP_ENV, external shower)" if li else ""))
    print(f"  cards in {cdir if args.outdir else dirs['txts']}")
    if not args.outdir:
        print(f"  output in {data_dir}")
        print(f"  submit: python3 {os.path.join(paths.SLIMMING, 'submitall.py')} {dirs['jobs']}")


if __name__ == "__main__":
    main()
