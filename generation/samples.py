"""Sample registry: generation settings for make_jobs.py and normalisation settings for the analysis.

Keys: kind ("signal"/"bkg"), br (BR(H->yy) for Higgs samples, 1 otherwise), data_dir, job_prefix (run dir =
<job_prefix><seed>), out_log, nevents (LHE per job), rwgt_card, mlm, qcut; for generation also model, defines,
processes, run_card, pythia8_card, first_seed, n_jobs, nb_core and optionally gridpack, reshower_from, jobs_meta.
All productions: MG5 3.5.5, 13.6 TeV, lhaid 230000 (NNPDF2.3 NLO), 4FS, A14, per-job Pythia seed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import paths  # noqa: E402

FOUR_FS = ["define p = g u c d s u~ c~ d~ s~", "define j = g u c d s u~ c~ d~ s~"]
COMMON_RUN = ["set ebeam1 6800.0", "set ebeam2 6800.0", "set pdlabel lhapdf", "set lhaid 230000"]


def _condor_out(name):
    return os.path.join(paths.CONDOR, name, "outs", name + "_{seed}.out")


SAMPLES = {
    # signal: H + 2,3j, kT-MLM, generated at (a_t, b_t) = (1,1) and reweighted
    "signal_paper": dict(
        kind="signal", br=paths.BR_YY,
        data_dir=os.path.join(paths.DATA_DELPHES, "signal_paper"), job_prefix="at1bt1_",
        out_log=_condor_out("signal_paper"),
        nevents=200000, rwgt_card=os.path.join(paths.REWEIGHT_CARDS, "reweight_card_paper.dat"),
        mlm=True, qcut=22.5,
        model="heftCP_hgaga_UFO", defines=FOUR_FS,
        processes=["generate p p > h j j / w+ w- z a h", "add process p p > h j j j / w+ w- z a h"],
        run_card=["set at 1.0", "set bt 1.0", "set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True",
                  "set drjj 0.0", "set etaj 4.7", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_ggHjj.dat"),
        first_seed=11001, n_jobs=76, nb_core=None,
    ),
    # H + 0,1,2,3j: as signal_paper plus the 0- and 1-jet multiplicities, which migrate into the >= 2-jet selection.
    # Gridpack sample; the jobs reweight explicitly with MEs precompiled in the gridpack build.
    "signal_h0123j": dict(
        kind="signal", br=paths.BR_YY,
        data_dir=os.path.join(paths.DATA_DELPHES, "signal_h0123j"), job_prefix="at1bt1_",
        out_log=_condor_out("signal_h0123j"),
        rwgt_card=os.path.join(paths.REWEIGHT_CARDS, "reweight_card_paper.dat"), mlm=True, qcut=22.5,
        model="heftCP_hgaga_UFO", defines=FOUR_FS,
        processes=["generate p p > h / w+ w- z a h", "add process p p > h j / w+ w- z a h",
                   "add process p p > h j j / w+ w- z a h", "add process p p > h j j j / w+ w- z a h"],
        run_card=["set at 1.0", "set bt 1.0", "set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True",
                  "set drjj 0.0", "set etaj 4.7", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_ggHjj.dat"),
        nevents=200000, first_seed=72001, n_jobs=140, nb_core=1, build_nb_core=24, gridpack=True,
    ),
    # same LHE files and Pythia seeds as signal_paper, re-showered with the PileUpJetID card (filled below)
    "signal_paper_pujid": None,

    # gamma gamma + 2,3j, kT-MLM as the signal. Generator cuts sit below the analysis cuts (pT/myy > 0.35/0.25,
    # 105 < myy < 160 imply pT2 > 26.25 GeV). Frixione isolation (R0 0.4, n 1, eps 1) regulates the collinear
    # q-gamma region and is looser than the analysis isolation.
    "bkg_aajj": dict(
        kind="bkg", br=1.0,
        data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aajj"), job_prefix="aajj_",
        out_log=_condor_out("bkg_aajj"), nevents=100000, rwgt_card=None, mlm=True, qcut=22.5,
        model="sm", defines=FOUR_FS,
        processes=["generate p p > a a j j / h", "add process p p > a a j j j / h"],
        run_card=["set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True", "set drjj 0.0", "set etaj 4.7",
                  "set maxjetflavor 4",
                  "set ptgmin 25.0", "set etaa 2.5", "set draa 0.2", "set draj 0.2",
                  "set mmaa 100.0", "set mmaamax 165.0",
                  "set isoem True", "set r0gamma 0.4", "set xn 1.0", "set epsgamma 1.0"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_aajj.dat"),
        first_seed=21101, n_jobs=100, nb_core=1, gridpack=True,
    ),
    # VBF H: p p > h j j without s-channel W/Z (those are VH), QCD=0; no merging, dipole recoil
    "bkg_vbf": dict(
        kind="bkg", br=paths.BR_YY,
        data_dir=os.path.join(paths.DATA_DELPHES, "bkg_vbf"), job_prefix="vbf_",
        out_log=_condor_out("bkg_vbf"), nevents=100000, rwgt_card=None, mlm=False, qcut=None,
        model="sm", defines=FOUR_FS,
        processes=["generate p p > h j j $$ w+ w- z QCD=0"],
        run_card=["set ickkw 0", "set auto_ptj_mjj False", "set ptj 15.0", "set drjj 0.1", "set etaj 5.0",
                  "set mmjj 0.0", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_vbf.dat"),
        first_seed=22001, n_jobs=20, nb_core=1,
    ),
    # VH (W+ H, W- H, Z H) + 0,1 jets with kT-MLM; W/Z decay inclusively in Pythia.
    "bkg_vh": dict(
        kind="bkg", br=paths.BR_YY,
        data_dir=os.path.join(paths.DATA_DELPHES, "bkg_vh"), job_prefix="vh_",
        out_log=_condor_out("bkg_vh"), nevents=100000, rwgt_card=None, mlm=True, qcut=22.5,
        model="sm", defines=FOUR_FS + ["define v = w+ w- z"],
        processes=["generate p p > h v", "add process p p > h v j"],
        run_card=["set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True", "set drjj 0.0", "set etaj 4.7",
                  "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_vh.dat"),
        first_seed=23001, n_jobs=20, nb_core=1,
    ),
    # EW gamma gamma jj (QCD=0), no merging, dipole recoil; photon cuts as bkg_aajj
    "bkg_aajj_ew": dict(
        kind="bkg", br=1.0,
        data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aajj_ew"), job_prefix="aajjew_",
        out_log=_condor_out("bkg_aajj_ew"), nevents=50000, rwgt_card=None, mlm=False, qcut=None,
        model="sm", defines=FOUR_FS,
        processes=["generate p p > a a j j QCD=0 / h"],
        run_card=["set ickkw 0", "set auto_ptj_mjj False", "set ptj 20.0", "set etaj 5.0", "set drjj 0.4",
                  "set mmjj 0.0", "set maxjetflavor 4",
                  "set ptgmin 25.0", "set etaa 2.5", "set draa 0.2", "set draj 0.2",
                  "set mmaa 100.0", "set mmaamax 165.0",
                  "set isoem True", "set r0gamma 0.4", "set xn 1.0", "set epsgamma 1.0"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_aajj_ew.dat"),
        first_seed=25001, n_jobs=10, nb_core=1,
    ),
    # gamma + 2,3j for the gamma-jet fakes: a jet is promoted to a photon offline (analysis/fake_photons.py)
    "bkg_ajj": dict(
        kind="bkg", br=1.0,
        data_dir=os.path.join(paths.DATA_DELPHES, "bkg_ajj"), job_prefix="ajj_",
        out_log=_condor_out("bkg_ajj"), nevents=100000, rwgt_card=None, mlm=True, qcut=22.5,
        model="sm", defines=FOUR_FS,
        processes=["generate p p > a j j / h", "add process p p > a j j j / h"],
        run_card=["set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True", "set drjj 0.0", "set etaj 4.7",
                  "set maxjetflavor 4", "set ptgmin 25.0", "set etaa 2.5", "set draj 0.2",
                  "set isoem True", "set r0gamma 0.4", "set xn 1.0", "set epsgamma 1.0"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_aajj.dat"),
        first_seed=26001, n_jobs=50, nb_core=1, gridpack=True,
    ),
    # ttH, LO, tops decay inclusively in Pythia
    "bkg_tth": dict(
        kind="bkg", br=paths.BR_YY,
        data_dir=os.path.join(paths.DATA_DELPHES, "bkg_tth"), job_prefix="tth_",
        out_log=_condor_out("bkg_tth"), nevents=20000, rwgt_card=None, mlm=False, qcut=None,
        model="sm", defines=FOUR_FS,
        processes=["generate p p > t t~ h"],
        run_card=["set ickkw 0", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_tth.dat"),
        first_seed=24001, n_jobs=10, nb_core=1,
    ),
}


# CP checks: g g > h g g only, no merging, generated directly at four coupling points
for _tag, (_at, _bt, _seed) in {"at1bt0": (1.0, 0.0, 51001), "at0bt1": (0.0, 1.0, 52001),
                                "at1bt1": (1.0, 1.0, 53001), "at1btm1": (1.0, -1.0, 54001)}.items():
    SAMPLES[f"sig_hgg_{_tag}"] = dict(
        kind="signal", br=paths.BR_YY, at=_at, bt=_bt,
        data_dir=os.path.join(paths.DATA_DELPHES, f"sig_hgg_{_tag}"), job_prefix=f"{_tag}_",
        out_log=_condor_out(f"sig_hgg_{_tag}"), nevents=40000, rwgt_card=None, mlm=False, qcut=None,
        model="heftCP_hgaga_UFO", defines=FOUR_FS,
        processes=["generate g g > h g g"],
        run_card=[f"set at {_at}", f"set bt {_bt}", "set ickkw 0", "set xqcut 0.0", "set auto_ptj_mjj False",
                  "set ptj 20.0", "set etaj 5.0", "set drjj 0.4", "set mmjj 0.0", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_ggHgg_nomerge.dat"),
        first_seed=_seed, n_jobs=10, nb_core=1,
    )

# as above with g g > h g g (g) and kT-MLM as signal_paper
for _tag, (_at, _bt, _seed) in {"at1bt0": (1.0, 0.0, 56001), "at0bt1": (0.0, 1.0, 57001),
                                "at1bt1": (1.0, 1.0, 58001), "at1btm1": (1.0, -1.0, 59001)}.items():
    SAMPLES[f"sig_hgg_mlm_{_tag}"] = dict(
        kind="signal", br=paths.BR_YY, at=_at, bt=_bt,
        data_dir=os.path.join(paths.DATA_DELPHES, f"sig_hgg_mlm_{_tag}"), job_prefix=f"{_tag}_",
        out_log=_condor_out(f"sig_hgg_mlm_{_tag}"), nevents=200000, rwgt_card=None, mlm=True, qcut=22.5,
        model="heftCP_hgaga_UFO", defines=FOUR_FS,
        processes=["generate g g > h g g", "add process g g > h g g g"],
        run_card=[f"set at {_at}", f"set bt {_bt}", "set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True",
                  "set drjj 0.0", "set etaj 4.7", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_ggHjj.dat"),
        first_seed=_seed, n_jobs=10, nb_core=1,
    )

# Full top-mass signal: loop-induced gg -> H + jets through the top loop (htcp_QCD_NLO UFO, MadLoop).
# Coupling 1 = at, 2 = bt as in heftCP, so the same reweight card applies. QED=1 keeps one Yukawa insertion
# (no VBF/VH), ymb 0 keeps the top loop only. Otherwise as signal_paper.
_HTCP_RUN = ["set at 1.0", "set bt 1.0", "set ymb 0.0"]
SAMPLES["signal_htcp"] = dict(
    kind="signal", br=paths.BR_YY, loop_induced=True,
    data_dir=os.path.join(paths.DATA_DELPHES, "signal_htcp"), job_prefix="at1bt1_",
    out_log=_condor_out("signal_htcp"), nevents=20000,
    rwgt_card=os.path.join(paths.REWEIGHT_CARDS, "reweight_card_paper.dat"), mlm=True, qcut=22.5,
    model="htcp_QCD_NLO", defines=FOUR_FS,
    processes=["generate p p > h j j QED=1 [noborn=QCD]", "add process p p > h j j j QED=1 [noborn=QCD]"],
    run_card=_HTCP_RUN + ["set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True", "set drjj 0.0", "set etaj 4.7",
                          "set maxjetflavor 4"],
    pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_ggHjj.dat"),
    first_seed=61001, n_jobs=1, nb_core=1,
)
# H + 2 partons only, no merging
SAMPLES["signal_htcp_2j"] = dict(
    SAMPLES["signal_htcp"], data_dir=os.path.join(paths.DATA_DELPHES, "signal_htcp_2j"),
    out_log=_condor_out("signal_htcp_2j"), mlm=False, qcut=None,
    processes=["generate p p > h j j QED=1 [noborn=QCD]"],
    run_card=_HTCP_RUN + ["set ickkw 0", "set xqcut 0.0", "set auto_ptj_mjj False", "set ptj 20.0", "set etaj 5.0",
                          "set drjj 0.4", "set mmjj 0.0", "set maxjetflavor 4"],
    pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_ggHgg_nomerge.dat"),
    first_seed=62001,
)

# diagnostics of the large-|dy_jj| gamma gamma jj rate: no merging, and gamma gamma + 0,1,2j with kT-MLM
_AA_PHOTONS = ["set ptgmin 25.0", "set etaa 2.5", "set draa 0.2", "set draj 0.2", "set mmaa 100.0", "set mmaamax 165.0",
               "set isoem True", "set r0gamma 0.4", "set xn 1.0", "set epsgamma 1.0"]
SAMPLES["diag_aajj_nomerge"] = dict(
    kind="bkg", br=1.0,
    data_dir=os.path.join(paths.DATA_DELPHES, "diag_aajj_nomerge"), job_prefix="aajjnm_",
    out_log=_condor_out("diag_aajj_nomerge"), nevents=30000, rwgt_card=None, mlm=False, qcut=None,
    model="sm", defines=FOUR_FS,
    processes=["generate p p > a a j j / h"],
    run_card=["set ickkw 0", "set auto_ptj_mjj False", "set ptj 20.0", "set etaj 5.0", "set drjj 0.4",
              "set mmjj 0.0", "set maxjetflavor 4"] + _AA_PHOTONS,
    pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_aajj_nomerge.dat"),
    first_seed=27001, n_jobs=10, nb_core=1,
)
SAMPLES["diag_aa012_mlm"] = dict(
    kind="bkg", br=1.0,
    data_dir=os.path.join(paths.DATA_DELPHES, "diag_aa012_mlm"), job_prefix="aa012_",
    out_log=_condor_out("diag_aa012_mlm"), nevents=20000, rwgt_card=None, mlm=True, qcut=22.5,
    model="sm", defines=FOUR_FS,
    processes=["generate p p > a a / h", "add process p p > a a j / h", "add process p p > a a j j / h"],
    run_card=["set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True", "set drjj 0.0", "set etaj 4.7",
              "set maxjetflavor 4"] + _AA_PHOTONS,
    pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_aa012.dat"),
    first_seed=28001, n_jobs=30, nb_core=1,
)

# first gamma gamma jj batch (fewer events per job from an older gridpack; weights are correct)
SAMPLES["bkg_aajj_batch1"] = dict(
    SAMPLES["bkg_aajj"],
    data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aajj_batch1_capped"),
    out_log=os.path.join(paths.CONDOR, "bkg_aajj_batch1", "outs", "bkg_aajj_{seed}.out"),
    first_seed=21001,
)

# more background MC statistics: same gridpacks, new seeds, own data dirs
SAMPLES["bkg_aajj_b2"] = dict(SAMPLES["bkg_aajj"], data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aajj_b2"),
                              out_log=_condor_out("bkg_aajj_b2"), gridpack_name="bkg_aajj", first_seed=21201, n_jobs=400)
SAMPLES["bkg_ajj_b2"] = dict(SAMPLES["bkg_ajj"], data_dir=os.path.join(paths.DATA_DELPHES, "bkg_ajj_b2"),
                             out_log=_condor_out("bkg_ajj_b2"), gridpack_name="bkg_ajj", first_seed=26051, n_jobs=450)
SAMPLES["bkg_aajj_b3"] = dict(SAMPLES["bkg_aajj"], data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aajj_b3"),
                              out_log=_condor_out("bkg_aajj_b3"), gridpack_name="bkg_aajj", first_seed=81001, n_jobs=500)

SAMPLES["signal_paper_pujid"] = dict(
    SAMPLES["signal_paper"],
    data_dir=os.path.join(paths.DATA_DELPHES, "signal_paper_pujid"),
    out_log=_condor_out("signal_paper_pujid"),
    reshower_from=SAMPLES["signal_paper"]["data_dir"],
    jobs_meta=os.path.join(paths.VALIDATION, "signal_paper", "paper_jobs_meta.json"),
)


# more signal_h0123j jobs from the same gridpack (batch 2 shares the data dir, batch 3 has its own)
SAMPLES["signal_h0123j_b2"] = dict(SAMPLES["signal_h0123j"], first_seed=72141, n_jobs=120, gridpack_name="signal_h0123j",
                                   out_log=_condor_out("signal_h0123j_b2"))

SAMPLES["signal_h0123j_b3"] = dict(SAMPLES["signal_h0123j"], first_seed=72261, n_jobs=528, gridpack_name="signal_h0123j",
                                   data_dir=os.path.join(paths.DATA_DELPHES, "signal_h0123j_b3"),
                                   out_log=_condor_out("signal_h0123j_b3"))

# merging-scale variations at the SM point: xqcut / qCut = 10 / 15 and 20 / 30
for _tag, (_xq, _qc, _seed) in {"xq10": (10.0, 15.0, 91001), "xq20": (20.0, 30.0, 92001)}.items():
    _n = f"signal_h0123j_{_tag}"
    SAMPLES[_n] = dict(
        SAMPLES["signal_h0123j"], data_dir=os.path.join(paths.DATA_DELPHES, _n), job_prefix="at1bt0_",
        out_log=_condor_out(_n), rwgt_card=None, qcut=_qc,
        run_card=["set at 1.0", "set bt 0.0", "set ickkw 1", f"set xqcut {_xq}", "set auto_ptj_mjj True",
                  "set drjj 0.0", "set etaj 4.7", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, f"pythia8_card_mlm_h0123j_{_tag}.dat"),
        nevents=10000, first_seed=_seed, n_jobs=100, build_nb_core=12)

# the same merging-scale variations generated at (1,1) and CP-reweighted (helicity-summed reweighting)
for _tag, (_xq, _qc, _seed) in {"xq10": (10.0, 15.0, 87001), "xq20": (20.0, 30.0, 89001)}.items():
    _n = f"signal_h0123j_cp_{_tag}"
    SAMPLES[_n] = dict(
        SAMPLES["signal_h0123j"], data_dir=os.path.join(paths.DATA_DELPHES, _n), out_log=_condor_out(_n),
        rwgt_card=os.path.join(paths.REWEIGHT_CARDS, "reweight_card_paper_hsum.dat"), qcut=_qc,
        run_card=["set at 1.0", "set bt 1.0", "set ickkw 1", f"set xqcut {_xq}", "set auto_ptj_mjj True",
                  "set drjj 0.0", "set etaj 4.7", "set maxjetflavor 4"],
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, f"pythia8_card_mlm_h0123j_{_tag}.dat"),
        nevents=200000, first_seed=_seed, n_jobs=100, build_nb_core=6)

# fixed-order LO p p > h j j at the SM point, no merging, three scale choices: m_H/2, MG5 default, H_T/2
_FO_SCALES = {"mh2": (["set fixed_ren_scale True", "set fixed_fac_scale True", "set scale 62.5",
                       "set dsqrt_q2fact1 62.5", "set dsqrt_q2fact2 62.5"], 95001),
              "default": (["set fixed_ren_scale False", "set fixed_fac_scale False", "set dynamical_scale_choice -1"], 96001),
              "ht2": (["set fixed_ren_scale False", "set fixed_fac_scale False", "set dynamical_scale_choice 3"], 97001)}
for _tag, (_scale, _seed) in _FO_SCALES.items():
    _n = f"fo_hjj_{_tag}"
    SAMPLES[_n] = dict(
        kind="signal", br=paths.BR_YY, at=1.0, bt=0.0,
        data_dir=os.path.join(paths.DATA_DELPHES, _n), job_prefix="at1bt0_",
        out_log=_condor_out(_n), nevents=10000, rwgt_card=None, mlm=False, qcut=None,
        model="heftCP_hgaga_UFO", defines=FOUR_FS,
        processes=["generate p p > h j j / w+ w- z a h"],   # ggF only: plain p p > h j j also has VBF/VH (same WEIGHTED 6)
        run_card=["set at 1.0", "set bt 0.0", "set ickkw 0", "set xqcut 0.0", "set auto_ptj_mjj False",
                  "set ptj 30.0", "set etaj 4.4", "set drjj 0.4", "set mmjj 0.0", "set maxjetflavor 4"] + _scale,
        pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_ggHgg_nomerge.dat"),
        first_seed=_seed, n_jobs=4, nb_core=1,
    )

# pile-up: the same LHE files (and seeds) re-showered with the <mu> = 55 Delphes card
def _pu_reshower(src, n_jobs, jobs_meta):
    s = dict(SAMPLES[src])
    name = f"{src}_pu"
    s.update(data_dir=os.path.join(paths.DATA_DELPHES, name), out_log=_condor_out(name),
             reshower_from=SAMPLES[src]["data_dir"], delphes_card=paths.DELPHES_CARD_PU_PROD,
             n_jobs=n_jobs, gridpack=False, jobs_meta=jobs_meta)
    return name, s


for _src, _n, _meta in (("signal_paper", 20, os.path.join(paths.VALIDATION, "signal_paper", "paper_jobs_meta.json")),
                        ("bkg_aajj", 20, os.path.join(paths.VALIDATION, "bkg_aajj", "jobs_meta.json")),
                        ("bkg_vbf", 5, os.path.join(paths.VALIDATION, "bkg_vbf", "jobs_meta.json")),
                        ("bkg_vh", 5, os.path.join(paths.VALIDATION, "bkg_vh", "jobs_meta.json")),
                        ("bkg_tth", 3, os.path.join(paths.VALIDATION, "bkg_tth", "jobs_meta.json")),
                        ("signal_h0123j", 20, os.path.join(paths.VALIDATION, "signal_h0123j", "jobs_meta.json"))):
    _name, _s = _pu_reshower(_src, _n, _meta)
    SAMPLES[_name] = _s

SAMPLES["signal_h0123j_pu_b2"] = dict(SAMPLES["signal_h0123j_pu"], first_seed=72021, n_jobs=30,
                                      out_log=_condor_out("signal_h0123j_pu_b2"))


# gamma gamma + 0,1j (reaches >= 2 jets through pile-up jets). nJetMax 3 in the Pythia card makes 0j and 1j
# exclusive, so bkg_aa01j + bkg_aajj = gamma gamma + 0,1,2,3j.
SAMPLES["bkg_aa01j"] = dict(
    kind="bkg", br=1.0,
    data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aa01j"), job_prefix="aa01j_",
    out_log=_condor_out("bkg_aa01j"), nevents=50000, rwgt_card=None, mlm=True, qcut=22.5,
    model="sm", defines=FOUR_FS,
    processes=["generate p p > a a / h", "add process p p > a a j / h"],
    run_card=["set ickkw 1", "set xqcut 15.0", "set auto_ptj_mjj True", "set drjj 0.0", "set etaj 4.7",
              "set maxjetflavor 4"] + _AA_PHOTONS,
    pythia8_card=os.path.join(paths.PYTHIA8_CARDS, "pythia8_card_mlm_aa01j.dat"),
    first_seed=83001, n_jobs=100, nb_core=1,
)
SAMPLES["bkg_aa01j_pu"] = dict(SAMPLES["bkg_aa01j"], data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aa01j_pu"),
                               out_log=_condor_out("bkg_aa01j_pu"), reshower_from=SAMPLES["bkg_aa01j"]["data_dir"],
                               delphes_card=paths.DELPHES_CARD_PU_PROD, gridpack=False,
                               jobs_meta=os.path.join(paths.VALIDATION, "bkg_aa01j", "jobs_meta.json"))


# re-shower of the bkg_aajj_ew jobs that stopped short in MG5 (their in-job shower refused the short LHE file)
SAMPLES["bkg_aajj_ew_rs"] = dict(SAMPLES["bkg_aajj_ew"], data_dir=os.path.join(paths.DATA_DELPHES, "bkg_aajj_ew_rs"),
                                 out_log=_condor_out("bkg_aajj_ew_rs"), reshower_from=SAMPLES["bkg_aajj_ew"]["data_dir"],
                                 n_jobs=9, gridpack=False)


# FxFx NLO ggF H + 0,1,2j (HC_NLO_X0 heft, 5FS, lhaid 260000, qCut 20), generated outside make_jobs.py.
# Central weight in Weight slot 0; sigma = br * sum w / N_LHE with N_LHE counting merging-vetoed events too.
# fxfx_h012j was made with MG5 3.5.5, whose FxFx bugs (fixed in 3.6.4) give a close-jet excess; use _v2.
SAMPLES["fxfx_h012j"] = dict(
    kind="signal", br=paths.BR_YY,
    data_dir=os.path.join(paths.DATA, "nlo_fxfx", "h012j_prod"), job_prefix="run_",
    out_log=os.path.join(paths.GENERATION, "nlo_fxfx", "logs", "shower_{seed}.out"),
    nevents=20000, rwgt_card=None, mlm=False, qcut=20.0,
    delphes_file="delphes_nopu.root", central_slot=0,
    slim=os.path.join(paths.DATA_SLIM, "fxfx_h012j_nopu_v2_merged.root"),
    jobs_meta=os.path.join(paths.VALIDATION, "fxfx_h012j", "jobs_meta.json"),
)
SAMPLES["fxfx_h012j_pu"] = dict(SAMPLES["fxfx_h012j"], delphes_file="delphes_pu.root",
                                slim=os.path.join(paths.DATA_SLIM, "fxfx_h012j_pu_v2_merged.root"))

SAMPLES["fxfx_h012j_v2"] = dict(
    SAMPLES["fxfx_h012j"], data_dir=os.path.join(paths.DATA, "nlo_fxfx", "h012j_v2_prod"),
    slim=os.path.join(paths.DATA_SLIM, "fxfx_h012j_v2_nopu_v2_merged.root"), first_seed=540701, n_jobs=100,
)
SAMPLES["fxfx_h012j_v2_pu"] = dict(SAMPLES["fxfx_h012j_v2"], delphes_file="delphes_pu.root",
                                   slim=os.path.join(paths.DATA_SLIM, "fxfx_h012j_v2_pu_v2_merged.root"))
# FxFx H + 0,1,2,3j
SAMPLES["fxfx_h0123j"] = dict(
    SAMPLES["fxfx_h012j_v2"], data_dir=os.path.join(paths.DATA, "nlo_fxfx", "h0123j_prod"),
    slim=os.path.join(paths.DATA_SLIM, "fxfx_h0123j_nopu_v2_merged.root"), first_seed=545701, n_jobs=None,
    jobs_meta=os.path.join(paths.VALIDATION, "fxfx_h0123j", "jobs_meta.json"),
)
SAMPLES["fxfx_h0123j_pu"] = dict(SAMPLES["fxfx_h0123j"], delphes_file="delphes_pu.root",
                                 slim=os.path.join(paths.DATA_SLIM, "fxfx_h0123j_pu_v2_merged.root"))

# shower variations: signal_h0123j LHE re-showered (same seeds) with ISR, FSR, MPI or all three switched off
for _v in ("isroff", "fsroff", "mpioff", "alloff"):
    _n = f"signal_h0123j_sh_{_v}"
    SAMPLES[_n] = dict(SAMPLES["signal_h0123j"], data_dir=os.path.join(paths.DATA_DELPHES, _n), out_log=_condor_out(_n),
                       reshower_from=SAMPLES["signal_h0123j"]["data_dir"], gridpack=False, n_jobs=100,
                       pythia8_card=os.path.join(paths.PYTHIA8_CARDS, f"pythia8_card_mlm_ggHjj_sh_{_v}.dat"),
                       jobs_meta=os.path.join(paths.VALIDATION, "signal_h0123j", "jobs_meta.json"))


def get(name):
    if name not in SAMPLES:
        raise KeyError(f"unknown sample {name}; known: {', '.join(SAMPLES)}")
    s = dict(SAMPLES[name])
    s["name"] = name
    return s
