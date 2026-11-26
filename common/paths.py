"""Project paths and external software locations.

Locations come from environment variables; the defaults are relative to the repository.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ANALYSIS = os.path.join(ROOT, "analysis")
CARDS = os.path.join(ROOT, "cards")
DELPHES_CARDS = os.path.join(CARDS, "delphes")
PYTHIA8_CARDS = os.path.join(CARDS, "pythia8")
REWEIGHT_CARDS = os.path.join(CARDS, "reweight")
GENERATION = os.path.join(ROOT, "generation")
CONDOR = os.environ.get("CPHJJ_JOBS", os.path.join(ROOT, "condor"))
VALIDATION = os.environ.get("CPHJJ_RESULTS", os.path.join(ROOT, "validation"))
SLIMMING = os.path.join(ROOT, "slimming")
DATA = os.environ.get("CPHJJ_DATA", os.path.join(ROOT, "data"))
DATA_DELPHES = os.path.join(DATA, "delphes")      # one sub-directory per sample
DATA_SLIM = os.path.join(DATA, "slim")
DATA_GRIDPACKS = os.path.join(DATA, "gridpacks")

# external software
#   CPHJJ_MG5_DIR       MG5_aMC installation (with Pythia8 and Delphes)
#   CPHJJ_LCG_SETUP     script giving python3 + numpy/uproot/ROOT
#   CPHJJ_MG5_ENV       shell lines that set up the MG5/Pythia/Delphes job environment
#   CPHJJ_MG5_LOOP_ENV  environment of the MG5 step for loop-induced (MadLoop) processes
#   CPHJJ_SCHEDULER     "condor" or "slurm"
#   CPHJJ_SEED_OFFSET   added to all generation seeds (keeps productions on different clusters apart)
MG5_DIR = os.environ.get("CPHJJ_MG5_DIR", os.path.join(ROOT, "MG5_aMC_v3_5_5"))
LCG_SETUP = os.environ.get("CPHJJ_LCG_SETUP", "/cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-centos7-gcc11-opt/setup.sh")
MG5_ENV_SETUP = os.environ.get("CPHJJ_MG5_ENV",
                               'source /cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase/user/atlasLocalSetup.sh\n'
                               'lsetup "root 6.22.06-x86_64-centos7-gcc8-opt"').replace("\\n", "\n")
SCHEDULER = os.environ.get("CPHJJ_SCHEDULER", "condor")
# MadLoop's CutTools/ninja need the same compiler they were built with; by default run the MG5 step in the
# analysis environment, with MG5's own PDF sets first on LHAPDF_DATA_PATH.
_LOOP_ENV = (f"source {LCG_SETUP} > /dev/null 2>&1\n"
             f"export LHAPDF_DATA_PATH={MG5_DIR}/HEPTools/lhapdf6_py3/share/LHAPDF:$(lhapdf-config --datadir)")
MG5_LOOP_ENV = os.environ.get("CPHJJ_MG5_LOOP_ENV", _LOOP_ENV).replace("\\n", "\n")
SEED_OFFSET = int(os.environ.get("CPHJJ_SEED_OFFSET", "0"))

# executables MG5 calls for the shower and the detector (gridpack jobs call them directly)
PY8_INTERFACE = os.path.join(MG5_DIR, "HEPTools", "MG5aMC_PY8_interface", "MG5aMC_PY8_interface")
PY8_LIBS = os.path.join(MG5_DIR, "HEPTools", "lib")
DELPHES_HEPMC2 = os.path.join(MG5_DIR, "Delphes", "DelphesHepMC2")

DELPHES_CARD_PROD = os.path.join(DELPHES_CARDS, "delphes_card_ATLAS_Run3_prod.tcl")
DELPHES_CARD_PU_PROD = os.path.join(DELPHES_CARDS, "delphes_card_ATLAS_Run3_PU_prod.tcl")   # <mu> = 55
PYTHIA8_DEFAULT_CLEAN = os.path.join(PYTHIA8_CARDS, "pythia8_card_default_clean.dat")

BR_YY = 2.27e-3   # Pythia forces BR(H -> yy) = 1; multiply Higgs samples by this offline
