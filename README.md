# hyy-jets-cp

Code for the study of CP violation in the Higgs-gluon coupling with H -> yy + jets
(two-jet and three-jet optimal observables, transformer-learned observables, binned (a_t, b_t) fit).

    generation/   MG5_aMC / Pythia8 / Delphes job setup and sample list
    cards/        Pythia8, Delphes and reweighting cards
    slimming/     Delphes -> flat ntuple (ROOT macro)
    analysis/     event variables, signed dphi_jj, optimal observables, NLO and background reweighting
    bdt/          S/B BDT and the CP fits (scripts/cp_constraints.py is the nominal binned fit)
    ml/           ParT / L-GATr networks for the learned observables and the S/B classifier

Python 3.9 with numpy, scipy, uproot, awkward, pandas, matplotlib, xgboost and PyTorch
(lgatr for the L-GATr backbone). The optimal observables need the gg -> Hgg(g) matrix-element
library, set with OO_LIB. Paths are set through environment variables, see common/paths.py.

The event samples are large and are not included; they can be made available on request.
