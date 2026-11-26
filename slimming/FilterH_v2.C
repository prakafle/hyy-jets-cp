// FilterH_v2: Delphes -> slim ntuple for the ggF H(->yy) + >=2 jets CP analysis.
//
// Every event is written (--presel for large backgrounds); reco_stage / ptcl_stage are flags, not filters.
// Stored: central weight + named MG5 rwgt points, the morphing basis (w_even, w_odd, w_int), reco and
// particle-level photons and jets (HGam-like truth: anti-kT 0.4 on stable non-neutrino particles, dR(j, y) > 0.4),
// the hard-process partons (px, py, pz, E, pid) for the optimal observables, and a Metadata tree per input file
// with N_LHE and the sums of weights before any cut.
//
// Usage:
//   ./FilterH_v2 <in.root> <out.root> [--job-id N] [--n-lhe N] [--rwgt name1,name2,...]
//                [--sample NAME] [--presel] [--central-slot K] [--keep-slots LIST]
//   --rwgt: rwgt names in any order; without it only the central weight is stored.
//   --n-lhe: number of LHE events of this file.
//   --central-slot: central weight from Weight slot K instead of the slot rule (MG5 LO: the slot before the
//           rwgt points). FxFx showers have the central weight in slot 0, then the LHE scale weights.
//   --keep-slots: also store the raw Weight slots LIST (e.g. 1-9 or 1,2,5) as w_slot<k>, with their sums in
//           the Metadata (sumw_slot<k>, sumw_slot<k>_sq), e.g. the (mu_R, mu_F) scale weights.
//
// Normalisation: sigma_k = BR(yy) * sum_{selected, all files} w_k / sum_{files} n_lhe  (weights in pb,
// event_norm = average). Keep the sign of the weights.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "TChain.h"
#include "TClonesArray.h"
#include "TFile.h"
#include "TLorentzVector.h"
#include "TTree.h"
#include "classes/DelphesClasses.h"
#include "ExRootAnalysis/ExRootTreeReader.h"
#include "fastjet/ClusterSequence.hh"

static const char *CODE_VERSION = "FilterH_v2 2.2 (grouped dphi_jj, --keep-slots, prompt photons)";
static const double BR_YY = 2.27e-3;
static const size_t MAX_JETS = 6;

// ---- small helpers
static double wrapPhi(double d)
{
  while(d > M_PI) d -= 2 * M_PI;
  while(d <= -M_PI) d += 2 * M_PI;
  return d;
}
static double dR(double eta1, double phi1, double eta2, double phi2)
{
  return std::hypot(eta1 - eta2, wrapPhi(phi1 - phi2));
}
static bool photonEtaAcc(double eta)
{
  double a = std::fabs(eta);
  return a < 2.37 && !(a > 1.37 && a < 1.52);
}
static bool isNeutrino(int pid)
{
  int a = std::abs(pid);
  return a == 12 || a == 14 || a == 16;
}
static TLorentzVector ptEtaPhiM(double pt, double eta, double phi, double m)
{
  TLorentzVector v;
  v.SetPtEtaPhiM(pt, eta, phi, m);
  return v;
}

// jet record shared by reco and particle level (level-specific fields left at defaults)
struct JetRec
{
  TLorentzVector p4;
  int btag = -1, flavor = -1, ncharged = -1, nneutral = -1, parton = 0;
  float ptd = -1, girth = -1, cef = -1, width = -1, fracpt[5] = {-1, -1, -1, -1, -1};
};

// ---- high-level variables
// Computed identically at reco and particle level from the two photons and the jets
// (jets already overlap-removed and sorted by pT; only jets with pT > 30, |y| < 4.4 enter).
struct HighLevel
{
  float m_yy, pt_yy, y_yy, ptt_yy, costs_yy, dy_yy, x1, x2;
  int nj25, nj30;
  float m_jj, dy_jj, deta_jj, dphi_jj, dphi_yy_jj, pt_yyjj, m_yyjj, zepp, j3_pt, j3_zepp, min_dr_yj, ht30;
  // grouped signed dphi_jj (Klaemke-Zeppenfeld): jets with y > y_yy (forward) and y < y_yy (backward),
  // dphi = phi(sum pT fwd) - phi(sum pT bwd); -999 without a jet on each side. _grpfb falls back to dphi_jj.
  float dphi_jj_grp, dphi_jj_grpfb;
  int nj_fwd, nj_bwd;

  void reset()
  {
    m_yy = pt_yy = y_yy = ptt_yy = costs_yy = dy_yy = x1 = x2 = -999;
    nj25 = nj30 = nj_fwd = nj_bwd = -1;
    dphi_jj_grp = dphi_jj_grpfb = -999;
    m_jj = dy_jj = deta_jj = dphi_jj = dphi_yy_jj = pt_yyjj = m_yyjj = zepp = j3_pt = j3_zepp = min_dr_yj = ht30 = -999;
  }
  void book(TTree *t, const std::string &pre)
  {
    const char *p = pre.c_str();
    t->Branch(Form("%sm_yy", p), &m_yy);
    t->Branch(Form("%spt_yy", p), &pt_yy);
    t->Branch(Form("%sy_yy", p), &y_yy);
    t->Branch(Form("%sptt_yy", p), &ptt_yy);
    t->Branch(Form("%scosts_yy", p), &costs_yy);
    t->Branch(Form("%sdy_yy", p), &dy_yy);
    t->Branch(Form("%sx1", p), &x1);
    t->Branch(Form("%sx2", p), &x2);
    t->Branch(Form("%snj25", p), &nj25);
    t->Branch(Form("%snj30", p), &nj30);
    t->Branch(Form("%sm_jj", p), &m_jj);
    t->Branch(Form("%sdy_jj", p), &dy_jj);
    t->Branch(Form("%sdeta_jj", p), &deta_jj);
    t->Branch(Form("%sdphi_jj", p), &dphi_jj);
    t->Branch(Form("%sdphi_jj_grp", p), &dphi_jj_grp);
    t->Branch(Form("%sdphi_jj_grpfb", p), &dphi_jj_grpfb);
    t->Branch(Form("%snj_fwd", p), &nj_fwd);
    t->Branch(Form("%snj_bwd", p), &nj_bwd);
    t->Branch(Form("%sdphi_yy_jj", p), &dphi_yy_jj);
    t->Branch(Form("%spt_yyjj", p), &pt_yyjj);
    t->Branch(Form("%sm_yyjj", p), &m_yyjj);
    t->Branch(Form("%szepp", p), &zepp);
    t->Branch(Form("%sj3_pt", p), &j3_pt);
    t->Branch(Form("%sj3_zepp", p), &j3_zepp);
    t->Branch(Form("%smin_dr_yj", p), &min_dr_yj);
    t->Branch(Form("%sht30", p), &ht30);
  }
  void fill(const TLorentzVector &g1, const TLorentzVector &g2, const std::vector<JetRec> &jets)
  {
    TLorentzVector yy = g1 + g2;
    m_yy = yy.M();
    pt_yy = yy.Pt();
    y_yy = yy.Rapidity();
    x1 = g1.Pt() / m_yy;
    x2 = g2.Pt() / m_yy;
    dy_yy = std::fabs(g1.Rapidity() - g2.Rapidity());
    // pT thrust: diphoton pT projected perpendicular to the thrust axis t = (pT1 - pT2)/|pT1 - pT2|
    double tx = g1.Px() - g2.Px(), ty = g1.Py() - g2.Py(), tn = std::hypot(tx, ty);
    ptt_yy = tn > 0 ? std::fabs(yy.Px() * ty - yy.Py() * tx) / tn : 0;
    // |cos theta*| in the Collins-Soper frame (HGam definition)
    double num = (g1.E() + g1.Pz()) * (g2.E() - g2.Pz()) - (g1.E() - g1.Pz()) * (g2.E() + g2.Pz());
    costs_yy = std::fabs(num) / (m_yy * std::sqrt(m_yy * m_yy + pt_yy * pt_yy));

    std::vector<const JetRec *> j30;
    nj25 = 0;
    ht30 = 0;
    for(const auto &j : jets)
    {
      if(std::fabs(j.p4.Rapidity()) >= 4.4) continue;
      if(j.p4.Pt() > 25) nj25++;
      if(j.p4.Pt() > 30) { j30.push_back(&j); ht30 += j.p4.Pt(); }
    }
    nj30 = j30.size();
    if(nj30 >= 1)
    {
      min_dr_yj = 999;
      for(auto *j : j30)
        for(auto *g : {&g1, &g2})
          min_dr_yj = std::min<float>(min_dr_yj, j->p4.DeltaR(*g));
    }
    if(nj30 < 2) return;
    const TLorentzVector &a = j30[0]->p4, &b = j30[1]->p4;
    TLorentzVector jj = a + b;
    m_jj = jj.M();
    double ya = a.Rapidity(), yb = b.Rapidity();
    dy_jj = std::fabs(ya - yb);
    deta_jj = std::fabs(a.Eta() - b.Eta());
    // signed dphi_jj: leading two jets ordered in rapidity, phi(forward) - phi(backward)
    dphi_jj = ya > yb ? wrapPhi(a.Phi() - b.Phi()) : wrapPhi(b.Phi() - a.Phi());
    // grouped dphi_jj over all jets of j30 (same jets as nj30)
    double fx = 0, fy = 0, bx = 0, by = 0;
    nj_fwd = nj_bwd = 0;
    for(auto *j : j30)
    {
      double yj = j->p4.Rapidity();
      if(yj > y_yy) { fx += j->p4.Px(); fy += j->p4.Py(); nj_fwd++; }
      else if(yj < y_yy) { bx += j->p4.Px(); by += j->p4.Py(); nj_bwd++; }
    }
    if(nj_fwd > 0 && nj_bwd > 0)
      dphi_jj_grp = wrapPhi(std::atan2(fy, fx) - std::atan2(by, bx));
    dphi_jj_grpfb = (nj_fwd > 0 && nj_bwd > 0) ? dphi_jj_grp : dphi_jj;
    dphi_yy_jj = std::fabs(wrapPhi(yy.Phi() - jj.Phi()));
    pt_yyjj = (yy + jj).Pt();
    m_yyjj = (yy + jj).M();
    zepp = y_yy - 0.5 * (ya + yb);
    if(nj30 >= 3)
    {
      j3_pt = j30[2]->p4.Pt();
      j3_zepp = (j30[2]->p4.Rapidity() - 0.5 * (ya + yb)) / std::max(dy_jj, 1e-6f);
    }
  }
};

// ---- jet branch block
struct JetBranches
{
  std::vector<float> pt, eta, y, phi, m, ptd, girth, cef, width, fracpt[5];
  std::vector<int> btag, flavor, ncharged, nneutral, parton;
  bool reco;
  void book(TTree *t, const std::string &pre, bool isReco)
  {
    reco = isReco;
    const char *p = pre.c_str();
    t->Branch(Form("%sjet_pt", p), &pt);
    t->Branch(Form("%sjet_eta", p), &eta);
    t->Branch(Form("%sjet_y", p), &y);
    t->Branch(Form("%sjet_phi", p), &phi);
    t->Branch(Form("%sjet_m", p), &m);
    t->Branch(Form("%sjet_ncharged", p), &ncharged);
    t->Branch(Form("%sjet_ptd", p), &ptd);
    if(reco)
    {
      t->Branch(Form("%sjet_nneutral", p), &nneutral);
      t->Branch(Form("%sjet_girth", p), &girth);
      t->Branch(Form("%sjet_cef", p), &cef);
      t->Branch(Form("%sjet_btag", p), &btag);
      t->Branch(Form("%sjet_flavor", p), &flavor);
      for(int k = 0; k < 5; k++) t->Branch(Form("%sjet_fracpt%d", p, k), &fracpt[k]);
    }
    else
    {
      t->Branch(Form("%sjet_width", p), &width);
      t->Branch(Form("%sjet_parton", p), &parton);
    }
  }
  void clear()
  {
    for(auto *v : {&pt, &eta, &y, &phi, &m, &ptd, &girth, &cef, &width}) v->clear();
    for(auto &v : fracpt) v.clear();
    for(auto *v : {&btag, &flavor, &ncharged, &nneutral, &parton}) v->clear();
  }
  void fill(const std::vector<JetRec> &jets)
  {
    clear();
    for(size_t i = 0; i < jets.size() && i < MAX_JETS; i++)
    {
      const JetRec &j = jets[i];
      pt.push_back(j.p4.Pt());
      eta.push_back(j.p4.Eta());
      y.push_back(j.p4.Rapidity());
      phi.push_back(j.p4.Phi());
      m.push_back(j.p4.M());
      ncharged.push_back(j.ncharged);
      ptd.push_back(j.ptd);
      nneutral.push_back(j.nneutral);
      girth.push_back(j.girth);
      cef.push_back(j.cef);
      btag.push_back(j.btag);
      flavor.push_back(j.flavor);
      width.push_back(j.width);
      parton.push_back(j.parton);
      for(int k = 0; k < 5; k++) fracpt[k].push_back(j.fracpt[k]);
    }
  }
};

// ---- particle-level helpers
// Follow single-daughter copies of particle i (same PID) down to its final copy.
static int finalCopy(int i, TClonesArray *parts)
{
  int n = parts->GetEntriesFast();
  for(int it = 0; it < 50; it++)
  {
    GenParticle *p = (GenParticle *)parts->At(i);
    if(p->Status == 1) return i;
    int a = p->D1, b = p->D2;
    if(a < 0) return i;
    int next = -1;
    for(int k = a; k <= (b >= a ? b : a); k++)
      if(k >= 0 && k < n && ((GenParticle *)parts->At(k))->PID == p->PID) { next = k; break; }
    if(next < 0) return i;
    i = next;
  }
  return i;
}

// The two photons from the Higgs decay, as final copies; empty if not found.
static std::vector<int> higgsPhotons(TClonesArray *parts)
{
  int n = parts->GetEntriesFast();
  for(int i = 0; i < n; i++)
  {
    GenParticle *p = (GenParticle *)parts->At(i);
    if(p->PID != 25 || p->D1 < 0) continue;
    int a = p->D1, b = p->D2 >= p->D1 ? p->D2 : p->D1;
    std::vector<int> ds;
    for(int k = a; k <= b; k++)
      if(k >= 0 && k < n) ds.push_back(k);
    if(ds.size() == 2 && ((GenParticle *)parts->At(ds[0]))->PID == 22 && ((GenParticle *)parts->At(ds[1]))->PID == 22)
      return {finalCopy(ds[0], parts), finalCopy(ds[1], parts)};
  }
  return {};
}

// True if no ancestor of particle i (via M1 and M2) is a decayed hadron (status 2, |PID| >= 100).
// Beam protons and Sherpa's remnant diquarks are status 4/11, so they do not count.
static bool isPrompt(int i, TClonesArray *parts)
{
  int n = parts->GetEntriesFast();
  std::vector<int> todo = {i};
  std::vector<char> seen(n, 0);
  for(size_t it = 0; it < todo.size() && it < 5000; it++)
  {
    GenParticle *p = (GenParticle *)parts->At(todo[it]);
    if(todo[it] != i && p->Status == 2 && std::abs(p->PID) >= 100) return false;
    for(int m : {p->M1, p->M2})
      if(m >= 0 && m < n && !seen[m]) { seen[m] = 1; todo.push_back(m); }
  }
  return true;
}

// Photons of the hard process: the Higgs daughters if there is a H -> yy (source 1), otherwise the
// final copies of the two leading status-23 photons (source 2, e.g. MG5 + Pythia gamma gamma + jets), otherwise
// the two leading prompt stable photons (source 3: Sherpa, whose HepMC3 has no status 23); empty if none.
static std::vector<int> hardPhotons(TClonesArray *parts, int &source)
{
  std::vector<int> h = higgsPhotons(parts);
  if(h.size() == 2) { source = 1; return h; }
  std::vector<int> cand;
  for(int i = 0; i < parts->GetEntriesFast(); i++)
  {
    GenParticle *p = (GenParticle *)parts->At(i);
    if(p->PID == 22 && p->Status == 23) cand.push_back(i);
  }
  if(cand.size() < 2)
  {
    cand.clear();
    for(int i = 0; i < parts->GetEntriesFast(); i++)
    {
      GenParticle *p = (GenParticle *)parts->At(i);
      if(p->PID == 22 && p->Status == 1 && p->PT > 5.0 && isPrompt(i, parts)) cand.push_back(i);
    }
    if(cand.size() < 2) { source = 0; return {}; }
    std::sort(cand.begin(), cand.end(), [parts](int a, int b) {
      return ((GenParticle *)parts->At(a))->PT > ((GenParticle *)parts->At(b))->PT;
    });
    source = 3;
    return {cand[0], cand[1]};
  }
  std::sort(cand.begin(), cand.end(), [parts](int a, int b) {
    return ((GenParticle *)parts->At(a))->PT > ((GenParticle *)parts->At(b))->PT;
  });
  source = 2;
  return {finalCopy(cand[0], parts), finalCopy(cand[1], parts)};
}

// ---- main
int main(int argc, char **argv)
{
  if(argc < 3)
  {
    std::cout << "Usage: ./FilterH_v2 <in.root> <out.root> [--job-id N] [--n-lhe N] "
                 "[--rwgt n1,n2,...] [--sample NAME] [--presel] [--central-slot K] [--keep-slots LIST]" << std::endl;
    return 1;
  }
  std::string inName = argv[1], outName = argv[2], sample = "unknown";
  int jobId = -1;
  long long nLHE = -1;
  bool presel = false;
  int centralSlot = -1;   // -1: slot rule
  std::vector<std::string> rwgt;
  std::vector<int> keepSlots;
  for(int i = 3; i < argc; i++)
  {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if(i + 1 >= argc) { std::cerr << "missing value for " << a << std::endl; std::exit(1); }
      return argv[++i];
    };
    if(a == "--job-id") jobId = std::atoi(next().c_str());
    else if(a == "--n-lhe") nLHE = std::atoll(next().c_str());
    else if(a == "--sample") sample = next();
    else if(a == "--presel") presel = true;
    else if(a == "--central-slot") centralSlot = std::atoi(next().c_str());
    else if(a == "--keep-slots")
    {
      std::stringstream ss(next());
      std::string item;
      while(std::getline(ss, item, ','))
      {
        if(item.empty()) continue;
        size_t d = item.find('-');
        int lo = std::atoi(item.substr(0, d).c_str()), hi = d == std::string::npos ? lo : std::atoi(item.substr(d + 1).c_str());
        for(int k = lo; k <= hi; k++) keepSlots.push_back(k);
      }
    }
    else if(a == "--rwgt")
    {
      std::stringstream ss(next());
      std::string item;
      while(std::getline(ss, item, ','))
        if(!item.empty()) rwgt.push_back(item);
    }
    else { std::cerr << "unknown option " << a << std::endl; return 1; }
  }

  TChain chain("Delphes");
  chain.Add(inName.c_str());
  ExRootTreeReader reader(&chain);
  Long64_t nEntries = reader.GetEntries();
  if(nEntries == 0) { std::cerr << "no events in " << inName << std::endl; return 1; }
  TClonesArray *bPhoton = reader.UseBranch("Photon");
  TClonesArray *bJet = reader.UseBranch("Jet");
  TClonesArray *bElectron = reader.UseBranch("Electron");
  TClonesArray *bMuon = reader.UseBranch("Muon");
  TClonesArray *bMET = reader.UseBranch("MissingET");
  TClonesArray *bHT = reader.UseBranch("ScalarHT");
  TClonesArray *bParticle = reader.UseBranch("Particle");
  TClonesArray *bWeight = reader.UseBranch("Weight");
  // Delphes GenJets (the card writes them down to 5 GeV): truth labels of reco jets for the JVT / pile-up studies
  // (analysis/jvt_emulation.labels needs truth jets down to 4 GeV; the particle-level jets below start at 20 GeV)
  TClonesArray *bGenJet = chain.GetBranch("GenJet") ? reader.UseBranch("GenJet") : nullptr;

  // ZSTD (algorithm 5), level 5
  TFile *out = TFile::Open(outName.c_str(), "RECREATE", "", 505);
  TTree *t = new TTree("Events", "FilterH_v2: reco (reco_), particle level (ptcl_), hard scatter (hs_)");

  // ---- identifiers, flags
  int b_job = jobId, b_npart = 0, reco_stage = 0, ptcl_stage = 0;
  Long64_t b_index = 0;
  bool pass_reco = false, pass_fid = false;
  t->Branch("job_id", &b_job);
  t->Branch("event_index", &b_index);
  t->Branch("lhe_npartons", &b_npart);
  t->Branch("reco_stage", &reco_stage);
  t->Branch("ptcl_stage", &ptcl_stage);
  t->Branch("pass_reco", &pass_reco);
  t->Branch("pass_fid", &pass_fid);

  // ---- weights
  std::vector<std::string> sorted = rwgt;
  std::sort(sorted.begin(), sorted.end());
  std::map<std::string, double> wNamed;
  std::map<std::string, std::string> branchOf; // at1p00_bt0p00 -> w_at1bt0
  auto shortName = [](const std::string &n) {
    // at1p00_bt0p00 -> at1bt0, at0p30_bt0p50 -> at0p3bt0p5, atm0p50_bt1p00 -> atm0p5bt1
    std::string s;
    for(const std::string &part : {n.substr(0, n.find('_')), n.substr(n.find('_') + 1)})
    {
      std::string q = part;
      size_t pp = q.find('p');
      if(pp != std::string::npos)
      {
        std::string dec = q.substr(pp + 1);
        while(!dec.empty() && dec.back() == '0') dec.pop_back();
        q = q.substr(0, pp) + (dec.empty() ? "" : "p" + dec);
      }
      s += q;
    }
    return s;
  };
  double w_nominal = 1, w_even = 0, w_odd = 0, w_int = 0, oo1 = 0, oo2 = 0;
  t->Branch("w_nominal", &w_nominal);
  for(const auto &n : rwgt)
  {
    wNamed[n] = 0;
    branchOf[n] = "w_" + shortName(n);
    t->Branch(branchOf[n].c_str(), &wNamed[n]);
  }
  std::vector<double> wSlot(keepSlots.size(), 0.), sumwSlot(keepSlots.size(), 0.), sumw2Slot(keepSlots.size(), 0.);
  for(size_t k = 0; k < keepSlots.size(); k++) t->Branch(("w_slot" + std::to_string(keepSlots[k])).c_str(), &wSlot[k]);
  bool hasBasis = wNamed.count("at1p00_bt0p00") && wNamed.count("at0p00_bt1p00") && wNamed.count("at1p00_bt1p00");
  if(hasBasis)
  {
    t->Branch("w_even", &w_even);
    t->Branch("w_odd", &w_odd);
    t->Branch("w_int", &w_int);
    t->Branch("oo1_rwgt", &oo1);
    t->Branch("oo2_rwgt", &oo2);
  }

  // ---- reco objects
  std::vector<float> rph_pt, rph_eta, rph_phi, rph_e, rph_iso, rph_isoch, rph_isoneu;
  int reco_nph = 0, reco_nel = 0, reco_nmu = 0;
  float reco_lep_pt = -999, reco_lep_eta = -999, reco_lep_phi = -999, reco_met = -999, reco_met_phi = -999, reco_scalarht = -999;
  t->Branch("reco_nph", &reco_nph);
  t->Branch("reco_ph_pt", &rph_pt);
  t->Branch("reco_ph_eta", &rph_eta);
  t->Branch("reco_ph_phi", &rph_phi);
  t->Branch("reco_ph_e", &rph_e);
  t->Branch("reco_ph_iso", &rph_iso);
  t->Branch("reco_ph_sumptcharged", &rph_isoch);
  t->Branch("reco_ph_sumptneutral", &rph_isoneu);
  JetBranches recoJets;
  recoJets.book(t, "reco_", true);
  t->Branch("reco_nel", &reco_nel);
  t->Branch("reco_nmu", &reco_nmu);
  t->Branch("reco_lep_pt", &reco_lep_pt);
  t->Branch("reco_lep_eta", &reco_lep_eta);
  t->Branch("reco_lep_phi", &reco_lep_phi);
  t->Branch("reco_met", &reco_met);
  t->Branch("reco_met_phi", &reco_met_phi);
  t->Branch("reco_scalarht", &reco_scalarht);
  HighLevel recoHL;
  recoHL.book(t, "reco_");
  std::vector<float> gj_pt, gj_eta, gj_phi;
  t->Branch("gen_jet_pt", &gj_pt);
  t->Branch("gen_jet_eta", &gj_eta);
  t->Branch("gen_jet_phi", &gj_phi);

  // ---- particle-level objects
  std::vector<float> pph_pt, pph_eta, pph_phi, pph_e, pph_iso;
  int ptcl_ph_source = 0;
  t->Branch("ptcl_ph_source", &ptcl_ph_source);
  t->Branch("ptcl_ph_pt", &pph_pt);
  t->Branch("ptcl_ph_eta", &pph_eta);
  t->Branch("ptcl_ph_phi", &pph_phi);
  t->Branch("ptcl_ph_e", &pph_e);
  t->Branch("ptcl_ph_iso", &pph_iso);
  JetBranches ptclJets;
  ptclJets.book(t, "ptcl_", false);
  HighLevel ptclHL;
  ptclHL.book(t, "ptcl_");

  // ---- hard scatter
  std::vector<int> hs_pid, hs_status;
  std::vector<float> hs_px, hs_py, hs_pz, hs_e;
  t->Branch("hs_pid", &hs_pid);
  t->Branch("hs_status", &hs_status);
  t->Branch("hs_px", &hs_px);
  t->Branch("hs_py", &hs_py);
  t->Branch("hs_pz", &hs_pz);
  t->Branch("hs_e", &hs_e);

  // ---- metadata accumulators (all events, before any cut)
  std::map<std::string, double> sumw, sumw2;
  double sumwNominal = 0, sumw2Nominal = 0;
  long long nNeg = 0, nWritten = 0;
  int nSlotsSeen = -1;

  fastjet::JetDefinition jetDef(fastjet::antikt_algorithm, 0.4);

  for(Long64_t entry = 0; entry < nEntries; entry++)
  {
    reader.ReadEntry(entry);
    b_index = entry;
    if(entry % 5000 == 0) std::cout << "event " << entry << " / " << nEntries << std::endl;

    // ---- weights
    int nSlots = bWeight ? bWeight->GetEntriesFast() : 0;
    if(nSlotsSeen < 0) nSlotsSeen = nSlots;
    if(nSlots != nSlotsSeen) { std::cerr << "inconsistent number of weights at event " << entry << std::endl; return 2; }
    int nR = rwgt.size();
    if((nSlots > 0 || nR > 0) && nSlots < nR + 1) { std::cerr << "only " << nSlots << " weight slots for " << nR << " rwgt names" << std::endl; return 2; }
    // last nR slots: rwgt points in sorted-name order; the slot before them: central weight
    int first = nSlots - nR;
    if(centralSlot >= nSlots) { std::cerr << "--central-slot " << centralSlot << " but only " << nSlots << " weight slots" << std::endl; return 2; }
    w_nominal = centralSlot >= 0 ? ((Weight *)bWeight->At(centralSlot))->Weight
                                 : nSlots > 0 ? ((Weight *)bWeight->At(first - 1))->Weight : 1.0;
    for(int k = 0; k < nR; k++) wNamed[sorted[k]] = ((Weight *)bWeight->At(first + k))->Weight;
    for(size_t k = 0; k < keepSlots.size(); k++)
    {
      if(keepSlots[k] < 0 || keepSlots[k] >= nSlots) { std::cerr << "--keep-slots " << keepSlots[k] << " but only " << nSlots << " weight slots" << std::endl; return 2; }
      wSlot[k] = ((Weight *)bWeight->At(keepSlots[k]))->Weight;
      sumwSlot[k] += wSlot[k];
      sumw2Slot[k] += wSlot[k] * wSlot[k];
    }
    if(hasBasis)
    {
      double w10 = wNamed["at1p00_bt0p00"], w01 = wNamed["at0p00_bt1p00"], w11 = wNamed["at1p00_bt1p00"];
      w_even = w10;
      w_odd = w01;
      w_int = w11 - w10 - w01;
      oo1 = w10 != 0 ? w_int / w10 : 0;
      oo2 = w10 != 0 ? w_odd / w10 : 0;
    }
    sumwNominal += w_nominal;
    sumw2Nominal += w_nominal * w_nominal;
    if(w_nominal < 0) nNeg++;
    for(auto &kv : wNamed) { sumw[kv.first] += kv.second; sumw2[kv.first] += kv.second * kv.second; }

    // ---- reco photons (Tight ID + isolation applied in the card)
    std::vector<Photon *> acc;
    for(int i = 0; i < (bPhoton ? bPhoton->GetEntriesFast() : 0); i++)
    {
      Photon *p = (Photon *)bPhoton->At(i);
      if(photonEtaAcc(p->Eta)) acc.push_back(p);
    }
    std::sort(acc.begin(), acc.end(), [](Photon *a, Photon *b) { return a->PT > b->PT; });
    reco_nph = acc.size();
    for(auto *v : {&rph_pt, &rph_eta, &rph_phi, &rph_e, &rph_iso, &rph_isoch, &rph_isoneu}) v->clear();
    for(size_t i = 0; i < acc.size() && i < 2; i++)
    {
      rph_pt.push_back(acc[i]->PT);
      rph_eta.push_back(acc[i]->Eta);
      rph_phi.push_back(acc[i]->Phi);
      rph_e.push_back(acc[i]->E);
      rph_iso.push_back(acc[i]->IsolationVar);
      rph_isoch.push_back(acc[i]->SumPtCharged);
      rph_isoneu.push_back(acc[i]->SumPtNeutral);
    }
    // stage: 0 fail, 1 >=2 photons in acceptance, 2 105<myy<160, 3 pT/myy cuts, 4 >=2 jets
    reco_stage = 0;
    TLorentzVector g1, g2;
    recoHL.reset();
    if(acc.size() >= 2)
    {
      reco_stage = 1;
      g1 = ptEtaPhiM(acc[0]->PT, acc[0]->Eta, acc[0]->Phi, 0);
      g2 = ptEtaPhiM(acc[1]->PT, acc[1]->Eta, acc[1]->Phi, 0);
      double myy = (g1 + g2).M();
      if(myy > 105 && myy < 160)
      {
        reco_stage = 2;
        if(g1.Pt() / myy > 0.35 && g2.Pt() / myy > 0.25) reco_stage = 3;
      }
    }
    // reco jets: pT > 20, |eta| < 5 (so that every jet with |y| < 4.4 is kept),
    // dR(j, leading two acceptance photons) > 0.4
    std::vector<JetRec> rjets;
    for(int i = 0; i < (bJet ? bJet->GetEntriesFast() : 0); i++)
    {
      Jet *j = (Jet *)bJet->At(i);
      if(j->PT <= 20 || std::fabs(j->Eta) >= 5.0) continue;
      bool overlap = false;
      for(size_t k = 0; k < acc.size() && k < 2; k++)
        if(dR(j->Eta, j->Phi, acc[k]->Eta, acc[k]->Phi) <= 0.4) overlap = true;
      if(overlap) continue;
      JetRec r;
      r.p4 = ptEtaPhiM(j->PT, j->Eta, j->Phi, j->Mass);
      r.btag = j->BTag;
      r.flavor = j->Flavor;
      r.ncharged = j->NCharged;
      r.nneutral = j->NNeutrals;
      r.ptd = j->PTD;
      r.girth = j->MeanSqDeltaR;
      r.cef = j->ChargedEnergyFraction;
      for(int k = 0; k < 5; k++) r.fracpt[k] = j->FracPt[k];
      rjets.push_back(r);
    }
    std::sort(rjets.begin(), rjets.end(), [](const JetRec &a, const JetRec &b) { return a.p4.Pt() > b.p4.Pt(); });
    recoJets.fill(rjets);
    if(reco_stage >= 1)
    {
      recoHL.fill(g1, g2, rjets);
      if(reco_stage == 3 && recoHL.nj30 >= 2) reco_stage = 4;
    }
    pass_reco = reco_stage == 4;

    // leptons, MET
    reco_nel = reco_nmu = 0;
    reco_lep_pt = reco_lep_eta = reco_lep_phi = -999;
    for(int i = 0; i < (bElectron ? bElectron->GetEntriesFast() : 0); i++)
    {
      Electron *e = (Electron *)bElectron->At(i);
      if(e->PT <= 10 || std::fabs(e->Eta) >= 2.47) continue;
      reco_nel++;
      if(e->PT > reco_lep_pt) { reco_lep_pt = e->PT; reco_lep_eta = e->Eta; reco_lep_phi = e->Phi; }
    }
    for(int i = 0; i < (bMuon ? bMuon->GetEntriesFast() : 0); i++)
    {
      Muon *mu = (Muon *)bMuon->At(i);
      if(mu->PT <= 10 || std::fabs(mu->Eta) >= 2.7) continue;
      reco_nmu++;
      if(mu->PT > reco_lep_pt) { reco_lep_pt = mu->PT; reco_lep_eta = mu->Eta; reco_lep_phi = mu->Phi; }
    }
    if(bMET && bMET->GetEntriesFast() > 0)
    {
      MissingET *m = (MissingET *)bMET->At(0);
      reco_met = m->MET;
      reco_met_phi = m->Phi;
    }
    if(bHT && bHT->GetEntriesFast() > 0) reco_scalarht = ((ScalarHT *)bHT->At(0))->HT;
    gj_pt.clear(); gj_eta.clear(); gj_phi.clear();
    for(int i = 0; i < (bGenJet ? bGenJet->GetEntriesFast() : 0); i++)
    {
      Jet *g = (Jet *)bGenJet->At(i);
      if(g->PT <= 4.0 || std::fabs(g->Eta) >= 5.0) continue;
      gj_pt.push_back(g->PT); gj_eta.push_back(g->Eta); gj_phi.push_back(g->Phi);
    }

    // ---- particle level
    int nP = bParticle ? bParticle->GetEntriesFast() : 0;
    for(auto *v : {&pph_pt, &pph_eta, &pph_phi, &pph_e, &pph_iso}) v->clear();
    hs_pid.clear(); hs_status.clear(); hs_px.clear(); hs_py.clear(); hs_pz.clear(); hs_e.clear();
    b_npart = 0;
    std::vector<fastjet::PseudoJet> inputs;
    std::vector<int> partons; // status-23 quarks and gluons, for the jet parton label
    for(int i = 0; i < nP; i++)
    {
      GenParticle *p = (GenParticle *)bParticle->At(i);
      int st = p->Status;
      if(st == 21 || st == 22 || st == 23)
      {
        hs_pid.push_back(p->PID);
        hs_status.push_back(st);
        hs_px.push_back(p->Px);
        hs_py.push_back(p->Py);
        hs_pz.push_back(p->Pz);
        hs_e.push_back(p->E);
        if(st == 23 && (std::abs(p->PID) <= 5 || p->PID == 21)) { b_npart++; partons.push_back(i); }
      }
      if(st == 1 && !isNeutrino(p->PID))
      {
        fastjet::PseudoJet pj(p->Px, p->Py, p->Pz, p->E);
        pj.set_user_index(i);
        inputs.push_back(pj);
      }
    }

    ptcl_stage = 0;
    ptclHL.reset();
    std::vector<int> hph = hardPhotons(bParticle, ptcl_ph_source);
    TLorentzVector h1, h2;
    bool fidPhotons = false;
    if(hph.size() == 2)
    {
      GenParticle *p1 = (GenParticle *)bParticle->At(hph[0]), *p2 = (GenParticle *)bParticle->At(hph[1]);
      if(p2->PT > p1->PT) std::swap(p1, p2), std::swap(hph[0], hph[1]);
      h1 = ptEtaPhiM(p1->PT, p1->Eta, p1->Phi, 0);
      h2 = ptEtaPhiM(p2->PT, p2->Eta, p2->Phi, 0);
      // truth isolation: sum pT of stable visible particles within dR < 0.2, excluding the two photons
      float iso[2] = {0, 0};
      for(const auto &pj : inputs)
      {
        int idx = pj.user_index();
        if(idx == hph[0] || idx == hph[1]) continue;
        GenParticle *q = (GenParticle *)bParticle->At(idx);
        GenParticle *ph[2] = {p1, p2};
        for(int k = 0; k < 2; k++)
          if(dR(q->Eta, q->Phi, ph[k]->Eta, ph[k]->Phi) < 0.2) iso[k] += q->PT;
      }
      GenParticle *ph[2] = {p1, p2};
      for(int k = 0; k < 2; k++)
      {
        pph_pt.push_back(ph[k]->PT);
        pph_eta.push_back(ph[k]->Eta);
        pph_phi.push_back(ph[k]->Phi);
        pph_e.push_back(ph[k]->E);
        pph_iso.push_back(iso[k] / ph[k]->PT);
      }
      double myy = (h1 + h2).M();
      fidPhotons = photonEtaAcc(p1->Eta) && photonEtaAcc(p2->Eta) && h1.Pt() / myy > 0.35 && h2.Pt() / myy > 0.25 &&
                   myy > 105 && myy < 160 && iso[0] < 0.05 * p1->PT && iso[1] < 0.05 * p2->PT;
    }

    // particle-level jets: anti-kT 0.4 on stable non-neutrino particles (= Delphes GenJet),
    // pT > 20, |eta| < 5, removed if dR(j, Higgs photon) < 0.4
    std::vector<JetRec> pjets;
    fastjet::ClusterSequence cs(inputs, jetDef);
    for(const auto &j : fastjet::sorted_by_pt(cs.inclusive_jets(20.0)))
    {
      if(std::fabs(j.eta()) >= 5.0) continue;
      if(hph.size() == 2 && (dR(j.eta(), j.phi_std(), h1.Eta(), h1.Phi()) < 0.4 || dR(j.eta(), j.phi_std(), h2.Eta(), h2.Phi()) < 0.4))
        continue;
      JetRec r;
      r.p4.SetPxPyPzE(j.px(), j.py(), j.pz(), j.E());
      int nch = 0;
      double sumpt = 0, sumpt2 = 0, sumptdr = 0;
      for(const auto &c : j.constituents())
      {
        GenParticle *q = (GenParticle *)bParticle->At(c.user_index());
        if(q->Charge != 0 && q->PT > 0.5) nch++;
        sumpt += c.pt();
        sumpt2 += c.pt() * c.pt();
        sumptdr += c.pt() * c.delta_R(j);
      }
      r.ncharged = nch;
      r.ptd = sumpt > 0 ? std::sqrt(sumpt2) / sumpt : -1;
      r.width = sumpt > 0 ? sumptdr / sumpt : -1;
      // parton label: PDG ID of the nearest status-23 parton within dR < 0.4 (0 if none)
      double best = 0.4;
      for(int ip : partons)
      {
        GenParticle *q = (GenParticle *)bParticle->At(ip);
        double d = dR(j.eta(), j.phi_std(), q->Eta, q->Phi);
        if(d < best) { best = d; r.parton = q->PID; }
      }
      pjets.push_back(r);
    }
    ptclJets.fill(pjets);
    if(hph.size() == 2)
    {
      ptclHL.fill(h1, h2, pjets);
      if(fidPhotons) ptcl_stage = ptclHL.nj30 >= 2 ? 2 : 1;
    }
    pass_fid = ptcl_stage == 2;

    // ---- optional loose preselection (backgrounds)
    if(presel)
    {
      int nrj = 0, npj = 0;
      for(const auto &j : rjets) if(j.p4.Pt() > 20) nrj++;
      for(const auto &j : pjets) if(j.p4.Pt() > 20) npj++;
      bool recoLoose = acc.size() >= 2 && acc[1]->PT > 20 && nrj >= 2;
      bool ptclLoose = hph.size() == 2 && h2.Pt() > 20 && npj >= 2;
      if(!recoLoose && !ptclLoose) continue;
    }
    t->Fill();
    nWritten++;
  }

  // ---- metadata
  TTree *meta = new TTree("Metadata", "one row per input file; sums of weights over all events before cuts");
  std::string s_sample = sample, s_input = inName, s_version = CODE_VERSION, s_rwgt_card, s_rwgt_slot;
  for(const auto &n : rwgt) s_rwgt_card += (s_rwgt_card.empty() ? "" : ",") + n;
  for(const auto &n : sorted) s_rwgt_slot += (s_rwgt_slot.empty() ? "" : ",") + n;
  Long64_t m_nlhe = nLHE, m_ndel = nEntries, m_nwritten = nWritten, m_nneg = nNeg;
  int m_job = jobId, m_nslots = nSlotsSeen, m_central = centralSlot;
  double m_br = BR_YY;
  meta->Branch("job_id", &m_job);
  meta->Branch("n_lhe", &m_nlhe);
  meta->Branch("n_delphes", &m_ndel);
  meta->Branch("n_written", &m_nwritten);
  meta->Branch("n_negative", &m_nneg);
  meta->Branch("n_weight_slots", &m_nslots);
  meta->Branch("central_slot", &m_central);   // -1: slot rule
  meta->Branch("br_yy", &m_br);
  meta->Branch("sumw_nominal", &sumwNominal);
  meta->Branch("sumw2_nominal", &sumw2Nominal);
  for(const auto &n : rwgt)
  {
    meta->Branch(("sum" + branchOf[n]).c_str(), &sumw[n]);
    meta->Branch(("sum" + branchOf[n] + "_sq").c_str(), &sumw2[n]);
  }
  for(size_t k = 0; k < keepSlots.size(); k++)
  {
    meta->Branch(("sumw_slot" + std::to_string(keepSlots[k])).c_str(), &sumwSlot[k]);
    meta->Branch(("sumw_slot" + std::to_string(keepSlots[k]) + "_sq").c_str(), &sumw2Slot[k]);
  }
  meta->Branch("sample", &s_sample);
  meta->Branch("input_file", &s_input);
  meta->Branch("code_version", &s_version);
  meta->Branch("rwgt_names", &s_rwgt_card);
  meta->Branch("rwgt_names_slot_order", &s_rwgt_slot);
  meta->Fill();

  out->Write();
  out->Close();
  std::cout << "read " << nEntries << " events, wrote " << nWritten << " to " << outName << std::endl;
  std::cout << "sum of nominal weights " << sumwNominal << " pb; n_lhe " << nLHE << std::endl;
  return 0;
}
