#!/usr/bin/env python3
"""Patch an MG5 3.5.5 LO gridpack (its own madevent_interface.py) so that event generation works.

1. With >= 80 channels, GridPackCmd.do_combine_events divides by results.current['cross'], which is 0 in gridpack
   runs (ZeroDivisionError, no events): use the channel sum instead, and keep the total sigma for the <init> block.
2. Each partial unweighting is capped at the nevents of the gridpack build: use max(requested, build nevents).

Usage: python3 patch_gridpack.py <gridpack.tar.gz> [--out patched.tar.gz]   (default: in place)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

TARGET = os.path.join("madevent", "bin", "internal", "madevent_interface.py")
MARK = "# cphjj_paper patch_gridpack.py"
MARK_CAP = "max(self.nb_event, self.run_card['nevents'])"   # present once the cap patch is applied

OLD_LOOP = """        Gdirs = self.get_Gdir()
        Gdirs.sort()
        for Gdir in Gdirs:
            #mfactor already taken into accoun in auto_dsig.f
            if os.path.exists(pjoin(Gdir, 'events.lhe')):"""
NEW_LOOP = """        Gdirs = self.get_Gdir()
        Gdirs.sort()
        %s: results.current['cross'] is 0 in gridpack runs; use the channel sum
        cross_ref = self.results.current['cross']
        if not cross_ref:
            cross_ref = 0.
            for Gdir in Gdirs:
                if os.path.exists(pjoin(Gdir, 'events.lhe')):
                    r = sum_html.OneResult('')
                    r.read_results(pjoin(Gdir, 'results.dat'))
                    cross_ref += r.get('axsec')*gscalefact[Gdir]
        tot_xsec = 0.
        for Gdir in Gdirs:
            #mfactor already taken into accoun in auto_dsig.f
            if os.path.exists(pjoin(Gdir, 'events.lhe')):""" % MARK
OLD_SUM = """                sum_xsec += result.get('xsec')*gscalefact[Gdir]
"""
NEW_SUM = """                sum_xsec += result.get('xsec')*gscalefact[Gdir]
                tot_xsec += result.get('xsec')*gscalefact[Gdir]
"""
OLD_DIV = "sum_axsec/self.results.current['cross']),self.run_card['nevents'])"
NEW_DIV = "sum_axsec/cross_ref),self.run_card['nevents'])"
OLD_INFO1 = "        self.banner.add_generation_info(sum_xsec, self.nb_event)\n"
NEW_INFO1 = "        self.banner.add_generation_info(tot_xsec, self.nb_event)\n"
OLD_INFO2 = "        self.banner.add_generation_info(sum_xsec, nb_event)\n"
NEW_INFO2 = "        self.banner.add_generation_info(tot_xsec, nb_event)\n"


OLD_CAP = "sum_axsec/cross_ref),self.run_card['nevents'])"
NEW_CAP = "sum_axsec/cross_ref),max(self.nb_event, self.run_card['nevents']))"


def patch_cap(t):
    if MARK_CAP in t:
        return t, False
    if t.count(OLD_CAP) != 1:
        sys.exit(f"patch_gridpack: expected 1 match of {OLD_CAP!r}, found {t.count(OLD_CAP)}")
    return t.replace(OLD_CAP, NEW_CAP), True


def patch_text(t):
    if MARK in t:
        return patch_cap(t)
    start = t.index("class GridPackCmd")
    end = t.index("class MadLoopInitializer")
    body = t[start:end]
    for old, new, n in ((OLD_LOOP, NEW_LOOP, 1), (OLD_SUM, NEW_SUM, 1), (OLD_DIV, NEW_DIV, 1),
                        (OLD_INFO1, NEW_INFO1, 1), (OLD_INFO2, NEW_INFO2, 1)):
        if body.count(old) != n:
            sys.exit(f"patch_gridpack: expected {n} match(es) of\n{old}\nfound {body.count(old)}; MG5 version changed?")
        body = body.replace(old, new)
    return patch_cap(t[:start] + body + t[end:])[0], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gridpack")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    src = os.path.abspath(args.gridpack)
    out = os.path.abspath(args.out or args.gridpack)
    tmp = tempfile.mkdtemp(prefix="patch_gridpack_")
    try:
        subprocess.check_call(["tar", "xzf", src], cwd=tmp)
        path = os.path.join(tmp, TARGET)
        t, changed = patch_text(open(path).read())
        if not changed:
            print(f"{src}: already patched")
            if out != src:
                shutil.copy(src, out)
            return
        open(path, "w").write(t)
        new = out + ".tmp"
        subprocess.check_call(["tar", "czf", new] + sorted(os.listdir(tmp)), cwd=tmp)
        os.replace(new, out)
        print(f"patched {TARGET} -> {out}")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
