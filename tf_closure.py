#!/usr/bin/env python3
"""
tf_closure.py - shape-transfer (TF) closure plots in the validation regions, data only.

For every shape-transfer CR -> SR channel pair of the LLPCombine validation configs (high-dm
and compressed legs), counts the data in the CR and pseudo-SR (VR) bins with the configs' own
cut strings (one RDataFrame event loop) and draws, per leg:
  <output>/<leg>/tf_closure_<CR channel>.*   normalized CR vs VR shapes + VR/CR ratio, chi2 test
  <output>/<leg>/tf_closure_summary.*        the ratio panels of every pair side by side
  <output>/<leg>/cross_category.*            normalized CR shapes of every pair on one grid
  <output>/<leg>/tf_closure_table.txt        counts, shape ratios, anchor-normalized closure
  <output>/tf_closure_canvases.root          every canvas, one directory per leg
  <output>/tf_closure_counts.json            the counts: replot with --counts, no event loop

Usage (cmslpc):
  python tf_closure.py --config config/tf_closure_v55.yaml --workers 8
  # restyle only, from the stored counts:
  python tf_closure.py --config config/tf_closure_v55.yaml --counts tf_closure_v55/tf_closure_counts.json
"""
import argparse
from collections import OrderedDict
from pathlib import Path

import ROOT
import yaml

from src import tf_closure as tc
from src.input_config import _expand_globs
from src.lumi import ERA_GROUPS, LUMI_FB, RUN_ENERGY, parse_years
from src.style import StyleManager, parse_energy


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--config", required=True, help="input YAML (see config/tf_closure_v55.yaml)")
    p.add_argument("--counts", default=None,
                   help="counts JSON of an earlier run: replot without the event loop")
    p.add_argument("--output", default=None, help="output folder (overrides the config)")
    p.add_argument("--format", nargs="+", default=None, help="pdf png eps root (overrides the config)")
    p.add_argument("--workers", type=int, default=1, help="RDataFrame threads")
    p.add_argument("--local-eos", action="store_true",
                   help="read /eos/... through the FUSE mount instead of XRootD")
    return p.parse_args()


def main():
    args = parse_args()
    cfg_path = Path(args.config).resolve()
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    here = Path(__file__).resolve().parent
    base_dirs = (cfg_path.parent, here)

    legs = [tc.load_leg(spec, base_dirs) for spec in cfg['legs']]
    for leg in legs:
        print(f"[{leg.name}] {leg.analysis_config.name} + {leg.fit_config.name}: "
              f"{len(leg.pairs)} shape-transfer pairs")
        for p in leg.pairs:
            print(f"    {p.cr} -> {p.sr} ({len(p.cr_bins)} bins)")
    sel = tc.selections(legs)
    tc.check_blinding(sel)

    output = Path(args.output or cfg.get('output', 'tf_closure'))
    output.mkdir(parents=True, exist_ok=True)
    formats = args.format or cfg.get('format', ['pdf'])
    if isinstance(formats, str):
        formats = [formats]

    if args.counts:
        counts = tc.load_counts(args.counts, sel)
    else:
        files = _expand_globs(cfg['data'], cfg.get('base_dir'), xrootd=not args.local_eos)
        if not files:
            raise SystemExit("no data files matched")
        tc.check_branches(files[0], cfg.get('tree', 'kuSkimTree'), sel)
        counts = tc.count(files, cfg.get('tree', 'kuSkimTree'), sel, args.workers)
        tc.save_counts(output / "tf_closure_counts.json", counts, sel, files)
        print(f"Counts written to {output / 'tf_closure_counts.json'}")

    years = parse_years(cfg.get('years', 'all'))
    run_lumis = OrderedDict((r, sum(LUMI_FB[y] for y in years if y in ERA_GROUPS[r]))
                            for r in RUN_ENERGY)
    energy, energy_label = parse_energy(cfg.get('energy', '13+13.6'))
    style = StyleManager(luminosity=sum(run_lumis.values()), energy=energy,
                         energy_label=energy_label, run_lumis=run_lumis)
    style.set_style()
    ROOT.gStyle.SetOptStat(0)

    drawer = tc.Drawer(style, formats, prelim=cfg.get('prelim', 'Preliminary'),
                       root_file=output / "tf_closure_canvases.root")
    tc.make_plots(legs, counts, drawer, output)
    drawer.close()


if __name__ == "__main__":
    main()
