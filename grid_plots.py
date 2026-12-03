#!/usr/bin/env python3
"""main.py with the analysis bin grid drawn on the 2D plane plots.

Takes every main.py option. The input YAML adds a `grid:` section (master config, style) and a
`grid:` regex per flag selecting that region's bins in the LLPCombine master config; see
src/grid.py. Regions without a `grid:` pattern are plotted as by main.py.

  python grid_plots.py --input-config config/2d_dataCR_grid_compressed_v54.yaml --workers 8
  python grid_plots.py --input-config ... --grid-config /path/to/X_AnalysisConfig.yaml
"""
import argparse
import re
import sys

import main as standard
from src import grid
from src.plotter import Plotter2D


def _install(master, patterns, style):
    master_bins = grid.load_master_bins(master)
    cache = {}
    # Longest name first, so 'MixDel_CR' is not taken for a region 'MixDel_CR2'.
    names = sorted(patterns, key=len, reverse=True)
    for name in names:
        if not any(re.search(patterns[name], b) for b in master_bins):
            raise ValueError(f"grid: pattern '{patterns[name]}' of region '{name}' matches no bin "
                             f"in {master}")
    plot_2d = Plotter2D.plot_2d

    def plot_2d_with_grid(self, data, name, *args, **kwargs):
        canvas, hist = plot_2d(self, data, name, *args, **kwargs)
        if canvas is None:
            return canvas, hist
        x_var, y_var = kwargs.get('x_var', 'rjr_Ms'), kwargs.get('y_var', 'rjr_Rs')
        # Canvas names end in '_<region>_<suffix>' (main.py); the suffix has no region in it.
        region = next((n for n in names if f"_{n}_" in name), None)
        if region is not None:
            key = (region, x_var, y_var)
            if key not in cache:
                cache[key] = grid.region_rects(master_bins, patterns[region], x_var, y_var)
            grid.draw_grid(canvas, hist, cache[key], style)
        return canvas, hist

    Plotter2D.plot_2d = plot_2d_with_grid
    print(f"Grid overlay: {master}")
    for n in sorted(patterns):
        print(f"  {n:<16} {patterns[n]}")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--input-config')
    ap.add_argument('--grid-config', default=None,
                    help='LLPCombine master analysis config (overrides the YAML grid.master_config)')
    known, rest = ap.parse_known_args()
    if known.input_config:
        cfg = grid.load_grid_config(known.input_config, known.grid_config)
        if cfg is None:
            print("Note: the input config has no 'grid:' section; plotting without a grid.")
        else:
            _install(*cfg)
        rest = ['--input-config', known.input_config] + rest
    sys.argv = [sys.argv[0]] + rest
    standard.main()


if __name__ == '__main__':
    main()
