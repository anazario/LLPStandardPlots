#!/usr/bin/env python3
"""
fit_plots.py – produce pre/postfit comparison plots from a Combine
FitDiagnostics output for both compressed and uncompressed analyses.

Auto-detects fit type from the config (override with --mode if needed).

Usage examples:
  # Compressed (auto-detected, 12-bin shape_transfer):
  python fit_plots.py \\
      --fit-result root/fits/compressed/fitDiagnostics.PhoSVHadronicCompressedValidation.root \\
      --fit-config root/fits/compressed/SV_ValidationRegions_Compressed_FitConfig.yaml \\
      --output plots/compressed --lumi 12 --format pdf

  # Uncompressed (auto-detected, shape_transfer + ABCD):
  python fit_plots.py \\
      --fit-result root/fits/uncompressed/fitDiagnostics_PhoDelayedPromptSVHad_ValFits.root \\
      --fit-config root/fits/uncompressed/PhoSV_ValidationRegions_NonCompressed_FitConfig.yaml \\
      --output plots/uncompressed --lumi 12 --format pdf

  # Overlay the prefit signal (total_signal, r=1) of one or more FitDiagnostics
  # files, e.g. FullSim vs corrected FastSim for the same mass/ctau point:
  python fit_plots.py \\
      --fit-result runs/FullSim/results/fitdiag/.../gogoGZ_..._fitDiagnosticsTest.root \\
      --fit-config FitConfig.yaml --output plots/sigcmp --lumi 259.3 \\
      --signal FullSim=runs/FullSim/results/fitdiag/.../gogoGZ_..._fitDiagnosticsTest.root \\
      --signal "FastSim corr.=runs/FastCorr/results/fitdiag/.../gogoGZ_..._fitDiagnosticsTest.root"

  # Combined Run 2 + Run 3 fit -> header reads "(13 + 13.6 TeV)":
  python fit_plots.py --fit-result ... --fit-config ... --lumi 259.3 --energy 13+13.6

  # Luminosity and energy from the data years (replaces --lumi/--energy); both runs ->
  # header reads "138 fb^{-1} (13 TeV) + 307 fb^{-1} (13.6 TeV)":
  python fit_plots.py --fit-result ... --fit-config ... --years all     # or run2, run3, 16,17,18,22
"""

import argparse
import os
from src.fit_plotter import FitPlotter


def parse_args():
    p = argparse.ArgumentParser(
        description="Plot pre/postfit yields from FitDiagnostics (compressed + uncompressed)"
    )
    p.add_argument("--fit-result", required=True,
                   help="Path to fitDiagnostics ROOT file")
    p.add_argument("--fit-config", required=True,
                   help="Path to fit config YAML")
    p.add_argument("--output", default="fit",
                   help="Output path prefix, e.g. 'plots/myfit' (default: fit)")
    p.add_argument("--format", choices=["pdf", "png", "eps", "root"], default="pdf",
                   help="Output format (default: pdf)")
    p.add_argument("--lumi",   type=float, default=136.0,
                   help="Integrated luminosity in fb^-1 (default: 136)")
    p.add_argument("--energy", default="13",
                   help="Centre-of-mass energy in TeV (default: 13). Combine runs with '+', "
                        "e.g. --energy 13+13.6 for Run 2 + Run 3 -> '(13 + 13.6 TeV)'")
    p.add_argument("--years", default=None,
                   help="data years the fit used (run2, run3, all, or 16,17,18,22,...): sets the luminosity "
                        "and energy from them, replacing --lumi/--energy; with both runs the header shows "
                        "each run, e.g. '138 fb^{-1} (13 TeV) + 307 fb^{-1} (13.6 TeV)'")
    p.add_argument("--data-label", default="Data",
                   help="legend entry of the observation (default: Data), e.g. 'Data (CR) / Asimov (SR)' "
                        "for a data-driven asimov fit, whose SR observation is the background prediction")
    p.add_argument("--mode", choices=["compressed", "uncompressed"], default=None,
                   help="Override auto-detected fit mode")
    p.add_argument("--label-scheme", choices=["auto", "legacy", "compressed-final", "noncompressed-final"],
                   default="auto",
                   help="Axis/category label scheme (default: auto, current behavior)")
    p.add_argument("--sr-color", action="store_true", default=False,
                   help="Highlight predicted SR bin in orange on ABCD plots")
    p.add_argument("--data-mc", action="store_true", default=False,
                   help="Draw stacked per-process Data/MC plots instead of total-background plots")
    p.add_argument("--signal", action="append", default=[], metavar="LABEL=FILE",
                   help="Overlay shapes_prefit total_signal from this FitDiagnostics file as a line "
                        "labelled LABEL (repeatable; not drawn with --data-mc)")
    args = p.parse_args()
    signals = []
    for spec in args.signal:
        label, sep, path = spec.partition("=")
        if not sep or not label or not path:
            p.error(f"--signal expects LABEL=FILE, got {spec!r}")
        signals.append((label, path))
    args.signal = signals

    energies = [e.strip() for e in args.energy.split("+") if e.strip()]
    try:
        [float(e) for e in energies]
    except ValueError:
        p.error(f"--energy expects numbers in TeV joined by '+', got {args.energy!r}")
    if not energies:
        p.error("--energy must not be empty")
    args.energy_label = " + ".join(energies) + " TeV"
    args.energy = float(energies[0])
    args.run_lumis = None
    if args.years is not None:
        from collections import OrderedDict
        from src.lumi import LUMI_FB, ERA_GROUPS, RUN_ENERGY, LumiError, parse_years
        try:
            years = parse_years(args.years)
        except LumiError as e:
            p.error(str(e))
        run_lumis = OrderedDict((run, sum(LUMI_FB[y] for y in years if y in ERA_GROUPS[run]))
                                for run in RUN_ENERGY)
        used = [r for r, l in run_lumis.items() if l > 0]
        args.lumi = round(sum(run_lumis.values()))
        args.energy_label = " + ".join(RUN_ENERGY[r] for r in used)
        args.energy = 13.0 if used[0] == "run2" else 13.6
        args.run_lumis = run_lumis
    return args


def main():
    args = parse_args()

    # Create output directory if prefix includes one
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plotter = FitPlotter(luminosity=args.lumi, energy=args.energy,
                         energy_label=args.energy_label, run_lumis=args.run_lumis,
                         data_label=args.data_label)
    plotter.plot_all(
        fit_result_path=args.fit_result,
        fit_config_path=args.fit_config,
        output_prefix=args.output,
        output_format=args.format,
        mode_override=args.mode,
        label_scheme=args.label_scheme,
        show_sr=args.sr_color,
        data_mc=args.data_mc,
        signals=args.signal,
    )


if __name__ == "__main__":
    main()
