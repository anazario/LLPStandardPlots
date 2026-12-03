#!/usr/bin/env python3
import argparse
import sys
import ROOT
from pathlib import Path
try:
    import cmsstyle as CMS  # noqa: F401
except ImportError:
    print("Warning: cmsstyle not available, using built-in fallback style.")
import os
import glob

from src.style import StyleManager, parse_energy
from src.loader import DataLoader
from src.plotter import Plotter1D, Plotter2D, PlotterDataMC
from src.selections import FinalStateResolver, is_blinded_selection
from src.utils import parse_signal_name, parse_background_name

from src.config import AnalysisConfig, AnalysisMode, ModeConfig
from src.lumi import resolve_run_lumis, print_lumi_table, LumiError
from src.input_config import (load_input_config, apply_config_to_args,
                               unique_files_from_groups, assemble_grouped_map)
from src.yields import build_yields, write_yields, default_yields_path

def expand_input_paths(input_paths):
    """
    Expand input paths to handle both individual files and directories with ROOT files.
    
    Args:
        input_paths: List of file paths and/or directory paths
        
    Returns:
        List of ROOT file paths
        
    Raises:
        FileNotFoundError: If a directory contains no ROOT files
    """
    expanded_paths = []
    
    for path_str in input_paths:
        if str(path_str).startswith('root://'):
            # Remote XRootD file (already glob-expanded); Path() would mangle the '//'
            expanded_paths.append(str(path_str))
            continue
        path = Path(path_str)

        if path.is_file():
            # Individual file - add as is
            expanded_paths.append(str(path))
        elif path.is_dir():
            # Directory - search for ROOT files
            try:
                root_files = list(path.glob("*.root"))
                if not root_files:
                    raise FileNotFoundError(f"No ROOT files found in directory: {path}")
                
                # Sort for consistent ordering
                root_files.sort()
                expanded_paths.extend([str(f) for f in root_files])
                print(f"Found {len(root_files)} ROOT files in {path}")
                
            except Exception as e:
                if isinstance(e, FileNotFoundError):
                    raise
                else:
                    raise Exception(f"Error accessing directory {path}: {e}")
        else:
            raise FileNotFoundError(f"Path does not exist: {path}")
    
    return expanded_paths

def prompt_unblind_warning():
    """
    Interactive warning prompt for unblinding data with cursor navigation.
    Returns True if user chooses to continue, False if abort.
    """
    import sys
    import termios
    import tty
    
    print("\n" + "="*80)
    print("⚠️  DATA UNBLINDING WARNING ⚠️")
    print("="*80)
    print("You have requested to bypass data blinding with --unblind.")
    print("This will show data points in ALL regions, including signal regions.")
    print("")
    print("IMPORTANT REMINDERS:")
    print("• Signal regions (SR) should remain blinded until analysis is finalized")
    print("• Custom cuts may contain signal-like selections")
    print("• Unblinding should only be done for:")
    print("  - Final result validation")
    print("  - Control region checks") 
    print("  - Systematic studies with approval")
    print("")
    print("Are you sure you want to proceed with unblinding?")
    print("="*80)
    print("\nUse ↑↓ arrow keys to navigate, Enter to select, Ctrl+C to abort:")
    
    options = ["Continue", "Abort"]
    selected = 1  # Default to "Abort" for safety
    
    def get_char():
        """Get a single character from stdin without pressing enter."""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            ch = sys.stdin.read(1)
            if ch == '\x1b':  # Arrow key sequence
                ch += sys.stdin.read(2)
            return ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    
    def display_menu():
        """Display the menu with current selection highlighted."""
        # Clear current line and redraw all options
        for i, option in enumerate(options):
            print("\033[2K", end="")  # Clear current line
            if i == selected:
                print(f"  → {option} ←")
            else:
                print(f"    {option}")
        # Move cursor back up to start of options
        print(f"\033[{len(options)}A", end="", flush=True)
    
    try:
        display_menu()
        
        while True:
            char = get_char()
            
            if char == '\r' or char == '\n':  # Enter key
                # Clear the menu and move cursor down
                for i in range(len(options)):
                    print("\033[2K")  # Clear line
                    if i < len(options) - 1:
                        print("\033[1B", end="")  # Move down
                print()
                
                if selected == 0:
                    print("⚠️  Proceeding with data unblinding...")
                    return True
                else:
                    print("✓ Aborting. Data will remain blinded.")
                    return False
                    
            elif char == '\x1b[A':  # Up arrow
                selected = max(0, selected - 1)
                display_menu()
                
            elif char == '\x1b[B':  # Down arrow
                selected = min(len(options) - 1, selected + 1)
                display_menu()
                
            elif char == '\x03':  # Ctrl+C
                raise KeyboardInterrupt
                
    except (KeyboardInterrupt, EOFError):
        print("\n\n✓ Interrupted. Aborting unblinding.")
        return False

def _write_hists_from_pad(pad):
    """Recursively write all TH1-derived histograms found in a pad to the current ROOT directory."""
    for prim in pad.GetListOfPrimitives():
        if prim.InheritsFrom("TPad"):
            _write_hists_from_pad(prim)
        elif prim.InheritsFrom("TH1"):
            prim.Write()


def _write_palette_setup(f_out):
    """
    Write a TMacro named 'setup' to the ROOT file that restores the kViridis
    color palette when sourced.  Without this, TPaletteAxis objects in saved
    2D canvases crash on open in a fresh ROOT session because the palette
    TColor indices no longer exist.

    Usage after opening the file:
        root [0] f->Get("setup")->Exec()   // restores palette
        root [1] f->Get("my_canvas")->Draw()
    """
    macro = ROOT.TMacro("setup")
    macro.AddLine("gStyle->SetPalette(kViridis);")
    f_out.cd()
    macro.Write()


def name_palettes(pad):
    """
    Set the name of every TPaletteAxis in a pad (recursively) to 'palette'.

    ROOT >= 6.26 writes the 2D colour palette with an empty stored name; ROOT
    <= 6.24 only recognises it by the name 'palette'. Opened in 6.24, an unnamed
    palette is painted with no histogram attached and crashes ROOT (black
    canvas, segfault in THistPainter::PaintFunction).

    The name is set unconditionally: in 6.26 GetName() already reports
    'palette' while the stored name is empty, so checking it first skips the
    very palettes that need fixing. Returns the number of palettes named.
    """
    named = 0
    for prim in pad.GetListOfPrimitives():
        if prim.InheritsFrom("TPad"):
            named += name_palettes(prim)
        elif prim.InheritsFrom("TH1"):
            for func in prim.GetListOfFunctions():
                if func.InheritsFrom("TPaletteAxis"):
                    func.SetName("palette")
                    named += 1
    return named


def save_canvas(canvas, output_format, f_out=None, output_dir=None, subdir_path="", canvas_name=None, save_hists=False):
    """
    Save canvas in the specified format.
    For ROOT: writes to ROOT file in current directory
    For PDF/PNG: saves to output_dir with subdir_path structure
    If save_hists=True (ROOT format only), also writes each histogram as a
    standalone object alongside the canvas.
    """
    if canvas is None:
        return

    if output_format == 'root':
        if f_out is not None:
            name_palettes(canvas)
            canvas.Write()
            if save_hists:
                _write_hists_from_pad(canvas)
    else:
        # Create subdirectory structure for PDF/PNG
        save_dir = Path(output_dir) / subdir_path if subdir_path else Path(output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Use canvas name or generate one
        if canvas_name is None:
            canvas_name = canvas.GetName()

        # Save in the specified format
        save_path = save_dir / f"{canvas_name}.{output_format}"
        canvas.SaveAs(str(save_path))

_save_canvas_impl = save_canvas  # module-level alias used by the wrapper inside main()


def binning_1d_for(args):
    """(nbins, xmin, xmax) for a 1D plot: the YAML binning_1d override, else the variable's own."""
    overrides = getattr(args, 'binning_1d', None) or {}
    return lambda var_key, conf: overrides.get(var_key, (conf['bins'], *conf['range']))


def is_event_flag(flag_string):
    """Check if the string is a predefined event flag (starts with 'pass') or a custom cut."""
    return flag_string.startswith('pass')

def _is_sv_region(flag):
    """Return True for any SV-based selection flag (hadronic, leptonic or inclusive)."""
    return "NHad" in flag or "NLep" in flag or ("NSV" in flag and "NSVEq0" not in flag)

def _merge_qcd_gjets(bg_data, combine_fn):
    """Merge GJets entries into QCD for SV region plots.

    Both processes appear together under the QCD label/color in the legend.
    Only merges when both QCD and GJets entries are present.
    """
    qcd_keys, gjets_keys, other = [], [], {}
    for key, data in bg_data.items():
        parsed = parse_background_name(key)
        if parsed == "QCD multijets":
            qcd_keys.append(key)
        elif "gamma" in parsed:
            gjets_keys.append(key)
        else:
            other[key] = data

    if not qcd_keys or not gjets_keys:
        return bg_data  # Nothing to merge if either is absent

    to_merge = {k: bg_data[k] for k in qcd_keys + gjets_keys}
    merged = combine_fn(to_merge)
    if merged is None:
        return bg_data

    # Keep the first QCD key so downstream name/color lookup stays correct
    result = {qcd_keys[0]: merged}
    result.update(other)
    return result

def _plan_data_regions(event_flags, custom_cuts, custom_blind_cuts, custom_isr_pt_cuts,
                       data_flag, flag_crs, flag_isr_pt_cuts):
    """
    Decide which event flags / custom cuts to load from data, in loader order.

    The loader names custom regions by position (CustomRegion1..N), so the order is:
    unblinded custom flag cuts, then the global data_flag, then the per-flag CRs
    (deduplicated on (cr, isr_pt_cut)). Appending the per-flag CRs last keeps the
    CustomRegion numbers of everything that existed before them unchanged.

    Returns (data_event_flags, data_custom_cuts, data_custom_isr_pt_cuts,
             data_flag_key, flag_cr_keys) where flag_cr_keys maps
    (cr, isr_pt_cut) -> ('event', flag) | ('custom', 'CustomRegionN').
    """
    data_event_flags = list(event_flags)
    data_custom_cuts = [c for c, b in zip(custom_cuts, custom_blind_cuts) if not b]
    data_custom_isr_pt_cuts = [t for t, b in zip(custom_isr_pt_cuts, custom_blind_cuts) if not b]
    data_flag_key = None
    if data_flag:
        if is_event_flag(data_flag):
            if data_flag not in data_event_flags:
                data_event_flags.append(data_flag)
            data_flag_key = data_flag                                  # key in data_flat_map
        else:
            data_custom_cuts.append(data_flag)
            data_custom_isr_pt_cuts.append(None)
            data_flag_key = f'CustomRegion{len(data_custom_cuts)}'      # key in custom_data_flat_map
    flag_cr_keys = {}
    for cr, pt_cut in zip(flag_crs, flag_isr_pt_cuts):
        if cr is None or (cr, pt_cut) in flag_cr_keys:
            continue
        if is_event_flag(cr):
            if cr not in data_event_flags:
                data_event_flags.append(cr)
            flag_cr_keys[(cr, pt_cut)] = ('event', cr)
        else:
            data_custom_cuts.append(cr)
            data_custom_isr_pt_cuts.append(pt_cut)
            flag_cr_keys[(cr, pt_cut)] = ('custom', f'CustomRegion{len(data_custom_cuts)}')
    return data_event_flags, data_custom_cuts, data_custom_isr_pt_cuts, data_flag_key, flag_cr_keys

def _per_flag_settings(args):
    """(crs, cr_labels, isr_pt_cuts, region_names, vars), each parallel to args.flags;
    None = use the global setting (region name: the default CustomRegionN)."""
    n = len(args.flags)
    out = []
    for attr in ('flag_crs', 'flag_cr_labels', 'flag_isr_pt_cuts', 'region_names', 'flag_vars'):
        vals = getattr(args, attr, None)
        if vals is None:
            vals = [None] * n
        elif len(vals) != n:
            # --flags on the CLI replaced the YAML flags these settings belong to
            print(f"Warning: ignoring per-flag YAML settings ({attr}): "
                  f"{len(vals)} entries for {n} flags")
            vals = [None] * n
        out.append(list(vals))
    return tuple(out)

def _datamc_vars(analysis_mode, region_type, data_source, flag):
    """Variables of the data/MC comparison plots of one region (also the yields-file variables)."""
    # Event-level variables differ by analysis mode
    if analysis_mode == AnalysisMode.COMPRESSED:
        datamc_vars = ['rjrIsr_RIsr', 'rjrIsr_PtIsr']
    else:
        datamc_vars = ['rjr_Ms', 'rjr_Rs', 'selCMet']

    if region_type == 'sv':
        hadSV_vars = ['HadronicSV_mass', 'HadronicSV_dxy', 'HadronicSV_dxySig',
                      'HadronicSV_pOverE', 'HadronicSV_decayAngle', 'HadronicSV_cosTheta',
                      'HadronicSV_nTracks']
        lepSV_vars = ['LeptonicSV_mass', 'LeptonicSV_dxy', 'LeptonicSV_dxySig',
                      'LeptonicSV_pOverE', 'LeptonicSV_decayAngle', 'LeptonicSV_cosTheta']
        # For event flags, only include the relevant SV flavor(s)
        if data_source == 'event_flag':
            if "NHad" in flag and "NLep" not in flag:
                datamc_vars.extend(hadSV_vars)
            elif "NLep" in flag and "NHad" not in flag:
                datamc_vars.extend(lepSV_vars)
            else:
                datamc_vars.extend(hadSV_vars + lepSV_vars)
        else:
            datamc_vars.extend(hadSV_vars + lepSV_vars)
    elif region_type == 'inclusive-sv':
        datamc_vars.extend([
            'InclusiveSV_mass', 'InclusiveSV_dxy', 'InclusiveSV_dxySig',
            'InclusiveSV_pOverE', 'InclusiveSV_decayAngle', 'InclusiveSV_cosTheta'
        ])
    elif region_type == 'pho':
        # mc_only variables (Gen-level) excluded — not present in data files
        datamc_vars.append('nBaseLinePhotons')
        datamc_vars.extend(v for v, c in AnalysisConfig.VARIABLES.items()
                           if v.startswith('baseLinePhoton_') and not c.get('mc_only', False))
    return datamc_vars

def parse_arguments():
    parser = argparse.ArgumentParser(description='Standard Plots CLI')
    
    # Input Files
    parser.add_argument('--signal', nargs='+', default=[], help='Signal ROOT files or directories containing ROOT files')
    parser.add_argument('--background', nargs='+', default=[], help='Background ROOT files or directories containing ROOT files')
    parser.add_argument('--data', nargs='*', help='Data ROOT files or directories containing ROOT files (for data/MC comparison plots)')
    parser.add_argument('--output', default='standard_plots.root', help='Output ROOT file')
    parser.add_argument('--tree', default='kuSkimTree', help='Tree name')
    
    # Selections
    parser.add_argument('--flags', nargs='+', default=[
        'passNHadGe1SelectionHighDxySigSR',
        'passNLepGe1SelectionHighDxySigSR'
    ], help='List of Final State Flags or custom cut strings to process')
    
    # Plot Types
    parser.add_argument('--plots', nargs='+', choices=['1d', '2d', 'ratio', 'unrolled', 'cr_sig', 'all'], default=['all'],
                       help='Types of plots to generate')
    
    # 1D Options
    parser.add_argument('--vars', nargs='+', default=None,
                       help='Variables to plot in 1D mode (must be defined in src/config.py). Defaults based on analysis type.')
    parser.add_argument('--normalize', action='store_true', help='Normalize 1D plots to area 1')

    # Analysis Options
    parser.add_argument('--analysis-type', choices=['uncompressed', 'compressed'],
                       default='uncompressed',
                       help='Analysis type: uncompressed (default) or compressed')
    parser.add_argument('--isr-pt-cut', type=float, default=None,
                       help='PtISR baseline cut in GeV, PtISR > cut with the N-1 treatment (compressed mode only). '
                            'Default: AnalysisConfig.ISR_PT_CUT (300).')
    parser.add_argument('--met-cut', type=float, default=None,
                       help='Override the baseline selCMet cut in GeV (default: 150).')
    parser.add_argument('--workers', type=int, default=1,
                       help='Number of parallel worker processes for file loading (default: 1)')
    parser.add_argument('--verbose', action='store_true', default=False,
                       help='Print per-file loading details (entries, cuts, RSS)')
    parser.add_argument('--lumi', type=float, default=None,
                       help='One global integrated luminosity in fb^-1 for all MC. Without it, each MC file is '
                            'scaled by the luminosity of its run (see --years); default 400 if no years are known.')
    parser.add_argument('--years', default=None,
                       help='Data years setting the per-run MC luminosities: run2, run3, all, or a comma list '
                            'like 16,17,18,22 (default: the years of the data files)')
    parser.add_argument('--energy', type=str, default=13.6,
                        help="Centre-of-mass energy in TeV (default: 13.6). Join runs with '+', "
                             "e.g. 13+13.6 for Run 2 + Run 3 -> header '(13 + 13.6 TeV)'")
    parser.add_argument('--unblind', action='store_true', help='Bypass data blinding (shows data in all regions including signal regions)')
    parser.add_argument('--data-flag', default=None,
                       help='Flag used to load data files for CR-vs-SR overlay plots '
                            '(e.g. passNPhoEq1SelectionPromptMedIsoCR). '
                            'Data is loaded with this flag independently of --flags.')
    parser.add_argument('--data-flag-label', default=None,
                       help='Legend/region label for the --data-flag CR (default: formatted flag name or raw cut)')
    parser.add_argument('--labels', nargs='+', default=None,
                       help='Custom labels for custom cut regions (1:1 with non-event-flag entries in --flags)')
    
    
    # Input config
    parser.add_argument('--input-config', default=None, metavar='FILE',
                       help='YAML config file specifying input files and optional run parameters')
    parser.add_argument('--base-dir', default=None, metavar='DIR',
                       help="Override the config's base_dir for relative file entries "
                            "(local path or root://host//path)")
    parser.add_argument('--local-eos', action='store_true', default=False,
                       help='Read /eos/... files through the local FUSE mount instead of '
                            'converting them to XRootD (the default)')

    # Output Format Options
    parser.add_argument('--format', choices=['root', 'pdf', 'png', 'eps'], default='root',
                       help='Output format: root (default), pdf, png, or eps')
    parser.add_argument('--save-hists', action='store_true', default=False,
                       help='(ROOT format only) Also write individual histogram objects alongside canvases')
    parser.add_argument('--yields', nargs='?', const=True, default=None, metavar='FILE',
                       help='Also write the per-process x era yields file for replot_yields.py / fit_sfs.py '
                            '(default name: <output>_yields.root)')
    parser.add_argument('--no-merge-qcd-gjets', action='store_true', default=False,
                       help='Disable automatic QCD+GJets merging in SV regions (merging is on by default for SV flags)')

    return parser.parse_args()

def main():
    args = parse_arguments()

    # Load YAML input config if provided
    bg_groups = None
    data_groups = None
    signal_groups = None
    if args.input_config:
        config = load_input_config(args.input_config, base_dir=args.base_dir,
                                   xrootd=not args.local_eos)
        apply_config_to_args(args, config['overrides'])
        if not args.signal:
            args.signal = config['signal_files']
            signal_groups = config['signal_groups']
        if not args.background:
            bg_groups = config['bg_groups']
        if not args.data:
            data_groups = config['data_groups']

    if not args.signal and not args.input_config:
        print("Error: --signal is required when not using --input-config.")
        sys.exit(1)

    # Get mode configuration
    analysis_mode = args.analysis_type
    mode_config = ModeConfig.get(analysis_mode)

    # Set default variables based on mode if not specified
    if args.vars is None:
        args.vars = mode_config['default_vars']
    binning_1d = binning_1d_for(args)

    # Handle ISR pT cut - only relevant in compressed mode
    isr_pt_cut = None
    if analysis_mode == AnalysisMode.COMPRESSED:
        if args.isr_pt_cut is not None:
            isr_pt_cut = args.isr_pt_cut
        else:
            isr_pt_cut = mode_config['isr_pt_cut_default']
    elif args.isr_pt_cut is not None:
        print(f"Warning: --isr-pt-cut is ignored in uncompressed mode")

    # Per-flag data CR / PtISR threshold from the YAML 'flags' entries (parallel to args.flags).
    # Absent keys -> [None, ...] -> every flag uses the global data_flag / isr_pt_cut.
    flag_crs, flag_cr_labels, flag_isr_pt_cuts, region_names, flag_vars = _per_flag_settings(args)
    if any(c is not None for c in flag_isr_pt_cuts) and analysis_mode != AnalysisMode.COMPRESSED:
        print("Error: per-flag 'isr_pt_cut' is only supported in compressed mode")
        sys.exit(1)

    # Check for unsupported plot types in compressed mode
    if analysis_mode == AnalysisMode.COMPRESSED:
        if 'unrolled' in args.plots:
            print(f"Note: Unrolled plots are not yet implemented for compressed mode and will be skipped.")
            args.plots = [p for p in args.plots if p != 'unrolled']

    # Expand input paths to handle directories
    try:
        signal_files = expand_input_paths(args.signal)
        if signal_groups is None:
            signal_groups = [{'name': None, 'files': signal_files, 'combine': False, 'scale': 1.0}]
        if bg_groups is None:
            bg_groups = [{'name': None, 'files': expand_input_paths(args.background) if args.background else [], 'combine': False}]
        if data_groups is None:
            data_groups = [{'name': None, 'files': expand_input_paths(args.data) if args.data else [], 'combine': False}]
    except (FileNotFoundError, Exception) as e:
        print(f"Error: {e}")
        sys.exit(1)

    all_bg_files = unique_files_from_groups(bg_groups)
    all_data_files = unique_files_from_groups(data_groups)

    # Handle unblinding warning if requested
    if args.unblind and all_data_files:
        if not prompt_unblind_warning():
            print("Exiting...")
            return

    # Handle output format and smart file naming
    # Normalize to list (CLI gives a string; YAML may give a list)
    if isinstance(args.format, str):
        args.format = [args.format]
    output_formats = args.format
    output_path = args.output

    use_root_file = 'root' in output_formats
    non_root_formats = [f for f in output_formats if f != 'root']

    # Root output path
    if use_root_file:
        root_output_path = output_path if output_path.endswith('.root') else f"{output_path}.root"
    else:
        root_output_path = None

    # Directory for non-root formats (pdf, png, eps)
    if non_root_formats:
        output_dir = output_path[:-5] if output_path.endswith('.root') else output_path
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    else:
        output_dir = None

    # Keep a single string alias used in a few legacy print statements
    output_format = output_formats[0]

    if args.met_cut is not None:
        AnalysisConfig.MET_CUT = args.met_cut

    # Luminosity: one global value (--lumi), or per-run values from the data years
    lumi_info = None
    if args.lumi is not None and args.years is not None:
        print("Error: give either lumi (one global luminosity) or years (per-run luminosities), not both.")
        sys.exit(1)
    if args.lumi is None:
        try:
            lumi_info = resolve_run_lumis(args.years, signal_groups, bg_groups, data_groups)
        except LumiError as e:
            print(f"Error: {e}")
            sys.exit(1)
        if lumi_info is None:
            args.lumi = 400.0

    # Setup
    try:
        args.energy, energy_label = parse_energy(args.energy)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    if lumi_info:
        print_lumi_table(lumi_info)
        args.lumi = lumi_info['total']
        style = StyleManager(luminosity=round(lumi_info['total']), energy=args.energy,
                             energy_label=lumi_info['energy_label'],
                             run_lumis=lumi_info['run_lumis'])
    else:
        style = StyleManager(luminosity=args.lumi, energy=args.energy, energy_label=energy_label)
    style.set_style()

    loader = DataLoader(args.tree, luminosity=args.lumi,
                       analysis_mode=analysis_mode, isr_pt_cut=isr_pt_cut,
                       n_workers=args.workers, verbose=args.verbose)
    if lumi_info:
        loader.file_luminosities = lumi_info['file_lumis']
    plotter1d = Plotter1D(style)
    plotter2d = Plotter2D(style)
    plotter_datamc = PlotterDataMC(style)
    resolver = FinalStateResolver()
    
    # Load Data
    # Separate event flags from custom cut strings
    event_flags = [flag for flag in args.flags if is_event_flag(flag)]
    custom_cuts = [flag for flag in args.flags if not is_event_flag(flag)]

    # Build per-custom-cut blind list: explicit 'blind: true' from YAML, or any
    # cut whose selection flags define a signal region. Only --unblind overrides.
    blind_cuts_all = getattr(args, 'blind_cuts', None) or [False] * len(args.flags)
    if len(blind_cuts_all) < len(args.flags):
        blind_cuts_all += [False] * (len(args.flags) - len(blind_cuts_all))
    custom_blind_cuts = [not args.unblind and (blind_cuts_all[i] or is_blinded_selection(f))
                         for i, f in enumerate(args.flags) if not is_event_flag(f)]

    # Map original custom-cut index → data CustomRegion name; None = blinded (never loaded)
    _di = 0
    custom_cut_data_region_map = {}
    for _i, _blind in enumerate(custom_blind_cuts):
        if _blind:
            custom_cut_data_region_map[_i] = None
        else:
            custom_cut_data_region_map[_i] = f"CustomRegion{_di + 1}"
            _di += 1
    
    print(f"Loading data for {len(event_flags)} event flags and {len(custom_cuts)} custom cuts...")
    
    # Load each category once (background files deduplicated across groups)
    # Per-custom-cut PtISR N-1 threshold (None = global isr_pt_cut)
    custom_flag_indices = [i for i, f in enumerate(args.flags) if not is_event_flag(f)]
    custom_isr_pt_cuts = [flag_isr_pt_cuts[i] for i in custom_flag_indices]

    sig_flat_map, custom_sig_flat_map = loader.load_data_unified(
        signal_files, event_flags, custom_cuts, custom_isr_pt_cuts=custom_isr_pt_cuts)
    sig_data_map = assemble_grouped_map(sig_flat_map, signal_groups, loader.combine_data)
    custom_sig_data_map = assemble_grouped_map(custom_sig_flat_map, signal_groups, loader.combine_data)
    bg_flat_map, custom_bg_flat_map = loader.load_data_unified(
        all_bg_files, event_flags, custom_cuts, custom_isr_pt_cuts=custom_isr_pt_cuts)

    # Load data files if provided.
    # --data-flag can be either an event flag ("pass...") or a custom cut string.
    # We fold it into the appropriate list so everything loads in one pass.
    data_flat_map, custom_data_flat_map = {}, {}
    data_flag_is_event = args.data_flag and is_event_flag(args.data_flag)
    data_flag_key = None   # key used to retrieve cr_data_collection later
    flag_cr_keys = {}      # per-flag CRs: (cr, isr_pt_cut) -> ('event', flag) | ('custom', 'CustomRegionN')
    if all_data_files:
        (data_event_flags, data_custom_cuts, data_custom_isr_pt_cuts,
         data_flag_key, flag_cr_keys) = _plan_data_regions(
            event_flags, custom_cuts, custom_blind_cuts, custom_isr_pt_cuts,
            args.data_flag, flag_crs, flag_isr_pt_cuts)
        data_flat_map, custom_data_flat_map = loader.load_data_unified(
            all_data_files, data_event_flags, data_custom_cuts, is_data=True,
            custom_isr_pt_cuts=data_custom_isr_pt_cuts
        )

    # Assemble grouped maps (combines files within each group where combine=True)
    bg_data_map = assemble_grouped_map(bg_flat_map, bg_groups, loader.combine_data)
    custom_bg_data_map = assemble_grouped_map(custom_bg_flat_map, bg_groups, loader.combine_data)
    data_data_map = assemble_grouped_map(data_flat_map, data_groups, loader.combine_data)
    custom_data_data_map = assemble_grouped_map(custom_data_flat_map, data_groups, loader.combine_data)
    
    # Print comprehensive data loading summary
    loader.print_comprehensive_summary()
    
    # Output File (only when root format requested)
    if use_root_file:
        f_out = ROOT.TFile(root_output_path, "RECREATE")
        _write_palette_setup(f_out)
    else:
        f_out = None

    # Shadow the module-level save_canvas to fan out across all requested formats.
    # Call sites are unchanged — they still pass (canvas, fmt, fout, outdir, ...) but
    # this wrapper ignores those args and uses the closure-captured format list instead.
    def save_canvas(canvas, _fmt, _fout, _outdir, subdir="", cname=None):  # noqa: F811
        if canvas is None:
            return
        for fmt in output_formats:
            _save_canvas_impl(canvas, fmt,
                              f_out if fmt == 'root' else None,
                              output_dir,
                              subdir, cname, save_hists=args.save_hists)

    # Combine both event flags and custom cuts into one processing loop
    all_flags_and_cuts = []
    
    # region_types is parallel to args.flags; default to None for each flag
    all_region_types = getattr(args, 'region_types', None) or [None] * len(args.flags)
    if len(all_region_types) < len(args.flags):
        all_region_types += [None] * (len(args.flags) - len(all_region_types))

    # Add event flags — auto-derive region_type when not explicitly set
    for flag in event_flags:
        flag_idx = args.flags.index(flag) if flag in args.flags else -1
        region_type = all_region_types[flag_idx] if flag_idx >= 0 else None
        if region_type is None:
            if _is_sv_region(flag):
                region_type = 'sv'
            elif 'NPho' in flag:
                region_type = 'pho'
        all_flags_and_cuts.append({
            'name': flag,
            'data_source': 'event_flag',
            'region_type': region_type,
            'sig_data': sig_data_map.get(flag, {}),
            'bg_data': bg_data_map.get(flag, {}),
            'bg_flat': bg_flat_map.get(flag, {}),
            'data_flat': data_flat_map.get(flag, {}),
            'show_region_label': True,
            'blind_data': not args.unblind and is_blinded_selection(flag),
            'cr': flag_crs[flag_idx] if flag_idx >= 0 else None,
            'cr_label': flag_cr_labels[flag_idx] if flag_idx >= 0 else None,
            'cr_isr_pt_cut': None,
            'vars': flag_vars[flag_idx] if flag_idx >= 0 else None,
        })

    # Add custom cuts
    custom_region_types = [all_region_types[i] for i, f in enumerate(args.flags)
                           if not is_event_flag(f)]
    for i, custom_region in enumerate(custom_sig_data_map.keys()):
        original_cut = custom_cuts[i] if i < len(custom_cuts) else "Unknown"
        custom_label = args.labels[i] if args.labels and i < len(args.labels) else None
        # 'name' is the output name (folder, canvas suffix, yields); 'region_key' the loader's
        custom_name = region_names[custom_flag_indices[i]] if i < len(custom_flag_indices) else None
        all_flags_and_cuts.append({
            'name': custom_name or custom_region,
            'region_key': custom_region,
            'data_source': 'custom_cut',
            'region_type': custom_region_types[i] if i < len(custom_region_types) else None,
            'sig_data': custom_sig_data_map.get(custom_region, {}),
            'bg_data': custom_bg_data_map.get(custom_region, {}),
            'bg_flat': custom_bg_flat_map.get(custom_region, {}),
            'data_flat': custom_data_flat_map.get(custom_cut_data_region_map.get(i) or '', {}),
            'show_region_label': False,
            'original_cut': original_cut,
            'custom_label': custom_label,
            'blind_data': custom_blind_cuts[i] if i < len(custom_blind_cuts) else False,
            'cr': flag_crs[custom_flag_indices[i]] if i < len(custom_flag_indices) else None,
            'cr_label': flag_cr_labels[custom_flag_indices[i]] if i < len(custom_flag_indices) else None,
            'cr_isr_pt_cut': flag_isr_pt_cuts[custom_flag_indices[i]] if i < len(custom_flag_indices) else None,
            'vars': flag_vars[custom_flag_indices[i]] if i < len(custom_flag_indices) else None,
        })
    
    # Process all flags and cuts uniformly
    for item in all_flags_and_cuts:
        flag = item['name']
        current_sig_data = item['sig_data'] 
        current_bg_data = item['bg_data']

        region_type = item.get('region_type')

        # Merge QCD and GJets into a single QCD entry for SV regions by default
        if region_type in ('sv', 'inclusive-sv') and not args.no_merge_qcd_gjets:
            current_bg_data = _merge_qcd_gjets(current_bg_data, loader.combine_data)

        show_region_label = item['show_region_label']
        if item['data_source'] == 'custom_cut':
            print(f"\nProcessing {item['data_source']}: {flag} ('{item['original_cut']}')")
        else:
            print(f"\nProcessing {item['data_source']}: {flag}")
        
        # Get corresponding data for this flag/cut
        if item['data_source'] == 'event_flag':
            current_data_data = data_data_map.get(flag, {})
        else:
            # For custom cuts, use the blind-aware region map to look up data
            region_key = item['region_key']
            custom_region_idx = list(custom_sig_data_map.keys()).index(region_key) if region_key in custom_sig_data_map else -1
            data_region_name = custom_cut_data_region_map.get(custom_region_idx)  # None = blinded
            if data_region_name and custom_data_data_map:
                current_data_data = custom_data_data_map.get(data_region_name, {})
            else:
                current_data_data = {}
        
        # Check if we have data for this item (data-only regions are kept)
        has_sig = bool(current_sig_data)
        has_bg = bool(current_bg_data)
        # Blinded data never keeps a region alive (it would only produce an empty folder)
        has_data = (not item['blind_data'] and bool(current_data_data)
                    and bool(loader.combine_data(current_data_data)))

        if not has_sig and not has_bg and not has_data:
            print(f"  Skipping {flag} (No events found)")
            continue
            
        # Create Directory structure
        if show_region_label:
            fs_label_latex = resolver.format_sv_label(flag)
        else:
            fs_label_latex = item.get('custom_label', None)
        # Clean latex for folder name (remove special chars)
        folder_name = flag 
        
        if use_root_file:
            fs_dir = f_out.mkdir(folder_name)
            fs_dir.cd()
        else:
            # For PDF/PNG, we'll pass folder_name as subdir_path to save_canvas
            fs_dir = None
        
        # Data is already assigned above
        current_bg_combined = loader.combine_data(current_bg_data)

        # Retrieve the CR data collection (shared by 2D and cr_sig blocks):
        # the flag's own 'cr' if set, otherwise the global --data-flag
        cr_data_collection = {}
        if item.get('cr') is not None:
            cr_flag = item['cr']
            cr_label_override = item.get('cr_label')
        else:
            cr_flag = args.data_flag
            cr_label_override = args.data_flag_label
        cr_is_event = bool(cr_flag) and is_event_flag(cr_flag)
        if all_data_files and cr_flag:
            if item.get('cr') is not None:
                cr_src, cr_key = flag_cr_keys[(item['cr'], item.get('cr_isr_pt_cut'))]
                cr_map = data_data_map if cr_src == 'event' else custom_data_data_map
                cr_data_collection = cr_map.get(cr_key, {})
            elif data_flag_is_event:
                cr_data_collection = data_data_map.get(data_flag_key, {})
            else:
                cr_data_collection = custom_data_data_map.get(data_flag_key, {})

        # --- Data/MC Comparison Plots (FIRST to avoid palette interference) ---
        if all_data_files and ('ratio' in args.plots or 'all' in args.plots):
            print("  Generating Data/MC Comparison Plots...")
            datamc_subdir = f"{folder_name}/datamc_plots"
            
            if use_root_file:
                datamc_dir = fs_dir.mkdir("datamc_plots")
                datamc_dir.cd()
            
            # Check if we should blind data in signal regions or custom cuts
            if args.unblind:
                blind_data = False  # Override blinding if --unblind flag is set
            else:
                blind_data = item['blind_data']
            
            datamc_vars = _datamc_vars(analysis_mode, region_type, item['data_source'], flag)

            for var_key in datamc_vars:
                conf = AnalysisConfig.VARIABLES.get(var_key)
                if not conf:
                    continue
                
                short_name = conf['name']
                label = conf['label']
                nbins = conf['bins']
                xmin, xmax = conf['range']
                
                # Create data/MC comparison plot
                if current_bg_data:  # At least need MC backgrounds
                    canvas = plotter_datamc.create_data_mc_comparison(
                        current_data_data, current_bg_data, short_name, label, 
                        nbins, xmin, xmax, blind_data=blind_data, 
                        final_state_label=fs_label_latex, suffix=flag
                    )
                    if canvas:
                        save_canvas(canvas, output_format, f_out, output_dir, datamc_subdir)
            
            # Return to parent directory
            if use_root_file:
                fs_dir.cd()
                
            # Generate normalized versions if --normalize is specified
            if args.normalize:
                print("  Generating Normalized Data/MC Comparison Plots...")
                datamc_norm_subdir = f"{folder_name}/datamc_plots_norm"
                
                if use_root_file:
                    datamc_norm_dir = fs_dir.mkdir("datamc_plots_norm")
                    datamc_norm_dir.cd()
                
                for var_key in datamc_vars:
                    conf = AnalysisConfig.VARIABLES.get(var_key)
                    if not conf:
                        continue
                    
                    short_name = conf['name']
                    label = conf['label']
                    nbins = conf['bins']
                    xmin, xmax = conf['range']
                    
                    # Create normalized data/MC comparison plot
                    if current_bg_data:  # At least need MC backgrounds
                        canvas_norm = plotter_datamc.create_data_mc_comparison(
                            current_data_data, current_bg_data, short_name, label, 
                            nbins, xmin, xmax, blind_data=blind_data, 
                            final_state_label=fs_label_latex, suffix=flag, normalized=True
                        )
                        if canvas_norm:
                            save_canvas(canvas_norm, output_format, f_out, output_dir, datamc_norm_subdir)
                
                # Return to parent directory
                if use_root_file:
                    fs_dir.cd()
        
        # --- Unrolled Plots ---
        if ('unrolled' in args.plots or 'all' in args.plots) and current_bg_data:
            print(f"  Generating Unrolled Plots (both merged_rs and merged_ms)...")
            unrolled_subdir = f"{folder_name}/unrolled_plots"
            unrolled_norm_subdir = f"{folder_name}/unrolled_plots_norm"

            # Check blinding
            if args.unblind:
                blind_data = False
            else:
                blind_data = item['blind_data']

            # Create directories once before the loop
            if use_root_file:
                u_dir = fs_dir.mkdir("unrolled_plots")
                if args.normalize:
                    u_norm_dir = fs_dir.mkdir("unrolled_plots_norm")

            # Generate both schemes
            for scheme in ['merged_rs', 'merged_ms']:
                print(f"    Creating {scheme} plots...")

                # 1. Standard Unrolled
                if use_root_file:
                    u_dir.cd()

                canvas = plotter_datamc.create_unrolled_comparison(
                    current_data_data, current_bg_data,
                    scheme=scheme,
                    blind_data=blind_data,
                    final_state_label=fs_label_latex,
                    suffix=f"{flag}_{scheme}",
                    normalized=False
                )
                if canvas:
                    save_canvas(canvas, output_format, f_out, output_dir, unrolled_subdir)

                if use_root_file:
                    fs_dir.cd()

                # 2. Normalized Unrolled (if requested via --normalize)
                if args.normalize:
                    if use_root_file:
                        u_norm_dir.cd()

                    canvas_norm = plotter_datamc.create_unrolled_comparison(
                        current_data_data, current_bg_data,
                        scheme=scheme,
                        blind_data=blind_data,
                        final_state_label=fs_label_latex,
                        suffix=f"{flag}_{scheme}",
                        normalized=True
                    )
                    if canvas_norm:
                        save_canvas(canvas_norm, output_format, f_out, output_dir, unrolled_norm_subdir)

                    if use_root_file:
                        fs_dir.cd()

        # --- 2D Plots ---
        if '2d' in args.plots or 'all' in args.plots:
            print("  Generating 2D Plots...")
            plots_2d_subdir = f"{folder_name}/2D_plots"

            if use_root_file:
                plots_2d_dir = fs_dir.mkdir("2D_plots")
                plots_2d_dir.cd()

            # Get 2D plot configurations from mode config
            plot_2d_configs = mode_config['plot_2d_configs']

            for plot_config in plot_2d_configs:
                x_var = plot_config['x_var']
                y_var = plot_config['y_var']
                suffix = plot_config['suffix']

                # Signal 2D
                for fname, data in current_sig_data.items():
                    sig_name = parse_signal_name(fname)
                    sample_label_x_pos = 0.32  # Original logic for signal
                    canvas, _ = plotter2d.plot_2d(
                        data, f"sig_2d_{Path(fname).stem}_{flag}_{suffix}",
                        sig_name, fs_label_latex,
                        sample_label_x_pos=sample_label_x_pos,
                        x_var=x_var, y_var=y_var
                    )
                    if canvas:
                        save_canvas(canvas, output_format, f_out, output_dir, plots_2d_subdir)

                # Background 2D (Individual)
                for fname, data in current_bg_data.items():
                    bg_name = parse_background_name(fname)
                    # Original logic for individual background
                    sample_label_x_pos = 0.62 if "QCD" in bg_name else 0.69
                    canvas, _ = plotter2d.plot_2d(
                        data, f"bg_2d_{Path(fname).stem}_{flag}_{suffix}",
                        bg_name, fs_label_latex,
                        sample_label_x_pos=sample_label_x_pos,
                        x_var=x_var, y_var=y_var
                    )
                    if canvas:
                        save_canvas(canvas, output_format, f_out, output_dir, plots_2d_subdir)

                # Background 2D (Combined)
                if current_bg_combined:
                    sample_label_x_pos = 0.59  # Original logic for combined background
                    canvas, _ = plotter2d.plot_2d(
                        current_bg_combined, f"bg_2d_total_{flag}_{suffix}",
                        "Total Background", fs_label_latex,
                        sample_label_x_pos=sample_label_x_pos,
                        x_var=x_var, y_var=y_var
                    )
                    if canvas:
                        save_canvas(canvas, output_format, f_out, output_dir, plots_2d_subdir)

                # Data 2D — two independent sources, each producing its own canvas:
                # 1. Current flag (CR only): data loaded under the same flag as signal/bg
                # 2. CR collection (flag's 'cr' or --data-flag; if provided and different from current flag)
                data_2d_cases = []
                if current_data_data and not item['blind_data']:
                    data_2d_cases.append((
                        current_data_data, fs_label_latex,
                        f"data_2d_{flag}_{suffix}"
                    ))
                if cr_data_collection and cr_flag != flag:
                    cr_region_label = cr_label_override or (
                        resolver.format_sv_label(cr_flag)
                        if cr_is_event else f"Region: {cr_flag}")
                    data_2d_cases.append((
                        cr_data_collection, cr_region_label,
                        f"data_2d_{cr_flag}_{suffix}"
                    ))
                for data_coll, region_label, canvas_name in data_2d_cases:
                    combined = loader.combine_data(data_coll)
                    if combined:
                        canvas, _ = plotter2d.plot_2d(
                            combined, canvas_name,
                            "Data", region_label,
                            sample_label_x_pos=0.59,
                            x_var=x_var, y_var=y_var, is_data=True
                        )
                        if canvas:
                            save_canvas(canvas, output_format, f_out, output_dir, plots_2d_subdir)

            # Return to parent directory
            if use_root_file:
                fs_dir.cd()
        
        # --- 1D Plots ---
        if '1d' in args.plots or 'all' in args.plots:
            print("  Generating 1D Plots...")
            plots_1d_subdir = f"{folder_name}/1D_plots"
            
            if use_root_file:
                plots_1d_dir = fs_dir.mkdir("1D_plots")
                plots_1d_dir.cd()
            
            for var_key in item.get('vars') or args.vars:
                conf = AnalysisConfig.VARIABLES.get(var_key)
                if not conf:
                    print(f"Warning: Variable {var_key} not defined in config. Skipping.")
                    continue
                
                short_name = conf['name']
                label = conf['label']
                nbins, xmin, xmax = binning_1d(var_key, conf)

                # 1. All Signals
                if current_sig_data:
                    c_sig = plotter1d.plot_collection(current_sig_data, short_name, label, nbins, xmin, xmax, collection_type="Signal", normalized=args.normalize, suffix=flag, final_state_label=fs_label_latex)
                    if c_sig:
                        save_canvas(c_sig, output_format, f_out, output_dir, plots_1d_subdir)
                
                # 2. All Backgrounds
                if current_bg_data:
                    c_bg = plotter1d.plot_collection(current_bg_data, short_name, label, nbins, xmin, xmax, collection_type="Background", normalized=args.normalize, suffix=flag, final_state_label=fs_label_latex)
                    if c_bg:
                        save_canvas(c_bg, output_format, f_out, output_dir, plots_1d_subdir)
                    
                # 3. Signal vs Net Background
                if current_sig_data and current_bg_combined:
                    c_comp, _, _ = plotter1d.plot_signals_vs_net_background(current_sig_data, current_bg_combined, short_name, label, nbins, xmin, xmax, args.normalize, suffix=flag, final_state_label=fs_label_latex)
                    if c_comp:
                        save_canvas(c_comp, output_format, f_out, output_dir, plots_1d_subdir)

                # 4. Data (CR only — skip blinded regions)
                _blind_1d = item['blind_data']
                if current_data_data and not _blind_1d:
                    c_data = plotter1d.plot_collection(current_data_data, short_name, label, nbins, xmin, xmax, collection_type="Data", normalized=args.normalize, suffix=flag, final_state_label=fs_label_latex)
                    if c_data:
                        save_canvas(c_data, output_format, f_out, output_dir, plots_1d_subdir)

            # Return to parent directory
            if use_root_file:
                fs_dir.cd()

        # --- CR Data vs SR Signal Plots ---
        do_cr_sig = ('cr_sig' in args.plots or 'all' in args.plots) and cr_flag and all_data_files
        if do_cr_sig and current_sig_data:
            # cr_data_collection already computed above
            if not cr_data_collection:
                print(f"  Skipping CR-vs-SR plots: no data events passed '{cr_flag}'")
            else:
                print(f"  Generating CR Data vs SR Signal Plots (data flag: {cr_flag})...")
                cr_sig_subdir = f"{folder_name}/cr_vs_sr_plots"
                # Use formatted label for named flags, raw cut string for custom cuts
                cr_label = cr_label_override or (
                    resolver.format_sv_label(cr_flag) if cr_is_event else cr_flag)

                if use_root_file:
                    cr_sig_dir = fs_dir.mkdir("cr_vs_sr_plots")
                    cr_sig_dir.cd()

                for var_key in item.get('vars') or args.vars:
                    conf = AnalysisConfig.VARIABLES.get(var_key)
                    if not conf:
                        continue
                    # Skip MC-only variables — data CR cannot provide them
                    if conf.get('mc_only', False):
                        continue
                    short_name = conf['name']
                    label = conf['label']
                    nbins, xmin, xmax = binning_1d(var_key, conf)

                    fold = bool(getattr(args, 'overflow_last_bin', False))
                    canvas = plotter1d.plot_cr_data_vs_sr_signal(
                        cr_data_collection, current_sig_data,
                        short_name, label, nbins, xmin, xmax,
                        cr_label=cr_label, suffix=flag,
                        final_state_label=fs_label_latex, fold_overflow=fold,
                        legend_header=getattr(args, 'cr_sig_legend_header', None)
                    )
                    if canvas:
                        save_canvas(canvas, output_format, f_out, output_dir, cr_sig_subdir)
                    # Optional log-x companion (YAML binning_1d_log)
                    log_binning = (getattr(args, 'binning_1d_log', None) or {}).get(var_key)
                    if log_binning:
                        lnb, lxmin, lxmax = log_binning
                        canvas = plotter1d.plot_cr_data_vs_sr_signal(
                            cr_data_collection, current_sig_data,
                            short_name, label, lnb, lxmin, lxmax,
                            cr_label=cr_label, suffix=flag,
                            final_state_label=fs_label_latex, log_x=True, fold_overflow=fold,
                            legend_header=getattr(args, 'cr_sig_legend_header', None)
                        )
                        if canvas:
                            save_canvas(canvas, output_format, f_out, output_dir, cr_sig_subdir)

                if use_root_file:
                    fs_dir.cd()


    if use_root_file:
        f_out.Close()
        print(f"\nDone! Plots saved to {root_output_path}")

    sf_fit = getattr(args, 'sf_fit', None)
    if sf_fit is not None and not args.yields:
        args.yields = True  # the fit runs on the yields file
    if args.yields:
        yields_path = default_yields_path(output_path) if args.yields is True else args.yields
        yield_regions = []
        for item in all_flags_and_cuts:
            flag = item['name']
            yield_regions.append({
                'name': flag,
                'label': (resolver.format_sv_label(flag) if item['show_region_label']
                          else item.get('custom_label')),
                'region_type': item.get('region_type'),
                'blind': item['blind_data'],
                'cut': item.get('original_cut', flag),
                'vars': _datamc_vars(analysis_mode, item.get('region_type'), item['data_source'], flag),
                'bg_flat': item['bg_flat'],
                'data_flat': item['data_flat'],
            })
        yield_meta = {
            'config': args.input_config,
            'analysis_type': analysis_mode,
            'energy': args.energy,
            'lumi': args.lumi,
            'run_lumis': dict(lumi_info['run_lumis']) if lumi_info else None,
            'energy_label': lumi_info['energy_label'] if lumi_info else energy_label,
        }
        meta, yield_hists = build_yields(yield_regions, bg_groups,
                                         lumi_info['file_eras'] if lumi_info else None,
                                         AnalysisConfig.VARIABLES, yield_meta)
        write_yields(yields_path, meta, yield_hists)
        print(f"Yields ({len(yield_hists)} region x variable sets, processes: "
              f"{', '.join(meta['processes'])}; eras: {', '.join(meta['eras'])}) saved to {yields_path}")

    if sf_fit is not None:
        # sf_fit: {} (or a bare `sf_fit:`) runs the fit with the defaults
        print("\n=== MC scale-factor fit (sf_fit) ===")
        try:
            import fit_sfs  # needs scipy; imported only when a fit is requested
            opts = fit_sfs.fit_options(sf_fit if isinstance(sf_fit, dict) else None)
            _, sf_path, replot_dir = fit_sfs.config_paths(output_path, args.yields)
            opts.output = opts.output or sf_path
            opts.replot_output = opts.replot_output or replot_dir
            fit_sfs.run_fit_and_replot(yields_path, opts, output_formats)
        except Exception as e:
            # plots and yields are already written; rerun just the fit with fit_sfs.py --config
            if type(e).__name__ not in ('FitError', 'ValueError'):
                import traceback
                traceback.print_exc()
            print(f"SF fit failed: {e}\n  The plots and {yields_path} are saved; fix the sf_fit: block and rerun "
                  f"python fit_sfs.py --config {args.input_config or '<config>'}")
    if output_dir:
        fmts = ", ".join(non_root_formats)
        print(f"Done! Plots saved to {output_dir}/ ({fmts})")

if __name__ == "__main__":
    main()
