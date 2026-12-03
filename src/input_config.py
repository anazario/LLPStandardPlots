"""
YAML input configuration support.

Allows specifying signal/background/data files and run parameters in a
reusable config file instead of (or alongside) CLI arguments.

Schema example
--------------
lumi: 138.0
energy: 13.0
flags: [passNHadGe1SelectionHighDxySigSR]
plots: [1d, 2d, ratio]
format: pdf
output: run2_nhadge1_sr

signal:
  - /eos/.../SMS_*_ct0p1_rjrskim.root        # plain path/glob — scale defaults to 1.0
  - name: SMS ct5
    scale: 10.0                               # optional per-group weight multiplier
    files:
      - /eos/.../SMS_*_ct5_rjrskim.root

background:
  - name: QCD multijets
    files:
      - /eos/.../QCD_R18_*
  - name: EWK combined
    combine: true
    scale: 1.3        # optional per-group weight multiplier (applied to all events)
    files:
      - /eos/.../WJets_R18_*
      - /eos/.../ZJets_R18_*

data:
  - name: Run 2
    combine: true
    files:
      - /eos/.../MET_R16_*
      - /eos/.../MET_R17_*
      - /eos/.../MET_R18_*
  - name: Run 3
    combine: true
    files:
      - /eos/.../JetMET_R22_*
      - /eos/.../JetMET_R23_*

Per-run luminosity (Run 2 + Run 3 MC in one stack entry)
--------------------------------------------------------
Leave `lumi` out and each MC file is scaled by the luminosity of its own run,
summed over the selected data years (table in src/lumi.py):

years: all            # run2, run3, all, or a list like [16, 17, 18, 22]; optional,
                      # default = the years of the data files

background:
  - name: QCD multijets
    files:
      - /eos/.../QCD_HT*_RunIISummer20UL18_*          # era from the file name -> run2
      - /eos/.../QCD-4Jets_HT-*_Run3Summer23BPix_*    # -> run3
      - {path: /eos/.../QCD_other.root, era: run3}    # explicit: run2 | run3 | all

A group-level `era:` applies to all of its files. Signal files that name no run
get the total. Setting `lumi` instead keeps one global luminosity for every file.
"""

import glob as _glob
import os as _os
import re as _re

try:
    import yaml
except ImportError:
    raise ImportError(
        "PyYAML is required for --input-config support. Install it with: pip install pyyaml"
    )


# Parser defaults — used to detect whether a CLI arg is still at its default
# so YAML values can be applied without overriding explicit CLI choices.
_PARSER_DEFAULTS = {
    'lumi': None,
    'years': None,
    'energy': 13.6,
    'format': 'root',
    'output': 'standard_plots.root',
    'tree': 'kuSkimTree',
    'flags': ['passNHadGe1SelectionHighDxySigSR', 'passNLepGe1SelectionHighDxySigSR'],
    'plots': ['all'],
    'analysis_type': 'uncompressed',
    'normalize': False,
    'yields': None,
}


def _is_xrootd(path):
    return str(path).startswith('root://')


# EOS FUSE mount prefix -> (XRootD redirector, path prefix on that server)
_EOS_XROOTD = (
    ('/eos/uscms/', 'root://cmseos.fnal.gov/', '/'),           # FNAL LPC: /eos/uscms/store -> //store
    ('/eos/cms/',   'root://eoscms.cern.ch/',  '/eos/cms/'),   # CERN CMS EOS
    ('/eos/user/',  'root://eosuser.cern.ch/', '/eos/user/'),  # CERN user EOS
)


def eos_to_xrootd(path):
    """Map a known /eos/... FUSE path to its root:// URL; other paths are returned unchanged."""
    path = str(path)
    for mount, server, remote in _EOS_XROOTD:
        if path.startswith(mount):
            return server + remote + path[len(mount):]
    return path


_xrootd_glob_ok = None


def _xrootd_glob_available():
    """True if fsspec-xrootd is importable; warns once and returns False otherwise."""
    global _xrootd_glob_ok
    if _xrootd_glob_ok is None:
        try:
            import fsspec_xrootd  # noqa: F401
            _xrootd_glob_ok = True
        except ImportError:
            _xrootd_glob_ok = False
            print("Warning: fsspec-xrootd not installed; reading /eos/... files through "
                  "the FUSE mount instead of XRootD (same as --local-eos).")
    return _xrootd_glob_ok


def _expand_xrootd_glob(pattern):
    """Expand a root://host//path pattern on the remote server (needs fsspec-xrootd)."""
    import fsspec
    host_end = pattern.index('/', len('root://'))   # end of 'root://host[:port]'
    prefix = pattern[:host_end] + '/'
    fs, _, paths = fsspec.get_fs_token_paths(pattern)
    if not _glob.has_magic(pattern):
        paths = [p for p in paths if fs.exists(p)]
    return [prefix + p if p.startswith('/') else prefix + '/' + p for p in paths]


def _expand_globs(patterns, base_dir=None, xrootd=True):
    """
    Expand a list of path strings / glob patterns (local or root://) to sorted concrete paths.

    With xrootd=True, /eos/... paths on a known instance are read over XRootD
    rather than through the FUSE mount.
    """
    files = []
    for pattern in patterns:
        pattern = str(pattern)
        if base_dir and not _os.path.isabs(pattern) and not _is_xrootd(pattern):
            pattern = _os.path.join(base_dir, pattern)
        if xrootd and eos_to_xrootd(pattern) != pattern and _xrootd_glob_available():
            pattern = eos_to_xrootd(pattern)
        if _is_xrootd(pattern):
            matches = sorted(_expand_xrootd_glob(pattern))
        else:
            matches = sorted(_glob.glob(pattern))
        if not matches:
            print(f"Warning: no files matched pattern '{pattern}'")
        files.extend(matches)
    return files


def _expand_file_entries(raw, base_dir=None, group_era=None, xrootd=True):
    """
    Expand a group's file entries to (files, eras).

    Each entry is a path/glob string or a {path: ..., era: run2|run3|all} dict.
    eras maps the expanded paths that have an explicit era (their own, else the
    group's) to it; files without one get theirs from the file name.
    """
    files, eras = [], {}
    for item in raw:
        if isinstance(item, dict):
            pattern, era = item['path'], item.get('era', group_era)
        else:
            pattern, era = item, group_era
        matches = _expand_globs([pattern], base_dir, xrootd)
        files.extend(matches)
        if era is not None:
            eras.update((f, str(era)) for f in matches)
    return files, eras


def _parse_groups(entries, base_dir=None, xrootd=True):
    """
    Parse a YAML list of file entries into group dicts:
        {name: str|None, files: [str], combine: bool, scale: float, eras: {file: era}}

    Each entry may be:
      - a plain string  → treated as a single path/glob, no name, no combine
      - a dict          → may have 'name', 'files' (str or list), 'combine', 'scale', 'era'
    """
    groups = []
    for entry in entries:
        if isinstance(entry, str):
            groups.append({
                'name': None,
                'files': _expand_globs([entry], base_dir, xrootd),
                'combine': False,
                'scale': 1.0,
                'eras': {},
            })
        elif isinstance(entry, dict):
            raw = entry.get('files', [])
            if isinstance(raw, (str, dict)):
                raw = [raw]
            name = entry.get('name')
            files, eras = _expand_file_entries(raw, base_dir, entry.get('era'), xrootd)
            groups.append({
                'name': name,
                'files': files,
                'combine': entry.get('combine', name is not None),
                'scale': float(entry.get('scale', 1.0)),
                'eras': eras,
            })
    return groups


def _normalize_cut_list(cuts):
    """Return a flat list of non-empty cut strings from a YAML scalar/list."""
    if cuts is None:
        return []
    if isinstance(cuts, str):
        return [cuts] if cuts.strip() else []
    return [str(cut) for cut in cuts if str(cut).strip()]


def _is_event_flag(flag_string):
    return isinstance(flag_string, str) and flag_string.startswith('pass')


_REGION_NAME_RE = _re.compile(r'[A-Za-z0-9_.+-]+')


def region_display_names(flags, region_names=None):
    """Output name of every flag: event flags keep their name, custom cuts get their
    'name' or the default CustomRegionN (N counts custom cuts only, as in the loader)."""
    region_names = region_names or [None] * len(flags)
    out, k = [], 0
    for flag, name in zip(flags, region_names):
        if _is_event_flag(flag):
            out.append(flag)
        else:
            k += 1
            out.append(name if name is not None else f"CustomRegion{k}")
    return out


def _check_region_names(flags, region_names):
    names = region_display_names(flags, region_names)
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"flags: region names must be unique; repeated: {', '.join(dupes)} "
                         f"(a 'name' may not reuse another region's default CustomRegionN)")


def _with_global_cuts(cut_string, global_cuts):
    if not global_cuts or _is_event_flag(cut_string):
        return cut_string
    terms = [cut_string] + global_cuts
    return " & ".join(f"({term})" for term in terms)


def _apply_scale(data_dict, scale):
    """Return a new dict with all weight arrays multiplied by scale."""
    if scale == 1.0:
        return data_dict
    result = {}
    for key, val in data_dict.items():
        if key == 'weights' or key.endswith('_weights'):
            result[key] = val * scale
        else:
            result[key] = val
    return result


def load_input_config(yaml_path, base_dir=None, xrootd=True):
    """
    Parse a YAML input config file.

    Returns a dict with:
      signal_files  -- flat list of expanded signal file paths
      signal_groups -- list of {name, files, combine, scale, eras} dicts for signal
      bg_groups     -- list of {name, files, combine, scale, eras} dicts
      data_groups   -- list of {name, files, combine, scale, eras} dicts
      overrides     -- dict of optional CLI-level overrides (lumi, years, energy, …)

    base_dir overrides the config's base_dir. With xrootd=True (default), files
    under a known /eos/ mount are read via XRootD; False keeps the local paths.
    """
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    if base_dir is None:  # CLI override wins over the config's base_dir
        base_dir = cfg.get('base_dir', None)

    # Signal: supports the same group syntax as background (name, files, scale, combine)
    raw_signal = cfg.get('signal', [])
    if isinstance(raw_signal, str):
        raw_signal = [raw_signal]
    signal_groups = _parse_groups(raw_signal, base_dir, xrootd)
    signal_files = [f for g in signal_groups for f in g['files']]

    bg_groups = _parse_groups(cfg.get('background', []), base_dir, xrootd)
    data_groups = _parse_groups(cfg.get('data', []), base_dir, xrootd)
    global_cuts = _normalize_cut_list(cfg.get('global_cuts', None))

    override_keys = (
        'lumi', 'years', 'energy', 'plots', 'vars', 'output', 'tree', 'analysis_type',
        'isr_pt_cut', 'normalize', 'yields', 'sf_fit', 'data_flag', 'data_flag_label',
        'overflow_last_bin', 'cr_sig_legend_header'
    )
    overrides = {k: cfg[k] for k in override_keys if k in cfg}
    if cfg.get('binning_1d'):
        overrides['binning_1d'] = _parse_binning_1d(cfg['binning_1d'])
    if cfg.get('binning_1d_log'):
        # cr_sig plots: extra log-x version with log-spaced bins (xmin > 0)
        overrides['binning_1d_log'] = _parse_binning_1d(cfg['binning_1d_log'])
        bad = [v for v, (_, lo, _) in overrides['binning_1d_log'].items() if lo <= 0]
        if bad:
            raise ValueError(f"binning_1d_log needs xmin > 0: {', '.join(bad)}")
    if 'sf_fit' in overrides and overrides['sf_fit'] is None:
        overrides['sf_fit'] = {}  # bare `sf_fit:` -> fit with the defaults
    if overrides.get('sf_fit') is False:
        del overrides['sf_fit']

    # format: accept "pdf" or ["pdf", "root"] — always store as list
    if 'format' in cfg:
        raw_fmt = cfg['format']
        overrides['format'] = [raw_fmt] if isinstance(raw_fmt, str) else list(raw_fmt)

    # Parse flags — each entry may be a plain string or
    # {cut: "...", blind: true, region_type: "sv"|"pho", label: "Region: ...",
    #  cr: "...", cr_label: "...", isr_pt_cut: 500}
    #   cr / cr_label: per-flag data CR for the cr_sig plots (and the 2D data CR plot);
    #                  overrides the global data_flag / data_flag_label for this flag.
    #   isr_pt_cut:    per-flag PtISR N-1 threshold (compressed mode, custom cuts only);
    #                  also applied to this flag's cr. Overrides the global isr_pt_cut.
    #   vars:          per-flag list of 1D / cr_sig variables; overrides the global vars.
    #   name:          region name (custom cuts only) used for the output folder, canvas
    #                  suffixes, yields file and sf_fit channels; default CustomRegionN.
    raw_flags = cfg.get('flags', None)
    if raw_flags is not None:
        flag_strings, blind_cuts, region_types, labels = [], [], [], []
        flag_crs, flag_cr_labels, flag_isr_pt_cuts, region_names = [], [], [], []
        flag_vars = []
        for entry in raw_flags:
            if isinstance(entry, str):
                flag = _with_global_cuts(entry, global_cuts)
                label = None
                flag_strings.append(flag)
                blind_cuts.append(False)
                region_types.append(None)
                flag_crs.append(None)
                flag_cr_labels.append(None)
                flag_isr_pt_cuts.append(None)
                region_names.append(None)
                flag_vars.append(None)
            elif isinstance(entry, dict):
                flag = _with_global_cuts(entry['cut'], global_cuts)
                label = entry.get('label', None)
                flag_strings.append(flag)
                blind_cuts.append(bool(entry.get('blind', False)))
                region_types.append(entry.get('region_type', None))
                cr = entry.get('cr', None)
                cr_label = entry.get('cr_label', None)
                pt_cut = entry.get('isr_pt_cut', None)
                if cr_label is not None and cr is None:
                    raise ValueError(f"flags: 'cr_label' needs a 'cr' (flag '{flag}')")
                if pt_cut is not None:
                    if flag.startswith('pass') or (cr is not None and _is_event_flag(cr)):
                        raise ValueError(f"flags: 'isr_pt_cut' is only supported when 'cut' "
                                         f"and 'cr' are custom cuts, not event flags (flag '{flag}')")
                    pt_cut = float(pt_cut)
                # The CR gets the same global_cuts as the flag it is paired with
                flag_crs.append(_with_global_cuts(cr, global_cuts) if cr is not None else None)
                flag_cr_labels.append(cr_label)
                flag_isr_pt_cuts.append(pt_cut)
                name = entry.get('name', None)
                if name is not None:
                    if flag.startswith('pass'):
                        raise ValueError(f"flags: 'name' is only supported for custom cuts, not '{flag}'")
                    name = str(name)
                    if not _REGION_NAME_RE.fullmatch(name):
                        raise ValueError(f"flags: region name '{name}' may only contain letters, "
                                         f"digits and _ . + - (it is used in folder and file names)")
                region_names.append(name)
                fv = entry.get('vars', None)
                if fv is not None:
                    fv = [fv] if isinstance(fv, str) else list(fv)
                    if not fv or not all(isinstance(v, str) for v in fv):
                        raise ValueError(f"flags: 'vars' must be a non-empty list of variable names (flag '{flag}')")
                flag_vars.append(fv)
            else:
                continue
            # main.py indexes labels by custom cut (entries that are not 'pass...' event flags)
            if not flag.startswith('pass'):
                labels.append(label)
            elif label is not None:
                raise ValueError(f"flags: 'label' is only supported for custom cuts, not '{flag}'")
        overrides['flags'] = flag_strings
        overrides['blind_cuts'] = blind_cuts
        overrides['region_types'] = region_types
        if any(l is not None for l in labels):
            overrides['labels'] = labels
        # Only emitted when used, so configs without them produce identical overrides
        if any(c is not None for c in flag_crs):
            overrides['flag_crs'] = flag_crs
            overrides['flag_cr_labels'] = flag_cr_labels
        if any(c is not None for c in flag_isr_pt_cuts):
            overrides['flag_isr_pt_cuts'] = flag_isr_pt_cuts
        if any(v is not None for v in flag_vars):
            overrides['flag_vars'] = flag_vars
        if any(n is not None for n in region_names):
            _check_region_names(flag_strings, region_names)
            overrides['region_names'] = region_names

    return {
        'signal_files': signal_files,
        'signal_groups': signal_groups,
        'bg_groups': bg_groups,
        'data_groups': data_groups,
        'overrides': overrides,
    }


def _parse_binning_1d(raw):
    """binning_1d: {var: [nbins, xmin, xmax]} -> {var: (int, float, float)}. 1D plots only."""
    if not isinstance(raw, dict):
        raise ValueError("binning_1d must map variable -> [nbins, xmin, xmax]")
    out = {}
    for var, spec in raw.items():
        if not isinstance(spec, (list, tuple)) or len(spec) != 3:
            raise ValueError(f"binning_1d.{var}: expected [nbins, xmin, xmax], got {spec!r}")
        nbins, xmin, xmax = int(spec[0]), float(spec[1]), float(spec[2])
        if nbins < 1 or xmin >= xmax:
            raise ValueError(f"binning_1d.{var}: need nbins >= 1 and xmin < xmax, got {spec!r}")
        out[var] = (nbins, xmin, xmax)
    return out


def apply_config_to_args(args, overrides):
    """
    Apply YAML overrides to an argparse Namespace.
    A YAML value is only applied when the corresponding CLI arg is still
    at its parser default (i.e. the user did not explicitly set it).
    """
    for key, yaml_val in overrides.items():
        attr = key.replace('-', '_')
        current = getattr(args, attr, None)
        if current == _PARSER_DEFAULTS.get(key) or current is None:
            setattr(args, attr, yaml_val)


def unique_files_from_groups(groups):
    """Return a deduplicated, order-preserving flat file list from a group list."""
    seen = set()
    files = []
    for g in groups:
        for f in g['files']:
            if f not in seen:
                seen.add(f)
                files.append(f)
    return files


def assemble_grouped_map(flat_map, groups, combine_fn):
    """
    Build a grouped data map from a flat {region: {filepath: data}} map.

    Non-combined groups: entries are kept as-is, keyed by filepath.
    Combined groups:     all files in the group are merged via combine_fn
                         and stored under the group's 'name'.

    Parameters
    ----------
    flat_map   : {region_key: {filepath: data_dict}}
    groups     : list of {name, files, combine} dicts
    combine_fn : callable(dict) -> data_dict  (e.g. loader.combine_data)
    """
    result = {}
    for region, file_data in flat_map.items():
        result[region] = {}
        for group in groups:
            scale = group.get('scale', 1.0)
            if group['combine']:
                subset = {f: file_data[f] for f in group['files'] if f in file_data}
                if subset:
                    merged = combine_fn(subset)
                    if merged:
                        result[region][group['name']] = _apply_scale(merged, scale)
            else:
                for f in group['files']:
                    if f in file_data:
                        result[region][f] = _apply_scale(file_data[f], scale)
    return result
