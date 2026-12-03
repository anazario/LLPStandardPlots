"""Analysis bin grid overlay for the 2D plane plots.

The grid of a region is read from an LLPCombine master analysis config: every entry of its
`bins:` section whose name matches the region's pattern contributes one rectangle, taken from
the bounds its cut strings put on the plane's two variables (e.g. `rjr_Ms[0] >= 2000`).
Edges a bin does not cut on are open (drawn to the frame). Bin edges are drawn as lines and
the part of the plane outside every bin is washed out with a translucent box.
"""
import re
from pathlib import Path

import ROOT
import yaml

from src.config import AnalysisConfig

INF = float('inf')

DEFAULT_STYLE = {
    'line_color': 'kRed',
    'line_width': 3,
    'line_style': 2,          # dashed
    'shade': True,            # wash out the plane outside every bin
    'shade_color': 'kGray',
    'shade_alpha': 0.6,
}


def root_color(spec):
    """'kRed', 'kGray+2', 'kAzure-3' or an int -> ROOT color index."""
    if isinstance(spec, int):
        return spec
    m = re.fullmatch(r'\s*(k\w+)\s*(?:([+-])\s*(\d+))?\s*', str(spec))
    if not m or not hasattr(ROOT, m.group(1)):
        raise ValueError(f"grid: unknown ROOT color '{spec}'")
    off = int(m.group(3) or 0)
    return getattr(ROOT, m.group(1)) + (-off if m.group(2) == '-' else off)


def _flatten(x):
    if isinstance(x, list):
        for y in x:
            yield from _flatten(y)
    elif isinstance(x, str):
        yield x


def cut_bounds(cut, branch):
    """(lo, hi) that a cut string puts on branch (optionally indexed [0]); open if none."""
    lo, hi = -INF, INF
    pat = rf"(?<!\w){re.escape(branch)}(?:\[0\])?\s*(>=|>|<=|<)\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)"
    for op, val in re.findall(pat, cut):
        v = float(val)
        if op.startswith('>'):
            lo = max(lo, v)
        else:
            hi = min(hi, v)
    return lo, hi


def load_master_bins(master_config):
    """{bin name: joined cut string} from an LLPCombine master analysis config."""
    with open(master_config) as f:
        cfg = yaml.safe_load(f)
    return {name: ' && '.join(_flatten(b.get('cuts', [])))
            for name, b in (cfg.get('bins') or {}).items()}


def region_rects(master_bins, pattern, x_var, y_var):
    """Sorted unique (x0, x1, y0, y1) rectangles, in plotted units, of the bins matching pattern."""
    xs = AnalysisConfig.VARIABLES[x_var].get('scale', 1.0)
    ys = AnalysisConfig.VARIABLES[y_var].get('scale', 1.0)
    rects = set()
    for name, cut in master_bins.items():
        if not re.search(pattern, name):
            continue
        (x0, x1), (y0, y1) = cut_bounds(cut, x_var), cut_bounds(cut, y_var)
        rects.add((x0 * xs, x1 * xs, y0 * ys, y1 * ys))
    return sorted(rects)


def draw_grid(canvas, hist, rects, style=None):
    """Draw the bin grid of rects on canvas over hist's frame. The pad owns what it draws."""
    st = dict(DEFAULT_STYLE, **(style or {}))
    if not rects:
        return
    canvas.cd()
    X0, X1 = hist.GetXaxis().GetXmin(), hist.GetXaxis().GetXmax()
    Y0, Y1 = hist.GetYaxis().GetXmin(), hist.GetYaxis().GetXmax()

    def clip(v, a, b):
        return min(max(v, a), b)

    def own(obj):
        ROOT.SetOwnership(obj, False)
        obj.Draw()

    if st['shade']:
        # Split the frame on every bin edge; wash each cell no bin covers.
        xs = sorted({clip(v, X0, X1) for r in rects for v in r[:2]} | {X0, X1})
        ys = sorted({clip(v, Y0, Y1) for r in rects for v in r[2:]} | {Y0, Y1})
        color = root_color(st['shade_color'])
        for xa, xb in zip(xs, xs[1:]):
            for ya, yb in zip(ys, ys[1:]):
                cx, cy = (xa + xb) / 2, (ya + yb) / 2
                if any(r[0] <= cx < r[1] and r[2] <= cy < r[3] for r in rects):
                    continue
                box = ROOT.TBox(xa, ya, xb, yb)
                box.SetFillColorAlpha(color, st['shade_alpha'])
                box.SetFillStyle(1001)
                box.SetLineWidth(0)
                own(box)

    # Bin edges clipped to the frame; edges lying on the frame itself are skipped.
    segs = set()
    for x0, x1, y0, y1 in rects:
        cx0, cx1, cy0, cy1 = clip(x0, X0, X1), clip(x1, X0, X1), clip(y0, Y0, Y1), clip(y1, Y0, Y1)
        if cx0 >= cx1 or cy0 >= cy1:
            continue
        for x in (cx0, cx1):
            if x not in (X0, X1):
                segs.add((x, cy0, x, cy1))
        for y in (cy0, cy1):
            if y not in (Y0, Y1):
                segs.add((cx0, y, cx1, y))
    color = root_color(st['line_color'])
    for s in sorted(segs):
        line = ROOT.TLine(*s)
        line.SetLineColor(color)
        line.SetLineStyle(int(st['line_style']))
        line.SetLineWidth(int(st['line_width']))
        own(line)

    canvas.RedrawAxis()
    canvas.Modified()
    canvas.Update()


def resolve_master_config(candidates, base_dirs=()):
    """First existing path among candidates (str or list); relative ones are tried against
    each of base_dirs and the working directory."""
    if isinstance(candidates, (str, Path)):
        candidates = [candidates]
    tried = []
    for c in candidates:
        p = Path(c).expanduser()
        for q in ([p] if p.is_absolute() else [Path(b) / p for b in base_dirs] + [p]):
            tried.append(str(q))
            if q.is_file():
                return q
    raise FileNotFoundError("grid: master config not found; tried:\n  " + "\n  ".join(tried))


def load_grid_config(input_config_path, master_override=None):
    """Read the `grid:` section and the per-flag `grid:` patterns of an input YAML.

    Returns (master_config_path, {region name: pattern}, style) or None if the YAML has no
    `grid:` section.

        grid:
          master_config: [../LLPCombine/config_master/X.yaml, /abs/path/X.yaml]  # first found
          style: {line_color: kRed, line_width: 3, line_style: 2,
                  shade: true, shade_color: kGray, shade_alpha: 0.6}
        flags:
          - cut: "..."
            name: MixDel_CR
            grid: "^MixDel_"       # regex over the master config's bin names
    """
    with open(input_config_path) as f:
        cfg = yaml.safe_load(f)
    gcfg = cfg.get('grid')
    if gcfg is None and master_override is None:
        return None
    gcfg = gcfg or {}
    here = Path(__file__).resolve().parent.parent
    master = resolve_master_config(master_override or gcfg.get('master_config'),
                                   base_dirs=(Path(input_config_path).resolve().parent, here))
    patterns = {}
    for entry in cfg.get('flags') or []:
        if isinstance(entry, dict) and entry.get('grid') and entry.get('name'):
            patterns[str(entry['name'])] = str(entry['grid'])
    style = dict(DEFAULT_STYLE, **(gcfg.get('style') or {}))
    return master, patterns, style
