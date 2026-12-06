"""Shape-transfer (TF) closure in the validation regions, data only.

The shape-transfer background estimate predicts each signal-region (SR) kinematic bin as
the control-region (CR) yield of that bin times one normalization taken from the anchor bin.
That is valid if the kinematic shape does not depend on the object-level variable that
separates CR from SR (SV d_xy significance, photon isolation). The LLPCombine validation
configs define, for every shape-transfer channel pair, an unblinded CR and pseudo-SR built the
same way as the real ones; this module counts the data in their bins and compares the shapes.

Inputs, per analysis leg:
  * the validation FitConfig: `shape_transfer_fit.channel_association` gives the CR -> SR
    channel pairs (entries with a fixed transfer factor, e.g. beam halo, are skipped) and
    `shape_transfer_fit.bin_association` their bins, positionally matched;
  * the validation AnalysisConfig: the cut strings of each bin, ANDed as LLPCombine's
    bfi.py does and evaluated verbatim with RDataFrame (as BuildFitInput.cpp does).

Outputs, per leg:
  * one plot per pair: normalized CR and pseudo-SR shapes, and their ratio, with the
    chi2 homogeneity test of the two count histograms (TH1::Chi2Test "UU");
  * a summary plot with the ratio panels of every pair side by side;
  * a cross-category plot: the normalized CR shapes of every pair on one common grid
    (each channel's selection is the part of its bin cuts common to all its bins, i.e. its
    object selection and kinematic preselection without the bin boundaries);
  * a text table with the counts, the shape ratios and the anchor-normalized closure
    (SR_i / CR_i) / (SR_anchor / CR_anchor).
"""
import ctypes
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import ROOT
import yaml

from src.grid import _flatten, cut_bounds, resolve_master_config
from src.selections import is_blinded_selection

INF = float('inf')

# Kinematic variables of each leg: (branch, expression in the cut strings, display scale,
# axis title, label decimals). Uncompressed bins are unrolled as R_S groups of M_S bins.
_VARS = {
    'rjr_Ms':      ('rjr_Ms[0]',   1e-3, 'M_{S} [TeV]', 1),
    'rjr_Rs':      ('rjr_Rs[0]',   1.0,  'R_{S}',       2),
    'rjrIsr_RIsr': ('rjrIsr_RIsr', 1.0,  'R_{ISR}',     2),
}
LEG_VARS = {
    'uncompressed': {'group': 'rjr_Rs', 'inner': 'rjr_Ms'},
    'compressed':   {'group': None,     'inner': 'rjrIsr_RIsr'},
}

# Old cross-category figure (thesis fig. 16): marker / color per category
MARKERS = [20, 22, 47, 21, 23, 33, 34]
COLORS = [ROOT.kBlue + 1, ROOT.kRed - 4, ROOT.kViolet - 4, ROOT.kGreen + 2,
          ROOT.kOrange + 1, ROOT.kAzure + 2, ROOT.kGray + 2]
CR_STYLE = (20, ROOT.kBlack)
SR_STYLE = (21, ROOT.kRed + 1)

_CPP_WORDS = {'ROOT', 'VecOps', 'Any', 'All', 'abs', 'fabs', 'true', 'false', 'and', 'or', 'not'}


def and_cuts(cuts):
    """AND a list of cut strings, each parenthesized (LLPCombine bfi.py Bin.combined)."""
    cuts = list(cuts)
    return " && ".join(f"({c})" for c in cuts) if cuts else "1"


# --------------------------------------------------------------------------- #
# Config                                                                       #
# --------------------------------------------------------------------------- #

@dataclass
class Bin:
    name: str
    cuts: list
    cut: str = ''
    bounds: dict = field(default_factory=dict)   # var -> (lo, hi) in branch units

    def __post_init__(self):
        self.cut = and_cuts(self.cuts)
        self.bounds = {v: cut_bounds(self.cut, v) for v in _VARS}


@dataclass
class Pair:
    cr: str
    sr: str
    cr_bins: list
    sr_bins: list
    label: str
    cr_label: str
    sr_label: str
    summary_label: str = ''

    def __post_init__(self):
        self.summary_label = self.summary_label or self.label

    @property
    def selection_cuts(self):
        """Cuts common to every CR bin: the channel's selection without the bin boundaries."""
        common = [c for c in self.cr_bins[0].cuts if all(c in b.cuts for b in self.cr_bins[1:])]
        return common


@dataclass
class Leg:
    name: str
    analysis_type: str
    pairs: list
    cross_edges: dict          # var -> lower edges (last bin open), branch units; may be empty
    analysis_config: Path
    fit_config: Path

    @property
    def vars(self):
        return LEG_VARS[self.analysis_type]


def _default_labels(cr_channel, cr_bins):
    cut = cr_bins[0].cut
    if 'DxySig' in cut:
        return "low S_{xy} (CR)", "mid S_{xy} (VR)"
    if 'MedIso' in cut:
        return "medium iso (CR)", "tight iso (VR)"
    return "CR", "VR"


def load_leg(spec, base_dirs):
    """One leg of the input config -> Leg (pairs read from the LLPCombine validation configs)."""
    analysis_type = spec.get('analysis_type', 'uncompressed')
    if analysis_type not in LEG_VARS:
        raise ValueError(f"leg {spec.get('name')}: analysis_type must be one of {list(LEG_VARS)}")
    acfg_path = resolve_master_config(spec['analysis_config'], base_dirs)
    fcfg_path = resolve_master_config(spec['fit_config'], base_dirs)
    with open(acfg_path) as f:
        acfg = yaml.safe_load(f)
    with open(fcfg_path) as f:
        fcfg = yaml.safe_load(f)

    st = fcfg.get('shape_transfer_fit') or {}
    bin_ass, ch_ass = st.get('bin_association') or {}, st.get('channel_association') or {}
    abins = acfg.get('bins') or {}
    chan_opts = spec.get('channels') or {}

    def bins_of(channel):
        if channel not in bin_ass:
            raise KeyError(f"{fcfg_path.name}: channel '{channel}' has no bin_association")
        out = []
        for b in bin_ass[channel]:
            if b not in abins:
                raise KeyError(f"{acfg_path.name}: bin '{b}' (channel {channel}) not in bins:")
            out.append(Bin(b, list(_flatten(abins[b].get('cuts', [])))))
        return out

    pairs = []
    for cr, srs in ch_ass.items():
        if not isinstance(srs, list):
            print(f"  [{spec['name']}] skipping {cr} -> {list(srs)}: fixed transfer factor, "
                  f"not a shape transfer")
            continue
        for sr in srs:
            cr_bins, sr_bins = bins_of(cr), bins_of(sr)
            if len(cr_bins) != len(sr_bins):
                raise ValueError(f"{cr} -> {sr}: {len(cr_bins)} CR bins but {len(sr_bins)} SR bins")
            for a, b in zip(cr_bins, sr_bins):
                if a.bounds != b.bounds:
                    raise ValueError(f"{cr} -> {sr}: bins {a.name} and {b.name} differ in "
                                     f"kinematic bounds {a.bounds} vs {b.bounds}")
            opts = chan_opts.get(cr) or {}
            d_cr, d_sr = _default_labels(cr, cr_bins)
            pairs.append(Pair(cr, sr, cr_bins, sr_bins, label=opts.get('label', cr),
                              cr_label=opts.get('cr_label', d_cr),
                              sr_label=opts.get('sr_label', d_sr),
                              summary_label=opts.get('summary_label', '')))
    unknown = set(chan_opts) - {p.cr for p in pairs}
    if unknown:
        raise ValueError(f"leg {spec['name']}: channels {sorted(unknown)} are not shape-transfer "
                         f"CR channels of {fcfg_path.name}")
    order = list(chan_opts)
    pairs.sort(key=lambda p: order.index(p.cr) if p.cr in order else len(order))

    edges = {k: [float(x) for x in v] for k, v in
             ((spec.get('cross_category') or {}).get('edges') or {}).items()}
    lv = LEG_VARS[analysis_type]
    need = [v for v in (lv['group'], lv['inner']) if v]
    if edges and sorted(edges) != sorted(need):
        raise ValueError(f"leg {spec['name']}: cross_category.edges needs exactly {need}")
    return Leg(spec['name'], analysis_type, pairs, edges, acfg_path, fcfg_path)


# --------------------------------------------------------------------------- #
# Layout: unrolled bins                                                        #
# --------------------------------------------------------------------------- #

def _fmt(v, var):
    if v == INF:
        return "#infty"
    _, scale, _, dec = _VARS[var]
    return f"{v * scale:.{dec}f}".rstrip('0').rstrip('.') if dec > 1 else f"{v * scale:.{dec}f}"


def interval_label(var, lo, hi):
    return f"[{_fmt(lo, var)},{_fmt(hi, var)}]"


def layout(bounds_list, leg_vars):
    """Display order of bins and their groups.

    bounds_list: per bin {var: (lo, hi)}. Returns (order, groups): order is the bin indices
    sorted by (group lo, inner lo); groups is [(group label or None, [display positions])].
    """
    g, i = leg_vars['group'], leg_vars['inner']
    key = (lambda k: (bounds_list[k][g][0] if g else 0, bounds_list[k][i][0]))
    order = sorted(range(len(bounds_list)), key=key)
    groups = []
    for pos, k in enumerate(order):
        glab = None
        if g:
            lo, hi = bounds_list[k][g]
            glab = f"{_VARS[g][2]} #in {interval_label(g, lo, hi)}"
        if not groups or groups[-1][0] != glab:
            groups.append((glab, []))
        groups[-1][1].append(pos)
    return order, groups


def cross_cells(leg):
    """[(cell name, cut, bounds)] of the leg's cross-category grid."""
    lv = leg.vars
    def intervals(var):
        e = leg.cross_edges[var]
        return list(zip(e, e[1:] + [INF]))
    gi = intervals(lv['group']) if lv['group'] else [None]
    cells = []
    for a, gint in enumerate(gi):
        for b, iint in enumerate(intervals(lv['inner'])):
            bounds, cuts = {}, []
            for var, iv in ((lv['group'], gint), (lv['inner'], iint)):
                if var is None:
                    continue
                expr = _VARS[var][0]
                bounds[var] = iv
                cuts.append(f"{expr} >= {iv[0]:g}")
                if iv[1] != INF:
                    cuts.append(f"{expr} < {iv[1]:g}")
            cells.append((f"cell{b}{a}", " && ".join(cuts), bounds))
    return cells


# --------------------------------------------------------------------------- #
# Counting                                                                     #
# --------------------------------------------------------------------------- #

def selections(legs):
    """{leg: {key: cut}} of everything to count. Keys: '<bin>' and 'xcat/<CR channel>/<cell>'."""
    out = {}
    for leg in legs:
        sel = {}
        for p in leg.pairs:
            for b in p.cr_bins + p.sr_bins:
                sel[b.name] = b.cut
            if leg.cross_edges:
                base = and_cuts(p.selection_cuts)
                for cname, ccut, _ in cross_cells(leg):
                    sel[f"xcat/{p.cr}/{cname}"] = f"{base} && ({ccut})"
        out[leg.name] = sel
    return out


def check_blinding(sel):
    bad = [k for leg in sel.values() for k, c in leg.items() if is_blinded_selection(c)]
    if bad:
        raise RuntimeError("refusing to count data in blinded selections:\n  " + "\n  ".join(bad))


def check_branches(first_file, tree_name, sel):
    """Fail early, listing every branch the cuts need that the tree lacks."""
    f = ROOT.TFile.Open(first_file)
    if not f or f.IsZombie():
        raise OSError(f"cannot open {first_file}")
    t = f.Get(tree_name)
    if not t:
        raise KeyError(f"no tree '{tree_name}' in {first_file}")
    have = {b.GetName() for b in t.GetListOfBranches()}
    f.Close()
    missing = {}
    for leg, cuts in sel.items():
        for key, cut in cuts.items():
            for tok in set(re.findall(r'(?<![\w:.])[A-Za-z_]\w*', cut)) - _CPP_WORDS - have:
                missing.setdefault(tok, set()).add(f"{leg}:{key}")
    if missing:
        lines = [f"{b}  (used by {', '.join(sorted(u)[:3])}{', ...' if len(u) > 3 else ''})"
                 for b, u in sorted(missing.items())]
        raise KeyError(f"branches missing from {first_file}:\n  " + "\n  ".join(lines))


def count(files, tree_name, sel, workers=1):
    """One RDataFrame event loop: {leg: {key: data events passing}}."""
    if workers and workers > 1:
        ROOT.EnableImplicitMT(int(workers))
    vec = ROOT.std.vector('string')()
    for f in files:
        vec.push_back(str(f))
    df = ROOT.RDataFrame(tree_name, vec)
    handles = {leg: {k: df.Filter(c).Count() for k, c in cuts.items()} for leg, cuts in sel.items()}
    flat = [h for cuts in handles.values() for h in cuts.values()]
    print(f"Counting {len(flat)} selections over {len(files)} data files "
          f"({workers or 1} thread(s)) ...")
    ROOT.RDF.RunGraphs(flat)
    return {leg: {k: int(h.GetValue()) for k, h in cuts.items()} for leg, cuts in handles.items()}


def save_counts(path, counts, sel, files):
    with open(path, 'w') as f:
        json.dump({'counts': counts, 'cuts': sel, 'n_files': len(files)}, f, indent=1)


def load_counts(path, sel):
    with open(path) as f:
        stored = json.load(f)
    for leg, cuts in sel.items():
        old = stored['cuts'].get(leg, {})
        missing = [k for k in cuts if k not in stored['counts'].get(leg, {})]
        if missing:
            raise KeyError(f"{path}: no counts for {leg}: {missing[:5]}{' ...' if len(missing) > 5 else ''}"
                           f" (rerun without --counts)")
        changed = [k for k, c in cuts.items() if old.get(k) != c]
        if changed:
            print(f"Warning: {len(changed)} cut(s) of {leg} changed since {path} was written "
                  f"(e.g. {changed[0]}); its counts are for the old cuts")
    return stored['counts']


# --------------------------------------------------------------------------- #
# Statistics                                                                   #
# --------------------------------------------------------------------------- #

def poisson_interval(n, cl=0.682689):
    """Garwood central interval (lo, hi) of a count n."""
    a = 1.0 - cl
    lo = 0.0 if n == 0 else ROOT.Math.gamma_quantile(a / 2, n, 1.0)
    hi = ROOT.Math.gamma_quantile_c(a / 2, n + 1, 1.0)
    return lo, hi


def shape_test(cr, sr):
    """Chi2 homogeneity test of two count vectors -> (chi2, ndf, p); None if either is empty."""
    if sum(cr) == 0 or sum(sr) == 0:
        return None
    h1 = ROOT.TH1D("_t1", "", len(cr), 0, len(cr))
    h2 = ROOT.TH1D("_t2", "", len(sr), 0, len(sr))
    for i, (a, b) in enumerate(zip(cr, sr)):
        h1.SetBinContent(i + 1, a)
        h2.SetBinContent(i + 1, b)
    chi2, ndf, igood = ctypes.c_double(0), ctypes.c_int(0), ctypes.c_int(0)
    p = h1.Chi2TestX(h2, chi2, ndf, igood, "UU")
    h1.Delete()
    h2.Delete()
    return chi2.value, ndf.value, p


def shape_ratio(cr, sr):
    """Per-bin (SR/N_SR) / (CR/N_CR) with its stat. uncertainty (None where CR or SR is 0)."""
    ncr, nsr = sum(cr), sum(sr)
    out = []
    for a, b in zip(cr, sr):
        if a == 0 or b == 0 or ncr == 0 or nsr == 0:
            out.append(None)
            continue
        r = (b / nsr) / (a / ncr)
        out.append((r, r * math.sqrt(1.0 / a + 1.0 / b)))
    return out


# --------------------------------------------------------------------------- #
# Drawing                                                                      #
# --------------------------------------------------------------------------- #

class Drawer:
    def __init__(self, style, formats, prelim="Preliminary", root_file=None):
        """root_file: path of a ROOT file that receives every canvas, in one directory per
        leg, so the aesthetics can be changed later without rerunning over the data."""
        self.style = style
        self.formats = [f for f in formats if f != 'root']
        self.prelim = prelim
        self._keep = []
        self.tfile = None
        if root_file:
            Path(root_file).parent.mkdir(parents=True, exist_ok=True)
            self.tfile = ROOT.TFile.Open(str(root_file), "RECREATE")

    def keep(self, obj):
        self._keep.append(obj)
        return obj

    def save(self, canvas, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        for fmt in self.formats:
            canvas.SaveAs(str(path.with_suffix(f".{fmt}")))
        if self.tfile:
            leg = path.parent.name
            d = self.tfile.GetDirectory(leg) or self.tfile.mkdir(leg)
            d.cd()
            canvas.SetName(path.name)
            canvas.Write(path.name, ROOT.TObject.kOverwrite)
        self._keep.clear()

    def close(self):
        if self.tfile:
            print(f"Canvases written to {self.tfile.GetName()}")
            self.tfile.Close()
            self.tfile = None

    def header(self, pad, size_mult=1.0):
        pad.cd()
        y = 1 - pad.GetTopMargin() + 0.015
        x0, x1 = pad.GetLeftMargin(), 1 - pad.GetRightMargin()
        size = self.style.cms_text_size * size_mult
        prelim_x = x0 + self.style._ndc_text_width("CMS", 61, size) + 0.25 * size * pad.GetWh() / pad.GetWw()
        self.style.draw_cms_labels(cms_x=x0, cms_y=y, prelim_str=self.prelim, prelim_x=prelim_x,
                                   lumi_x=x1, lumi_y=y, cms_text_size_mult=size_mult)

    def frame(self, name, nbins, ymin, ymax, ytitle, labels=None, label_size=0.04):
        h = self.keep(ROOT.TH1D(name, "", nbins, 0, nbins))
        h.SetStats(0)
        h.SetMinimum(ymin)
        h.SetMaximum(ymax)
        h.GetYaxis().SetTitle(ytitle)
        if labels:
            for i, lab in enumerate(labels):
                h.GetXaxis().SetBinLabel(i + 1, lab)
            h.GetXaxis().SetLabelSize(label_size)
            h.GetXaxis().LabelsOption("h")
        return h

    def graph(self, xs, ys, exl, exh, eyl, eyh, marker, color, size=1.4):
        n = len(xs)
        g = self.keep(ROOT.TGraphAsymmErrors(n))
        for i in range(n):
            g.SetPoint(i, xs[i], ys[i])
            g.SetPointError(i, exl[i], exh[i], eyl[i], eyh[i])
        g.SetMarkerStyle(marker)
        g.SetMarkerColor(color)
        g.SetLineColor(color)
        g.SetLineWidth(2)
        g.SetMarkerSize(size)
        return g

    def normalized_graph(self, counts, positions, offset, marker, color, log):
        """Unit-normalized shape with Garwood errors; empty bins dropped (always on log)."""
        tot = sum(counts)
        pts = []
        for n, pos in zip(counts, positions):
            if tot == 0 or (n == 0 and log):
                continue
            lo, hi = poisson_interval(n)
            pts.append((pos + 0.5 + offset, n / tot, (n - lo) / tot, (hi - n) / tot))
        if not pts:
            return None
        xs, ys, eyl, eyh = zip(*pts)
        z = [0.0] * len(xs)
        return self.graph(xs, ys, z, z, eyl, eyh, marker, color)

    def group_decorations(self, pad, frame, groups, ymin, ymax, log, label_y_frac=0.93,
                          text_size=0.045, inner_lines=True):
        """Solid separators between groups, dotted ones between bins, group labels on top."""
        pad.cd()
        def y_at(frac):
            if log:
                return 10 ** (math.log10(ymin) + frac * (math.log10(ymax) - math.log10(ymin)))
            return ymin + frac * (ymax - ymin)
        nb = frame.GetNbinsX()
        for gi, (glab, positions) in enumerate(groups):
            start, end = positions[0], positions[-1] + 1
            if gi > 0:
                ln = self.keep(ROOT.TLine(start, ymin, start, ymax))
                ln.SetLineWidth(2)
                ln.Draw()
            if inner_lines:
                for x in range(start + 1, end):
                    ln = self.keep(ROOT.TLine(x, ymin, x, ymax))
                    ln.SetLineStyle(3)
                    ln.Draw()
            if glab:
                t = self.keep(ROOT.TLatex(0.5 * (start + end), y_at(label_y_frac), glab))
                t.SetTextAlign(22)
                t.SetTextFont(42)
                t.SetTextSize(text_size)
                t.Draw()
        del nb


def _ylimits(values, log, headroom_lin=1.6, headroom_log=30.0, floor=None):
    vals = [v for v in values if v > 0]
    if not vals:
        return (1e-3, 1.0) if log else (0.0, 1.0)
    if log:
        lo = floor if floor else 10 ** math.floor(math.log10(min(vals)) - 0.3)
        return lo, max(vals) * headroom_log
    return 0.0, max(vals) * headroom_lin


def plot_pair(drawer, leg, pair, cr_counts, sr_counts, outpath):
    """Normalized CR vs pseudo-SR shapes with their ratio panel."""
    lv = leg.vars
    order, groups = layout([b.bounds for b in pair.cr_bins], lv)
    cr = [cr_counts[k] for k in order]
    sr = [sr_counts[k] for k in order]
    bins = [pair.cr_bins[k] for k in order]
    nb = len(bins)
    labels = [interval_label(lv['inner'], *b.bounds[lv['inner']]) for b in bins]

    c = drawer.keep(ROOT.TCanvas(f"c_{pair.cr}", "", 900, 750))
    top = drawer.keep(ROOT.TPad("top", "", 0, 0.32, 1, 1))
    bot = drawer.keep(ROOT.TPad("bot", "", 0, 0, 1, 0.32))
    for p in (top, bot):
        p.SetLeftMargin(0.13)
        p.SetRightMargin(0.04)
    top.SetTopMargin(0.08)
    top.SetBottomMargin(0.02)
    bot.SetTopMargin(0.03)
    bot.SetBottomMargin(0.36)
    top.Draw()
    bot.Draw()

    fracs = [n / sum(cr) for n in cr if sum(cr)] + [n / sum(sr) for n in sr if sum(sr)]
    log = bool(fracs) and max(fracs) / max(min([f for f in fracs if f > 0] or [1]), 1e-9) > 30
    ymin, ymax = _ylimits(fracs, log, headroom_lin=2.1, headroom_log=300)

    top.cd()
    top.SetLogy(log)
    fr = drawer.frame(f"fr_{pair.cr}", nb, ymin, ymax, "normalized events")
    fr.GetXaxis().SetLabelSize(0)
    fr.GetYaxis().SetTitleSize(0.055)
    fr.GetYaxis().SetLabelSize(0.05)
    fr.GetYaxis().SetTitleOffset(1.1)
    fr.Draw("AXIS")
    positions = list(range(nb))
    g_cr = drawer.normalized_graph(cr, positions, -0.12, *CR_STYLE, log)
    g_sr = drawer.normalized_graph(sr, positions, +0.12, *SR_STYLE, log)
    drawer.group_decorations(top, fr, groups, ymin, ymax, log, label_y_frac=0.92, text_size=0.05)
    for g in (g_cr, g_sr):
        if g:
            g.Draw("P SAME")
    leg_box = drawer.keep(ROOT.TLegend(0.16, 0.56, 0.6, 0.78))
    leg_box.SetBorderSize(0)
    leg_box.SetFillStyle(0)
    leg_box.SetTextSize(0.045)
    leg_box.SetHeader(pair.label)
    for g, lab, n in ((g_cr, pair.cr_label, sum(cr)), (g_sr, pair.sr_label, sum(sr))):
        if g:
            leg_box.AddEntry(g, f"{lab}, N = {n}", "pe")
    leg_box.Draw()
    test = shape_test(cr, sr)
    if test:
        chi2, ndf, p = test
        t = drawer.keep(ROOT.TLatex(0.94, 0.745, f"#chi^{{2}}/ndf = {chi2:.1f}/{ndf},  p = {p:.2f}"))
        t.SetNDC()
        t.SetTextAlign(32)
        t.SetTextFont(42)
        t.SetTextSize(0.045)
        t.Draw()
    top.RedrawAxis()
    drawer.header(top, size_mult=1.25)

    bot.cd()
    ratios = shape_ratio(cr, sr)
    rvals = [r[0] + r[1] for r in ratios if r] + [r[0] - r[1] for r in ratios if r]
    rmax = min(max([2.0] + [v * 1.15 for v in rvals]), 5.0)
    rf = drawer.frame(f"rf_{pair.cr}", nb, 0.0, rmax, "VR / CR", labels, label_size=0.13)
    rf.GetYaxis().SetNdivisions(505)
    rf.GetYaxis().SetTitleSize(0.12)
    rf.GetYaxis().SetLabelSize(0.11)
    rf.GetYaxis().SetTitleOffset(0.48)
    rf.GetYaxis().CenterTitle()
    rf.GetXaxis().SetTitle(_VARS[lv['inner']][2])
    rf.GetXaxis().SetTitleSize(0.13)
    rf.GetXaxis().SetTitleOffset(1.25)
    rf.Draw("AXIS")
    one = drawer.keep(ROOT.TLine(0, 1, nb, 1))
    one.SetLineStyle(2)
    one.Draw()
    drawer.group_decorations(bot, rf, groups, 0.0, rmax, False, inner_lines=False, label_y_frac=2)
    pts = [(i + 0.5, r[0], r[1]) for i, r in enumerate(ratios) if r]
    if pts:
        xs, ys, es = zip(*pts)
        z = [0.0] * len(xs)
        drawer.graph(xs, ys, z, z, es, es, 20, ROOT.kBlack, 1.2).Draw("P SAME")
    bot.RedrawAxis()
    drawer.save(c, outpath)
    return order, test


def plot_summary(drawer, leg, results, outpath):
    """Every pair's VR/CR shape ratio, side by side."""
    lv = leg.vars
    labels, groups, pts = [], [], []
    for pair, cr, sr, order, test in results:
        start = len(labels)
        for k in order:
            b = pair.cr_bins[k].bounds
            lab = interval_label(lv['inner'], *b[lv['inner']])
            if lv['group']:
                lab = f"{lab}#times{interval_label(lv['group'], *b[lv['group']])}"
            labels.append(lab)
        ratios = shape_ratio([cr[k] for k in order], [sr[k] for k in order])
        pts += [(start + i + 0.5, r[0], r[1]) for i, r in enumerate(ratios) if r]
        ptxt = f"p = {test[2]:.2f}" if test else "no data"
        groups.append((f"#splitline{{{pair.summary_label}}}{{{ptxt}}}", list(range(start, len(labels)))))
    nb = len(labels)
    c = drawer.keep(ROOT.TCanvas(f"c_summary_{leg.name}", "", 1400, 700))
    c.SetLeftMargin(0.09)
    c.SetRightMargin(0.02)
    c.SetTopMargin(0.08)
    c.SetBottomMargin(0.25 if lv['group'] else 0.16)
    rvals = [y + e for _, y, e in pts]
    ymax = min(max([2.5] + [v * 1.35 for v in rvals]), 6.0)
    fr = drawer.frame(f"fr_summary_{leg.name}", nb, 0.0, ymax, "VR / CR (normalized shapes)",
                      labels, label_size=0.03 if lv['group'] else 0.045)
    if lv['group']:
        fr.GetXaxis().LabelsOption("v")
    else:
        fr.GetXaxis().SetTitle(_VARS[lv['inner']][2])
    fr.GetYaxis().SetTitleOffset(0.7)
    fr.GetXaxis().SetTitleOffset(1.1)
    fr.Draw("AXIS")
    one = drawer.keep(ROOT.TLine(0, 1, nb, 1))
    one.SetLineStyle(2)
    one.Draw()
    drawer.group_decorations(c, fr, groups, 0.0, ymax, False, label_y_frac=0.9, text_size=0.03)
    if pts:
        xs, ys, es = zip(*pts)
        z = [0.0] * len(xs)
        drawer.graph(xs, ys, z, z, es, es, 20, ROOT.kBlack, 1.2).Draw("P SAME")
    c.RedrawAxis()
    drawer.header(c)
    drawer.save(c, outpath)


def plot_cross_category(drawer, leg, xcounts, outpath):
    """Normalized CR shapes of every pair on the common grid (thesis fig. 16 layout)."""
    lv = leg.vars
    cells = cross_cells(leg)
    order, groups = layout([b for _, _, b in cells], lv)
    labels = [interval_label(lv['inner'], *cells[k][2][lv['inner']]) for k in order]
    nb = len(cells)
    c = drawer.keep(ROOT.TCanvas(f"c_xcat_{leg.name}", "", 1200, 600))
    c.SetLeftMargin(0.10)
    c.SetRightMargin(0.18)
    c.SetTopMargin(0.08)
    c.SetBottomMargin(0.17)
    c.SetLogy()
    fracs = []
    for p in leg.pairs:
        tot = sum(xcounts[p.cr])
        fracs += [n / tot for n in xcounts[p.cr] if tot]
    ymin, ymax = _ylimits(fracs, True, headroom_log=8)
    fr = drawer.frame(f"fr_xcat_{leg.name}", nb, ymin, ymax, "normalized events", labels,
                      label_size=0.045)
    fr.GetXaxis().SetTitle(_VARS[lv['inner']][2])
    fr.GetXaxis().SetTitleOffset(1.05)
    fr.GetYaxis().SetTitleOffset(0.8)
    fr.Draw("AXIS")
    drawer.group_decorations(c, fr, groups, ymin, ymax, True, label_y_frac=0.94)
    n = len(leg.pairs)
    lg = drawer.keep(ROOT.TLegend(0.83, 0.92 - 0.075 * n, 0.995, 0.92))
    lg.SetBorderSize(0)
    lg.SetFillStyle(0)
    lg.SetTextSize(0.035)
    for i, p in enumerate(leg.pairs):
        off = 0.0 if n == 1 else -0.36 + 0.72 * i / (n - 1)
        counts = [xcounts[p.cr][k] for k in order]
        g = drawer.normalized_graph(counts, range(nb), off, MARKERS[i % len(MARKERS)],
                                    COLORS[i % len(COLORS)], True)
        if g:
            g.Draw("P SAME")
            lg.AddEntry(g, p.label, "p")
    lg.Draw()
    c.RedrawAxis()
    drawer.header(c)
    drawer.save(c, outpath)


def write_table(leg, results, xcounts, path):
    lines = [f"# Shape-transfer closure, {leg.name} leg, data",
             f"# analysis config: {leg.analysis_config}", f"# fit config:      {leg.fit_config}", ""]
    for pair, cr, sr, order, test in results:
        lines.append(f"{pair.cr} -> {pair.sr}   [{pair.label}]")
        if test:
            lines.append(f"  chi2/ndf = {test[0]:.2f}/{test[1]}, p = {test[2]:.3f}")
        a_cr, a_sr = cr[0], sr[0]   # anchor: first bin of bin_association
        lines.append(f"  {'CR bin':<40} {'SR bin':<40} {'N_CR':>8} {'N_SR':>8} "
                     f"{'shape ratio':>16} {'SR/pred':>16}")
        ratios = shape_ratio(cr, sr)
        for k in order:
            r = ratios[k]
            rs = f"{r[0]:.3f} +- {r[1]:.3f}" if r else "-"
            if k == 0:
                cl = "anchor"
            elif cr[k] and a_cr and a_sr:
                pred = cr[k] * a_sr / a_cr
                rel = math.sqrt((1 / sr[k] if sr[k] else 0) + 1 / cr[k] + 1 / a_cr + 1 / a_sr)
                cl = f"{sr[k] / pred:.3f} +- {sr[k] / pred * rel:.3f}" if sr[k] else f"0 (pred {pred:.2f})"
            else:
                cl = "-"
            lines.append(f"  {pair.cr_bins[k].name:<40} {pair.sr_bins[k].name:<40} "
                         f"{cr[k]:>8} {sr[k]:>8} {rs:>16} {cl:>16}")
        lines.append("")
    if xcounts:
        lines.append("Cross-category grid (CR channels, each channel's selection without bin cuts)")
        for name, cut, _ in cross_cells(leg):
            lines.append(f"  {name}: {cut}")
        for p in leg.pairs:
            lines.append(f"  {p.cr:<40} " + " ".join(f"{n:>7}" for n in xcounts[p.cr]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def make_plots(legs, counts, drawer, output):
    for leg in legs:
        cnt = counts[leg.name]
        outdir = Path(output) / leg.name
        results = []
        for pair in leg.pairs:
            cr = [cnt[b.name] for b in pair.cr_bins]
            sr = [cnt[b.name] for b in pair.sr_bins]
            order, test = plot_pair(drawer, leg, pair, cr, sr, outdir / f"tf_closure_{pair.cr}")
            results.append((pair, cr, sr, order, test))
            ptxt = f"p = {test[2]:.3f}" if test else "no data"
            print(f"  [{leg.name}] {pair.cr} -> {pair.sr}: N_CR = {sum(cr)}, N_VR = {sum(sr)}, {ptxt}")
        plot_summary(drawer, leg, results, outdir / "tf_closure_summary")
        xcounts = {}
        if leg.cross_edges:
            cells = cross_cells(leg)
            xcounts = {p.cr: [cnt[f"xcat/{p.cr}/{n}"] for n, _, _ in cells] for p in leg.pairs}
            plot_cross_category(drawer, leg, xcounts, outdir / "cross_category")
        write_table(leg, results, xcounts, outdir / "tf_closure_table.txt")
