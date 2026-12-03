import ROOT
import numpy as np
try:
    import cmsstyle as CMS
except ImportError:
    class CMS:
        @staticmethod
        def cmsCanvas(canvName, x_min, x_max, y_min, y_max, nameXaxis, nameYaxis,
                      square=True, iPos=11, extraSpace=0, with_z_axis=False, **kwargs):
            W_ref = 600 if square else 800
            H_ref = 600
            W = W_ref
            H = H_ref
            T = 0.07 * H_ref
            B = 0.125 * H_ref
            y_offset = 1.2 if square else 0.78
            L = 0.145 * H_ref
            if y_offset < 1.5:
                L += y_offset * 50 - 60
            R = 0.05 * H_ref

            canv = ROOT.TCanvas(canvName, canvName, 50, 50, W, H)
            canv.SetFillColor(0)
            canv.SetBorderMode(0)
            canv.SetFrameFillStyle(0)
            canv.SetFrameBorderMode(0)
            canv.SetLeftMargin(L / W + extraSpace)
            canv.SetRightMargin(B / W + 0.03 if with_z_axis else R / W)
            canv.SetTopMargin(T / H)
            canv.SetBottomMargin(B / H + 0.02)

            h = canv.DrawFrame(x_min, y_min, x_max, y_max)
            h.GetYaxis().SetTitleOffset(y_offset)
            h.GetXaxis().SetTitleOffset(1.05)
            h.GetXaxis().SetTitle(nameXaxis)
            h.GetYaxis().SetTitle(nameYaxis)
            h.SetStats(0)
            h.SetTitle("")
            h.Draw("AXIS")

            canv.Update()
            canv.RedrawAxis()
            canv.GetFrame().Draw()
            return canv

        @staticmethod
        def cmsLeg(x1, y1, x2, y2, textSize=0.04, textFont=42,
                   textColor=ROOT.kBlack, **kwargs):
            leg = ROOT.TLegend(x1, y1, x2, y2, "", "brNDC")
            leg.SetTextSize(textSize)
            leg.SetTextFont(textFont)
            leg.SetTextColor(textColor)
            leg.SetBorderSize(0)
            leg.SetFillStyle(0)
            leg.SetFillColor(0)
            leg.Draw()
            return leg
from src.style import StyleManager
from src.utils import parse_signal_name, parse_background_name
from src.config import AnalysisConfig, plane_key
from src.unrolled import UnrolledBinning

ROOT.gROOT.ForceStyle(False)

# Region label of 1D plots: inside the top-right corner of the frame, right-aligned
FRAME_LABEL_PAD = 0.015   # NDC gap between the frame edges and the label
LEGEND_LABEL_GAP = 0.01   # minimum NDC gap kept between the label and a legend below it


def region_label_text_for_size(label):
    """The text StyleManager.draw_region_label lays out (TMathText symbols are drawn
    over two-space placeholders), so the measured width matches what is drawn."""
    if label.startswith("Region:"):
        return label.replace("\\ell\\ell", "  ").replace("hh", "  ")
    return label


def ndc_text_box(pad, text, font, size):
    """(width, height) of a TLatex string in NDC units of this pad."""
    import ctypes
    latex = ROOT.TLatex(0, 0, text)
    latex.SetNDC()
    latex.SetTextFont(font)
    latex.SetTextSize(size)
    pad.cd()
    w, h = ctypes.c_uint(0), ctypes.c_uint(0)
    latex.GetBoundingBox(w, h)
    return (w.value / (pad.GetWw() * pad.GetAbsWNDC()),
            h.value / (pad.GetWh() * pad.GetAbsHNDC()))


def frame_label_box(pad, width, height):
    """(x1, y1, x2, y2) NDC box of a label of this size, right-aligned in the top of the frame."""
    x2 = 1 - pad.GetRightMargin() - FRAME_LABEL_PAD
    y2 = 1 - pad.GetTopMargin() - FRAME_LABEL_PAD
    return x2 - width, y2 - height, x2, y2


def legend_right_edge(pad, leg):
    """NDC right edge of what the legend actually draws: its box, or further right when
    entry labels are wider than the box (long signal names spill out of a 0.3-wide box)."""
    lx1, lx2 = leg.GetX1NDC(), leg.GetX2NDC()
    size = leg.GetTextSize()
    if size <= 0:          # auto-sized text always fits the box
        return lx2
    widest = 0.0
    for entry in leg.GetListOfPrimitives():
        label = entry.GetLabel() if hasattr(entry, 'GetLabel') else ''
        if label:
            widest = max(widest, ndc_text_box(pad, label, leg.GetTextFont(), size)[0])
    return max(lx2, lx1 + leg.GetMargin() * (lx2 - lx1) + widest)


def push_legends_below(legends, box, pad=None, gap=LEGEND_LABEL_GAP):
    """Move every legend that overlaps the box horizontally (its drawn text included,
    when pad is given) down until its top is `gap` below the box. Returns the number moved."""
    x1, y1, x2, _ = box
    moved = 0
    for leg in legends:
        if leg is None:
            continue
        lx1, ly1, ly2 = leg.GetX1NDC(), leg.GetY1NDC(), leg.GetY2NDC()
        lx2 = legend_right_edge(pad, leg) if pad is not None else leg.GetX2NDC()
        if lx1 < x2 and lx2 > x1 and ly2 > y1 - gap:
            dy = ly2 - (y1 - gap)
            leg.SetY1NDC(ly1 - dy)
            leg.SetY2NDC(ly2 - dy)
            moved += 1
    return moved


class PlotterBase:
    def __init__(self, style_manager):
        self.style = style_manager

    def _draw_region_label_in_frame(self, canvas, label, legends=(), textsize=None, plot_type="1d"):
        """Region label in the top-right corner of the frame (right-aligned), with any
        overlapping legend moved down below it. Keeps it off the CMS/lumi header line."""
        if not label:
            return None
        textsize = textsize if textsize is not None else self.style.sample_label_size
        canvas.Update()
        width, height = ndc_text_box(canvas, region_label_text_for_size(label), 42, textsize)
        box = frame_label_box(canvas, width, height)
        push_legends_below(legends, box, pad=canvas)
        latex_objects = self._draw_region_label(canvas, label, x_pos=box[0], y_pos=box[1],
                                                textsize=textsize, plot_type=plot_type)
        canvas.Modified()
        return latex_objects

    def _draw_region_label(self, canvas, label, x_pos=0.48, y_pos=None, textsize=None, plot_type="default"):
        """Helper to draw the region/final state label."""
        if label:
            y_pos = y_pos if y_pos is not None else self.style.cms_y_pos
            textsize = textsize if textsize is not None else self.style.sample_label_size

            # Use style manager to handle complex label rendering
            latex_objects = self.style.draw_region_label(canvas, label, x_pos, y_pos, textsize, plot_type)
            
            # Keep objects alive by storing them on the canvas
            if isinstance(latex_objects, list):
                canvas.region_latex_objects = latex_objects
            else:
                canvas.region_latex_objects = [latex_objects]
            
            return latex_objects

    def _map_var_name(self, var_name):
        """Map a short variable name (e.g. 'ms') to its full branch key (e.g. 'rjr_Ms').
        Derived dynamically from AnalysisConfig.VARIABLES so new variables work automatically.
        Falls back to var_name itself if no match is found."""
        for branch, conf in AnalysisConfig.VARIABLES.items():
            if conf['name'] == var_name:
                return branch
        return var_name

    @staticmethod
    def _hist_has_content(hist):
        if hist is None:
            return False
        if hist.GetEntries() > 0:
            return True

        # Weighted ROOT histograms can have useful bin contents/errors even
        # when the entries counter is not reliable. Include under/overflow.
        for i in range(hist.GetNbinsX() + 2):
            if hist.GetBinContent(i) != 0 or hist.GetBinError(i) != 0:
                return True
        return False

class Plotter1D(PlotterBase):
    def __init__(self, style_manager):
        super().__init__(style_manager)

    def create_histogram(self, data, weights, bins, x_min, x_max, title, color=ROOT.kBlack, style=1):
        hist = ROOT.TH1F(f"h_{title}_{np.random.randint(0, 10000)}", title, bins, x_min, x_max)
        hist.SetDirectory(0)
        hist.Sumw2()
        
        # Efficient filling
        for val, w in zip(data, weights):
            hist.Fill(val, w)
            
        hist.SetLineColor(color)
        hist.SetLineStyle(style)
        hist.SetLineWidth(2)
        hist.SetFillColor(color)
        hist.SetFillStyle(3003)
        hist.SetStats(0)
        return hist

    def setup_axes(self, hist, x_label, y_label="Events", normalized=False):
        """Configures axis properties for visibility and consistent styling."""
        hist.SetStats(0)
        hist.SetTitle("")
        hist.GetXaxis().SetTitle(x_label)
        hist.GetXaxis().SetTitleOffset(self.style.axis_title_offset)
        hist.GetXaxis().SetTitleSize(self.style.axis_title_size)
        hist.GetXaxis().SetLabelSize(self.style.axis_label_size)
        hist.GetXaxis().CenterTitle(True)
        
        # Set y-axis title based on normalization
        if normalized:
            # Extract just the variable name without units for the normalized y-axis title
            # Remove units in brackets like [TeV] and clean up the variable name
            import re
            clean_var = re.sub(r'\s*\[.*?\]', '', x_label).strip()
            y_axis_title = f"#frac{{1}}{{N}}  #frac{{dN}}{{d({clean_var})}}"
        else:
            y_axis_title = y_label
            
        hist.GetYaxis().SetTitle(y_axis_title)
        hist.GetYaxis().SetTitleOffset(1.5 if normalized else self.style.axis_title_offset)
        hist.GetYaxis().SetTitleSize(self.style.axis_title_size)
        hist.GetYaxis().SetLabelSize(self.style.axis_label_size)
        hist.GetYaxis().CenterTitle(True)

    def _initialize_canvas(self, name, x_min, x_max, var_label, y_label="Events"):
        """Helper to initialize a consistent CMS canvas."""
        canvas = CMS.cmsCanvas(name, x_min, x_max, 0, 1, var_label, y_label, square=False, extraSpace=0.01, iPos=0)
        canvas.SetCanvasSize(self.style.canvas_width, self.style.canvas_height)
        canvas.SetGridx(True)
        canvas.SetGridy(True)
        canvas.SetLeftMargin(self.style.margin_left+0.04)
        canvas.SetRightMargin(self.style.margin_right-0.02)
        return canvas

    def plot_collection(self, data_collection, var_name, var_label, bins, x_min, x_max, collection_type="Signal", normalized=False, suffix="", final_state_label=None):
        """Creates a canvas with distributions from a collection of files (signals or backgrounds)."""
        canvas_name = f"{collection_type.lower()}s_{var_name}_{suffix}"
        canvas = self._initialize_canvas(canvas_name, x_min, x_max, var_label)
        
        # Use different legend position for background plots
        if collection_type.lower() == "background":
            legend = CMS.cmsLeg(0.63, 0.63, 0.94, 0.88, textSize=0.035)
        else:
            legend = CMS.cmsLeg(0.35, 0.675, 0.65, 0.874, textSize=0.035)
        
        mapped_key = self._map_var_name(var_name)
        var_weights_key = f'{mapped_key}_weights'
        hists = []
        max_y = 0

        is_data_type = collection_type.lower() == "data"
        for i, (filename, data) in enumerate(data_collection.items()):
            values = data.get(mapped_key)
            if values is None or len(values) == 0:
                continue
            color = self.style.get_color(i)
            weights = data.get(var_weights_key, data.get('weights', []))
            h = self.create_histogram(values, weights, bins, x_min, x_max, filename, color=color)
            if not self._hist_has_content(h):
                continue
            if normalized and h.Integral() > 0:
                h.Scale(1.0 / h.Integral())

            if h.GetMaximum() > max_y:
                max_y = h.GetMaximum()

            hists.append(h)

            if is_data_type:
                entry_label = "Data"
                legend_opt = "fl"
            elif collection_type.lower() == "background":
                entry_label = parse_background_name(filename)
                legend_opt = "fl"
            else:
                entry_label = parse_signal_name(filename)
                legend_opt = "fl"
            legend.AddEntry(h, entry_label, legend_opt)

        if not hists:
            return None

        # Use helper for axis setup
        self.setup_axes(hists[0], var_label, normalized=normalized)

        draw_opt = "HIST"
        hists[0].GetYaxis().SetRangeUser(0.0001, max_y * 100 if normalized else max_y * 1000)
        hists[0].Draw(draw_opt)
        for h in hists[1:]:
            h.Draw(f"{draw_opt} SAME")

        if len(hists) > 1:  # no legend for a single curve
            legend.Draw()
        canvas.SetLogy()
        # Use common CMS label drawing, optimized for 1D; real data is "Preliminary", MC is "Simulation"
        self.style.draw_cms_labels(cms_x=0.16, cms_y=self.style.cms_y_pos,
                                   prelim_str="Preliminary" if is_data_type else "Simulation",
                                   prelim_x=0.248, lumi_x=0.9, cms_text_size_mult=1.)

        # Region label: top right inside the frame, legend moved below it if needed
        self._draw_region_label_in_frame(canvas, final_state_label, legends=[legend])

        canvas.Update() # Ensure all drawing is updated

        # Keep objects alive
        canvas.hists = hists
        canvas.legend = legend

        return canvas

    def plot_signals_vs_net_background(self, signals_data, background_combined, var_name, var_label, bins, x_min, x_max, normalized=False, suffix="", final_state_label=None):
        """Plots combined background (shaded) vs individual signals."""
        canvas_name = f"signals_vs_net_background_{var_name}_{suffix}"
        canvas = self._initialize_canvas(canvas_name, x_min, x_max, var_label)
        
        legend = CMS.cmsLeg(0.35, 0.675, 0.65, 0.874, textSize=0.035)
        mapped_var = self._map_var_name(var_name)

        bg_values = background_combined.get(mapped_var) if background_combined else None
        if bg_values is None or len(bg_values) == 0:
            return None, None, []
        
        # Background
        bg_weights = background_combined.get(f'{mapped_var}_weights', background_combined.get('weights', []))
        bg_hist = self.create_histogram(bg_values, bg_weights, bins, x_min, x_max, "Total Background")
        if not self._hist_has_content(bg_hist):
            return None, None, []
        bg_hist.SetFillColor(ROOT.kGray+1)
        bg_hist.SetLineColor(ROOT.kGray+2)
        bg_hist.SetFillStyle(3004)
        
        if normalized and bg_hist.Integral() > 0:
            bg_hist.Scale(1.0 / bg_hist.Integral())
            
        max_y = bg_hist.GetMaximum()
        
        # Signals
        sig_hists = []
        for i, (filename, data) in enumerate(signals_data.items()):
            values = data.get(mapped_var)
            if values is None or len(values) == 0:
                continue
            # Use distinct colors for signals
            color = self.style.get_color(i)

            weights = data.get(f'{mapped_var}_weights', data.get('weights', []))
            h = self.create_histogram(values, weights, bins, x_min, x_max, filename, color=color)
            if not self._hist_has_content(h):
                continue
            if normalized and h.Integral() > 0:
                h.Scale(1.0 / h.Integral())
            
            if h.GetMaximum() > max_y:
                max_y = h.GetMaximum()
            
            sig_hists.append(h)
            label = parse_signal_name(filename)
            legend.AddEntry(h, label, "fl")
            
        # Draw
        legend.AddEntry(bg_hist, "Total Background", "f")
        
        # Use helper for axis setup
        self.setup_axes(bg_hist, var_label, normalized=normalized)
        
        # Set Range
        bg_hist.GetYaxis().SetRangeUser(0.0001, max_y * 100 if normalized else max_y * 1000)
        
        bg_hist.Draw("HIST")
        for h in sig_hists:
            h.Draw("HIST SAME")
            
        legend.Draw()
        canvas.SetLogy()
        # Use common CMS label drawing, optimized for 1D
        self.style.draw_cms_labels(cms_x=0.16, cms_y=self.style.cms_y_pos, prelim_x=0.248, lumi_x=0.9, cms_text_size_mult=1.)
        
        # Region label: top right inside the frame, legend moved below it if needed
        self._draw_region_label_in_frame(canvas, final_state_label, legends=[legend])

        canvas.Update() # Ensure all drawing is updated

        # Keep objects alive
        canvas.bg_hist = bg_hist
        canvas.sig_hists = sig_hists
        canvas.legend = legend
        
        return canvas, bg_hist, sig_hists # Return objs to keep in memory

    def _cr_sig_histogram(self, values, weights, bins, x_min, x_max, title, color,
                          log_x=False, fold_overflow=False):
        """create_histogram, with log-spaced bins for log_x and the overflow optionally
        added to the last bin (so a tail past x_max is not lost from the normalization)."""
        if not log_x:
            h = self.create_histogram(values, weights, bins, x_min, x_max, title, color=color)
        else:
            from array import array
            edges = array('d', np.logspace(np.log10(x_min), np.log10(x_max), bins + 1))
            h = ROOT.TH1F(f"h_{title}_{np.random.randint(0, 10000)}", title, bins, edges)
            h.SetDirectory(0)
            h.Sumw2()
            for val, w in zip(values, weights):
                h.Fill(val, w)
            h.SetLineColor(color)
            h.SetLineWidth(2)
            h.SetFillColor(color)
            h.SetFillStyle(3003)
            h.SetStats(0)
        if fold_overflow:
            n = h.GetNbinsX()
            h.SetBinContent(n, h.GetBinContent(n) + h.GetBinContent(n + 1))
            h.SetBinError(n, (h.GetBinError(n) ** 2 + h.GetBinError(n + 1) ** 2) ** 0.5)
            h.SetBinContent(n + 1, 0)
            h.SetBinError(n + 1, 0)
        return h

    def plot_cr_data_vs_sr_signal(self, data_cr_collection, signal_sr_collection, var_name,
                                   var_label, bins, x_min, x_max, cr_label="Data (CR)",
                                   suffix="", final_state_label=None, log_x=False,
                                   fold_overflow=False, legend_header=None):
        """Overlay normalized data CR (thick black line) with normalized signal SR histograms.
        Always normalized to unit area for shape comparison.
        CMS label reads 'Preliminary' since real data is displayed.
        log_x: log-spaced bins and a log x axis (canvas name gets a '_logx' suffix).
        fold_overflow: add the overflow to the last bin.
        legend_header: optional first legend line (e.g. what the signal labels mean).
        Lines only (no fill), y axis = fraction of entries per bin."""
        canvas_name = f"cr_vs_sr_{var_name}_{suffix}" + ("_logx" if log_x else "")
        canvas = self._initialize_canvas(canvas_name, x_min, x_max, var_label)
        if log_x:
            canvas.SetLogx()
        legend = CMS.cmsLeg(0.35, 0.675, 0.65, 0.874, textSize=0.035)

        mapped_var = self._map_var_name(var_name)
        var_weights_key = f'{mapped_var}_weights'
        max_y = 0

        # --- Signal SR histograms (drawn first, colored lines) ---
        sig_hists = []
        for i, (file_path, data) in enumerate(signal_sr_collection.items()):
            if mapped_var not in data:
                continue
            weights = data.get(var_weights_key, data.get('weights', []))
            h = self._cr_sig_histogram(data[mapped_var], weights, bins, x_min, x_max,
                                       file_path, self.style.get_color(i),
                                       log_x=log_x, fold_overflow=fold_overflow)
            if not self._hist_has_content(h):
                continue
            if h.Integral() > 0:
                h.Scale(1.0 / h.Integral())
            h.SetFillStyle(0)
            h.SetLineWidth(3)
            max_y = max(max_y, h.GetMaximum())
            sig_hists.append(h)
            # Leading spaces leave a gap between the line sample and the entry text
            legend.AddEntry(h, "  " + parse_signal_name(file_path), "l")

        # --- Data CR histogram (combine all data files, drawn last / on top) ---
        all_cr_vals, all_cr_weights = [], []
        for data in data_cr_collection.values():
            if mapped_var in data:
                all_cr_vals.extend(data[mapped_var])
                all_cr_weights.extend(data.get(var_weights_key, data.get('weights', [])))

        h_cr = None
        if all_cr_vals:
            h_cr = self._cr_sig_histogram(np.array(all_cr_vals), np.array(all_cr_weights),
                                          bins, x_min, x_max, "data_cr", ROOT.kBlack,
                                          log_x=log_x, fold_overflow=fold_overflow)
            if not self._hist_has_content(h_cr):
                h_cr = None
            else:
                if h_cr.Integral() > 0:
                    h_cr.Scale(1.0 / h_cr.Integral())
                h_cr.SetFillStyle(0)
                h_cr.SetLineWidth(3)
                max_y = max(max_y, h_cr.GetMaximum())
                legend.AddEntry(h_cr, "  " + cr_label, "l")

        # Draw: signals first so data CR lands on top
        all_hists = sig_hists + ([h_cr] if h_cr is not None else [])
        if not all_hists:
            return None

        if legend_header:
            legend.SetHeader(legend_header)
        self.setup_axes(all_hists[0], var_label, y_label="Fraction per bin")
        all_hists[0].GetYaxis().SetRangeUser(0.0001, max_y * 100)
        all_hists[0].Draw("HIST")
        for h in all_hists[1:]:
            h.Draw("HIST SAME")

        legend.Draw()
        canvas.SetLogy()
        # "Preliminary" because real data is shown alongside signal MC
        self.style.draw_cms_labels(cms_x=0.16, cms_y=self.style.cms_y_pos,
                                   prelim_str="Preliminary", prelim_x=0.248,
                                   lumi_x=0.9, cms_text_size_mult=1.)
        self._draw_region_label_in_frame(canvas, final_state_label, legends=[legend])
        canvas.Update()

        canvas.sig_hists = sig_hists
        canvas.h_cr = h_cr
        canvas.legend = legend
        return canvas

    def plot_tf_shape(self, cr_data_coll, sr_data_coll, sig_cr_coll, sig_sr_coll,
                      var_name, var_label, bins, x_min, x_max,
                      cr_label="Data (CR)", suffix="", final_state_label=None,
                      normalize=False):
        """Overlay CR data shape and TF-normalized SR prediction with optional signal.

        TF is the ratio SR[max_CR_bin] / CR[max_CR_bin], where max_CR_bin is the
        highest-content bin in the CR histogram.  The TF×CR histogram is the
        per-bin CR counts multiplied by this single transfer factor, giving the
        predicted SR background shape.  Signal histograms are lumi-scaled (the
        loader applies evtFillWgt * luminosity) and shown for both regions.
        """
        from src.utils import parse_signal_name as _parse_sig

        canvas_name = f"tf_shape_{var_name}_{suffix}"
        canvas = self._initialize_canvas(canvas_name, x_min, x_max, var_label)

        mapped_var = self._map_var_name(var_name)
        weights_key = f'{mapped_var}_weights'

        _SIG_COLORS = [
            ROOT.kGreen+2, ROOT.kMagenta+1, ROOT.kOrange+1,
            ROOT.kCyan+2,  ROOT.kViolet+1,  ROOT.kSpring+6,
        ]

        def _combined_hist(coll, title, color, line_style=1, line_width=3):
            vals, wgts = [], []
            for data in coll.values():
                if mapped_var in data:
                    vals.extend(data[mapped_var])
                    wgts.extend(data.get(weights_key, data.get('weights', [])))
            if not vals:
                return None
            h = self.create_histogram(np.array(vals), np.array(wgts),
                                      bins, x_min, x_max, title, color=color)
            if not self._hist_has_content(h):
                return None
            h.SetFillStyle(0)
            h.SetLineStyle(line_style)
            h.SetLineWidth(line_width)
            return h

        h_cr = _combined_hist(cr_data_coll, "cr_data", ROOT.kBlack)
        if h_cr is None:
            return None

        h_sr_raw = _combined_hist(sr_data_coll, "sr_data", ROOT.kBlack)

        # Compute TF from the highest-stat CR bin
        h_tf = None
        tf = None
        if h_sr_raw is not None:
            max_bin = h_cr.GetMaximumBin()
            cr_val = h_cr.GetBinContent(max_bin)
            sr_val = h_sr_raw.GetBinContent(max_bin)
            if cr_val > 0:
                tf = sr_val / cr_val
                h_tf = h_cr.Clone(f"h_tf_{var_name}_{suffix}")
                h_tf.SetDirectory(0)
                h_tf.Scale(tf)
                h_tf.SetLineColor(ROOT.kAzure+1)
                h_tf.SetLineStyle(2)
                h_tf.SetLineWidth(3)
                h_tf.SetFillStyle(0)
            else:
                print(f"  Warning: highest CR bin is empty for '{var_name}', TF undefined.")

        if normalize:
            for h in (h_cr, h_tf):
                if h and h.Integral() > 0:
                    h.Scale(1.0 / h.Integral())

        # Signal histograms for CR and SR
        sig_pairs = []  # list of (label, h_cr_sig, h_sr_sig)
        for i, (sig_name, data_cr) in enumerate(sig_cr_coll.items()):
            color = _SIG_COLORS[i % len(_SIG_COLORS)]
            cr_vals = data_cr.get(mapped_var)
            if cr_vals is None or len(cr_vals) == 0:
                continue
            cr_wgts = data_cr.get(weights_key, data_cr.get('weights', []))
            h_scr = self.create_histogram(np.array(cr_vals), np.array(cr_wgts),
                                          bins, x_min, x_max, f"sig_cr_{i}", color=color)
            h_scr.SetFillStyle(0)
            h_scr.SetLineStyle(1)
            h_scr.SetLineWidth(2)
            if not self._hist_has_content(h_scr):
                continue
            if normalize and h_scr.Integral() > 0:
                h_scr.Scale(1.0 / h_scr.Integral())

            h_ssr = None
            data_sr = sig_sr_coll.get(sig_name)
            if data_sr is not None:
                sr_vals = data_sr.get(mapped_var)
                if sr_vals is not None and len(sr_vals) > 0:
                    sr_wgts = data_sr.get(weights_key, data_sr.get('weights', []))
                    h_ssr = self.create_histogram(np.array(sr_vals), np.array(sr_wgts),
                                                  bins, x_min, x_max, f"sig_sr_{i}", color=color)
                    h_ssr.SetFillStyle(0)
                    h_ssr.SetLineStyle(2)
                    h_ssr.SetLineWidth(2)
                    if not self._hist_has_content(h_ssr):
                        h_ssr = None
                    elif normalize and h_ssr.Integral() > 0:
                        h_ssr.Scale(1.0 / h_ssr.Integral())

            sig_pairs.append((_parse_sig(sig_name), h_scr, h_ssr))

        # Collect all histograms, determine y-range
        all_hists = [h_cr]
        if h_tf is not None:
            all_hists.append(h_tf)
        for _, h_scr, h_ssr in sig_pairs:
            all_hists.append(h_scr)
            if h_ssr is not None:
                all_hists.append(h_ssr)

        max_y = max((h.GetMaximum() for h in all_hists), default=1.0)

        self.setup_axes(all_hists[0], var_label, normalized=normalize)
        all_hists[0].GetYaxis().SetRangeUser(1e-2, max_y * 1000)
        all_hists[0].Draw("HIST")
        for h in all_hists[1:]:
            h.Draw("HIST SAME")

        # Legend — two columns: CR entries left, SR entries right when signals present
        n_entries = 1 + (1 if h_tf else 0) + 2 * len(sig_pairs)
        leg_y1 = max(0.55, 0.88 - 0.06 * n_entries)
        legend = CMS.cmsLeg(0.35, leg_y1, 0.92, 0.88, textSize=0.030)
        legend.AddEntry(h_cr, cr_label, "l")
        if h_tf is not None:
            legend.AddEntry(h_tf, f"TF #times CR  (TF = {tf:.3f})", "l")
        for label, h_scr, h_ssr in sig_pairs:
            legend.AddEntry(h_scr, f"{label} (CR)", "l")
            if h_ssr is not None:
                legend.AddEntry(h_ssr, f"{label} (SR)", "l")
        legend.Draw()

        canvas.SetLogy()
        self.style.draw_cms_labels(cms_x=0.16, cms_y=self.style.cms_y_pos,
                                   prelim_str="Preliminary", prelim_x=0.248,
                                   lumi_x=0.9, cms_text_size_mult=1.)
        self._draw_region_label_in_frame(canvas, final_state_label, legends=[legend])
        canvas.Update()

        canvas._hists = all_hists
        canvas._legend = legend
        return canvas

class Plotter2D(PlotterBase):
    def __init__(self, style_manager):
        super().__init__(style_manager)
        
    def create_2d_histogram(self, ms, rs, weights, nbins_x, x_min, x_max, nbins_y, y_min, y_max, title):
        hist = ROOT.TH2F(f"h2d_{title}_{np.random.randint(0,10000)}", title, nbins_x, x_min, x_max, nbins_y, y_min, y_max)
        hist.SetDirectory(0)
        
        for m, r, w in zip(ms, rs, weights):
            hist.Fill(m, r, w)
            
        return hist

    def plot_2d(self, data, name, sample_label, final_state_label, sample_label_x_pos=0.65,
                x_var='rjr_Ms', y_var='rjr_Rs', is_data=False):
        """Creates a CMS styled 2D plot with configurable x and y variables."""
        # Load ranges from config
        x_conf = AnalysisConfig.VARIABLES.get(x_var)
        y_conf = AnalysisConfig.VARIABLES.get(y_var)

        if not x_conf or not y_conf:
            raise ValueError(f"Variable config not found for x_var={x_var} or y_var={y_var}")

        x_min, x_max = x_conf['range']
        y_min, y_max = y_conf['range']
        x_label = x_conf['label']
        y_label = y_conf['label']

        # Get data arrays - use the mapped variable name or branch name directly
        x_data_key = self._map_var_name(x_conf['name'])
        y_data_key = self._map_var_name(y_conf['name'])

        # Prefer the loader's per-event (x, y, w) arrays for this plane. The
        # per-variable arrays carry different N-1 cuts, so zipping them pairs
        # values from different events; they are only a fallback.
        key = plane_key(x_var, y_var)
        if f'{key}x' in data:
            x_data, y_data, weights = data[f'{key}x'], data[f'{key}y'], data[f'{key}w']
        else:
            x_data = data.get(x_var, data.get(x_data_key, []))
            y_data = data.get(y_var, data.get(y_data_key, []))
            weights = data['weights']

        if len(x_data) == 0 or len(y_data) == 0:
            print(f"  Warning: No data for 2D plot {name} (x_var={x_var}, y_var={y_var})")
            return None, None

        hist = self.create_2d_histogram(x_data, y_data, weights,
                                      x_conf['bins'], x_min, x_max,
                                      y_conf['bins'], y_min, y_max, name)
        if not self._hist_has_content(hist):
            print(f"  Warning: No entries for 2D plot {name} (x_var={x_var}, y_var={y_var})")
            return None, None

        canvas = CMS.cmsCanvas(name, x_min, x_max, y_min, y_max, x_label, y_label,
                              square=False, extraSpace=0.01, iPos=0, with_z_axis=True)
        canvas.SetLogz(True)
        canvas.SetGridx(True)
        canvas.SetGridy(True)
        canvas.SetLeftMargin(self.style.margin_left)
        canvas.SetRightMargin(self.style.margin_right+0.06)
        canvas.cd() # Explicitly change to this canvas

        # Re-apply palette (CMS style might reset it)
        ROOT.gStyle.SetPalette(self.style.color_palette)

        # Set histogram formatting (restored from original)
        hist.SetStats(0)
        hist.SetTitle("")
        hist.GetXaxis().SetTitle(x_label)
        hist.GetYaxis().SetTitle(y_label)
        hist.GetZaxis().SetTitle("Events")
        hist.GetXaxis().CenterTitle(True)
        hist.GetYaxis().CenterTitle(True)
        hist.GetZaxis().CenterTitle(True)
        hist.GetXaxis().SetTitleSize(self.style.axis_title_size)
        hist.GetYaxis().SetTitleSize(self.style.axis_title_size)
        hist.GetZaxis().SetTitleSize(self.style.axis_title_size)
        hist.GetXaxis().SetTitleOffset(1.25)
        hist.GetYaxis().SetTitleOffset(1.15)
        hist.GetZaxis().SetTitleOffset(1.3)
        hist.GetXaxis().SetLabelSize(self.style.axis_label_size)
        hist.GetYaxis().SetLabelSize(self.style.axis_label_size)
        hist.GetZaxis().SetLabelSize(self.style.axis_label_size)
        
        # Re-apply palette immediately before drawing
        ROOT.gStyle.SetPalette(self.style.color_palette)
        
        hist.Draw("COLZ")
        canvas.Update() # Update after drawing histogram
        
        # Use common CMS label drawing, using default positions
        cms_label = "Preliminary" if is_data else "Simulation"
        self.style.draw_cms_labels(prelim_str=cms_label)
        self.style.draw_process_label(sample_label, x_pos=sample_label_x_pos, y_pos=0.87)
        if final_state_label:
            x_pos, y_pos = self._region_label_slot_2d(canvas, cms_label, final_state_label,
                                                      sample_label_x_pos)
            self._draw_region_label(canvas, final_state_label, x_pos=x_pos, y_pos=y_pos, plot_type="2d")

        canvas.Update() # Update after adding labels

        return canvas, hist

    def _ndc_text_width(self, canvas, text, font, size):
        """Width of a TLatex string in NDC units on this canvas."""
        latex = ROOT.TLatex(0, 0, text)
        latex.SetTextFont(font)
        latex.SetTextSize(size)
        canvas.cd()
        return latex.GetXsize() / (canvas.GetX2() - canvas.GetX1())

    def _region_label_slot_2d(self, canvas, prelim_str, label, sample_label_x_pos):
        """Put the region label on the header line, between 'CMS <Preliminary>' and the
        luminosity, when it fits there; otherwise under the sample label (top right of the
        frame, where the populated low-pT corner of the plane is out of the way)."""
        st = self.style
        gap = 0.015
        prelim_end = st.prelim_x_pos + self._ndc_text_width(canvas, prelim_str, 52, st.prelim_text_size)
        lumi_text = st.lumi_text()
        lumi_start = st.lumi_x_pos - self._ndc_text_width(canvas, lumi_text, 42, st.lumi_text_size)
        width = self._ndc_text_width(canvas, label, 42, st.sample_label_size)
        if prelim_end + gap + width <= lumi_start - gap:
            # centre it in the free space
            free = (lumi_start - gap) - (prelim_end + gap)
            return prelim_end + gap + (free - width) / 2, st.cms_y_pos
        return sample_label_x_pos, 0.81

class PlotterDataMC(PlotterBase):
    def __init__(self, style_manager):
        super().__init__(style_manager)
        # Define MC colors - indices for colors created by _ensure_mc_colors()
        self.mc_colors = [1179, 1180, 1181, 1182, 1183, 1184, 1185, 1186]
        self.data_color = ROOT.kBlack
    
    def _setup_comparison_canvas(self, canvas_name, x_min, x_max, x_label="", canvas_width=1100, canvas_height=800):
        """Shared canvas setup for data/MC comparison plots."""
        canvas = CMS.cmsCanvas(canvas_name, x_min, x_max, 0, 1, x_label, "Events", square=False, extraSpace=0.01, iPos=0)
        canvas.SetCanvasSize(canvas_width, canvas_height)
        
        # Create pads for main plot and ratio
        pad1 = ROOT.TPad("pad1", "pad1", 0, 0.3, 1, 1.0)
        pad2 = ROOT.TPad("pad2", "pad2", 0, 0.0, 1, 0.3)
        
        pad1.SetBottomMargin(0.01)
        pad1.SetTopMargin(0.1)
        pad2.SetBottomMargin(0.4)
        
        canvas.cd()
        pad1.Draw()
        pad2.Draw()
        
        return canvas, pad1, pad2
    
    def _setup_main_pad(self, pad1, use_custom_grid=False):
        """Shared main pad setup."""
        pad1.cd()
        if use_custom_grid:
            pad1.SetGridx(False)  # Custom grid for unrolled
        else:
            pad1.SetGridx(True)
        pad1.SetGridy(True)
        pad1.SetLogy(True)
        pad1.SetLeftMargin(self.style.margin_left+0.04)
        pad1.SetRightMargin(self.style.margin_right_ratio)
    
    
    def _create_mc_uncertainty_band(self, mc_histograms):
        """Create MC uncertainty band with existing data/MC styling."""
        if not mc_histograms:
            return None
        
        # Get the sum of all MC histograms for uncertainty band (like original code)
        total_mc = None
        for mc_hist, _ in mc_histograms:
            if total_mc is None:
                total_mc = mc_hist.Clone("total_mc_for_uncertainty")
            else:
                total_mc.Add(mc_hist)
        
        # Create and style MC uncertainty band (EXACT existing styling)
        mc_uncertainty = total_mc.Clone("mc_uncertainty")
        mc_uncertainty.SetFillStyle(3244)
        ROOT.gStyle.SetHatchesLineWidth(1)
        mc_uncertainty.SetFillColor(ROOT.kBlack)
        mc_uncertainty.SetLineColor(ROOT.kBlack)
        mc_uncertainty.SetLineWidth(1)
        mc_uncertainty.SetMarkerSize(0)
        mc_uncertainty.SetMarkerStyle(0)
        # Don't draw here - caller will draw at proper time
        
        return mc_uncertainty
    
    def _create_mc_ratio_uncertainty_band(self, total_mc_hist):
        """Create MC uncertainty band for ratio plots (fractional uncertainty around y=1)."""
        if not total_mc_hist:
            return None
            
        mc_ratio_uncertainty = total_mc_hist.Clone("mc_ratio_uncertainty")
        for i in range(1, mc_ratio_uncertainty.GetNbinsX() + 1):
            mc_value = total_mc_hist.GetBinContent(i)
            mc_error = total_mc_hist.GetBinError(i)
            if mc_value > 0:
                # Set bin content to 1 (center line) and error to fractional uncertainty
                mc_ratio_uncertainty.SetBinContent(i, 1.0)
                mc_ratio_uncertainty.SetBinError(i, mc_error / mc_value)
            else:
                mc_ratio_uncertainty.SetBinContent(i, 1.0)
                mc_ratio_uncertainty.SetBinError(i, 0.0)
            
        # Style the MC uncertainty band in ratio plot
        mc_ratio_uncertainty.SetFillStyle(3244)
        mc_ratio_uncertainty.SetFillColor(ROOT.kBlack)
        mc_ratio_uncertainty.SetLineColor(ROOT.kBlack)
        mc_ratio_uncertainty.SetLineWidth(1)
        mc_ratio_uncertainty.SetMarkerSize(0)
        mc_ratio_uncertainty.SetMarkerStyle(0)
        
        return mc_ratio_uncertainty
    
    def _create_standard_legend(self, data_hist, mc_uncertainty, mc_histograms, x1=0.77, x2=1., y1=0.4, y2=0.9, text_size=0.05):
        """Create legend with existing data/MC ordering and styling."""
        legend = CMS.cmsLeg(x1, y1, x2, y2, textSize=text_size)
        
        if data_hist:
            legend.AddEntry(data_hist, "data", "lp")
        
        # Add MC uncertainty band (second after data - existing order)
        if mc_uncertainty:
            legend.AddEntry(mc_uncertainty, "total uncertainty", "f")
        
        # Add MC backgrounds (reverse order for stacking - existing order)
        for mc_hist, bg_name in reversed(mc_histograms):
            legend.AddEntry(mc_hist, bg_name, "f")
        
        return legend
    
    def _draw_standard_labels(self, canvas, final_state_label):
        self.style.draw_cms_labels(cms_x=0.16, cms_y=0.93, prelim_str="Preliminary", prelim_x=0.235, lumi_x=0.75, cms_text_size_mult=1.25)
        
        if final_state_label:
            self._draw_region_label(canvas, final_state_label, x_pos=0.4, y_pos=0.93, textsize=0.05, plot_type="datamc")
    
    def _clean_mc_label(self, label):
        """Extract clean physics process name from file-based label."""
        # Remove common suffixes
        clean_label = label.replace("Skim_v43", "").replace("Skim", "").replace("_v43", "")
        
        # Map to standard physics process names
        label_mapping = {
            'QCD': 'QCD multijets',
            'WJets': 'W + jets', 
            'ZJets': 'Z + jets',
            'GJets': '#gamma + jets',
            'TTXJets': 't#bar{t} + X',
            'TTJets': 't#bar{t} + jets'
        }
        
        # Find matching process
        for key, clean_name in label_mapping.items():
            if key in clean_label:
                return clean_name
        
        # Fallback to cleaned label if no mapping found
        return clean_label.strip('_')

    def create_histogram(self, data, weights, bins, x_min, x_max, title, color=ROOT.kBlack, style=1):
        """Create and fill histogram with proper styling."""
        # Create the histogram
        name = f"h_{title}_{np.random.randint(0, 10000)}"
        hist = ROOT.TH1F(name, title, bins, x_min, x_max)
        hist.SetDirectory(0)
        hist.Sumw2()
        
        # Safety check and fill histogram
        if len(data) > 0 and len(weights) > 0:
            # Ensure arrays are same length
            min_len = min(len(data), len(weights))
            if min_len != len(data) or min_len != len(weights):
                print(f"Warning: Mismatched array lengths - data: {len(data)}, weights: {len(weights)}")
            
            # Use FillN for efficient filling
            data_array = np.array(data[:min_len], dtype=np.float64)
            weights_array = np.array(weights[:min_len], dtype=np.float64)
            hist.FillN(min_len, data_array, weights_array)

        # Styling
        hist.SetLineColor(ROOT.kBlack)
        hist.SetLineStyle(style)
        hist.SetLineWidth(1)
        hist.SetFillColor(color) 
        hist.SetStats(0)
        return hist

    
    def create_data_mc_comparison(self, data_collection, mc_collection, var_name, var_label, bins, x_min, x_max, blind_data=False, final_state_label=None, suffix="", normalized=False):
        """Create data/MC comparison plot with ratio panel using CMS styling."""
        # Ensure our MC colors are properly defined before creating histograms
        self._ensure_mc_colors()

        # Create MC histograms
        mc_histograms = []
        mapped_var = self._map_var_name(var_name)
        for i, (filename, data) in enumerate(mc_collection.items()):
            values = data.get(mapped_var)
            if values is None or len(values) == 0:
                continue

            color = self._get_background_color_index(filename)

            var_weights_key = f'{mapped_var}_weights'
            weights_to_use = data.get(var_weights_key, data.get('weights', []))

            h = self.create_histogram(values, weights_to_use, bins, x_min, x_max, filename, color=color)
            if not self._hist_has_content(h):
                continue

            bg_name = self._clean_mc_label(parse_background_name(filename))
            mc_histograms.append((h, bg_name))

        if not mc_histograms:
            print(f"  Warning: No MC entries for Data/MC plot variable '{mapped_var}' in {suffix}; skipping.")
            return None

        # Create data histogram (if not blinded)
        data_hist = None
        if not blind_data and data_collection:
            # Combine all data files
            combined_data = self._combine_data_collections(data_collection)
            if combined_data and mapped_var in combined_data and len(combined_data[mapped_var]) > 0:
                # Use the correct weights for this specific variable
                var_weights_key = f'{mapped_var}_weights'
                weights_to_use = combined_data.get(var_weights_key, combined_data.get('weights', []))
                data_hist = self.create_histogram(combined_data[mapped_var], weights_to_use, bins, x_min, x_max, "data", color=self.data_color)
                if not self._hist_has_content(data_hist):
                    data_hist = None
                else:
                    data_hist.SetMarkerStyle(20)
                    data_hist.SetMarkerSize(self.style.data_marker_size)
                    data_hist.SetLineWidth(self.style.data_line_width)

        return self.draw_data_mc_comparison(mc_histograms, data_hist, var_name, var_label, x_min, x_max,
                                            final_state_label=final_state_label, suffix=suffix,
                                            normalized=normalized)

    def draw_data_mc_comparison(self, mc_histograms, data_hist, var_name, var_label, x_min, x_max,
                                final_state_label=None, suffix="", normalized=False):
        """Draw the stack + data + ratio canvas from pre-filled histograms.

        mc_histograms : list of (TH1, legend label); colors already set on the histograms.
        data_hist     : TH1 or None (blinded / no data).
        """
        canvas_name = f"datamc_{var_name}_{suffix}"
        if normalized:
            canvas_name = f"datamc_norm_{var_name}_{suffix}"

        self._ensure_mc_colors()

        # Use shared canvas setup
        canvas, pad1, pad2 = self._setup_comparison_canvas(canvas_name, x_min, x_max, var_label)

        # Setup main pad with standard data/MC grid
        pad1.cd()
        pad1.SetGridx(True)
        pad1.SetGridy(True)
        pad1.SetLogy(True)
        pad1.SetLeftMargin(self.style.margin_left+0.04)
        pad1.SetRightMargin(self.style.margin_right_ratio)

        # Sort MC histograms by yield (ascending order)
        mc_histograms = sorted(mc_histograms, key=lambda x: x[0].Integral())

        # Create THStack for MC
        stack = ROOT.THStack("stack", "")
        for mc_hist, _ in mc_histograms:
            stack.Add(mc_hist)

        # Apply normalization after histograms are created but before drawing
        if normalized:
            # Get total MC integral for normalization
            total_mc_integral = 0
            for mc_hist, _ in mc_histograms:
                total_mc_integral += mc_hist.Integral()

            # Normalize each MC histogram by the total MC integral
            if total_mc_integral > 0:
                for mc_hist, _ in mc_histograms:
                    mc_hist.Scale(1.0 / total_mc_integral)

            # Normalize data if requested
            if data_hist and data_hist.Integral() > 0:
                data_hist.Scale(1.0 / data_hist.Integral())

        # Set axis ranges
        data_max = data_hist.GetMaximum() if data_hist else 0
        stack_max = stack.GetMaximum()
        max_val = max(data_max, stack_max)
        
        # Draw stack and data with grid behind histograms
        stack.Draw("HIST")
        pad1.RedrawAxis("G")  # Draw grid lines behind everything  
        stack.Draw("HIST SAME")  # Redraw histogram content on top of grid
        
        # Set axis ranges after all drawing is complete
        if normalized:
            # For normalized plots, use fixed range that works with log scale
            stack.SetMaximum(max_val * 5.)
            stack.SetMinimum(2e-4)
            stack.GetHistogram().GetYaxis().SetRangeUser(2e-4, max_val * 5.)
        else:
            # For regular plots, use the original scaling
            stack.SetMaximum(max_val * 10.)
            stack.SetMinimum(0.5)
            stack.GetHistogram().GetYaxis().SetRangeUser(0.5, max_val * 10)
        stack.GetXaxis().SetLabelSize(0)
        
        # Set y-axis title based on normalization
        if normalized:
            # Extract just the variable name without units for the normalized y-axis title
            import re
            clean_var = re.sub(r'\s*\[.*?\]', '', var_label).strip()
            y_axis_title = f"#frac{{1}}{{N}}  #frac{{dN}}{{d({clean_var})}}"
        else:
            y_axis_title = "number of events"
            
        stack.GetYaxis().SetTitle(y_axis_title)
        stack.GetYaxis().SetTitleSize(0.06)
        stack.GetYaxis().SetTitleOffset(1.1)
        stack.GetYaxis().SetLabelSize(0.05)
        stack.GetYaxis().CenterTitle(True)
        
        # Create and add MC uncertainty band using helper
        mc_uncertainty = self._create_mc_uncertainty_band(mc_histograms)
        if mc_uncertainty:
            mc_uncertainty.Draw("E2 SAME")  # E2 = error band only (no markers)
        
        if data_hist:
            data_hist.Draw("PEX0 SAME")
        
        # Create legend using helper
        legend = self._create_standard_legend(data_hist, mc_uncertainty, mc_histograms)
        legend.Draw()
        
        # Draw standard labels using helper
        #self._draw_standard_labels(canvas, final_state_label)
        self.style.draw_cms_labels(cms_x=0.16, cms_y=0.93, prelim_str="Preliminary", prelim_x=0.235, lumi_x=0.75, cms_text_size_mult=1.25)

        if final_state_label:
            self._draw_region_label(canvas, final_state_label, x_pos=0.4, y_pos=0.93, textsize=0.05, plot_type="datamc")

        # Draw bottom pad (ratio) only if data is available
        if data_hist:
            pad2.cd()
            pad2.SetGridx(True)
            pad2.SetGridy(True)
            pad2.SetLeftMargin(self.style.margin_left+0.04)
            pad2.SetRightMargin(self.style.margin_right_ratio)
            
            # Create total MC histogram for ratio
            total_mc_hist = mc_histograms[0][0].Clone("total_mc")
            total_mc_hist.Reset()
            for mc_hist, _ in mc_histograms:
                total_mc_hist.Add(mc_hist)
            
            # Create ratio histogram
            ratio_hist = data_hist.Clone("ratio")
            ratio_hist.Divide(total_mc_hist)
            
            # Style ratio plot
            ratio_hist.SetLineColor(self.data_color)
            ratio_hist.SetLineWidth(self.style.data_line_width)
            ratio_hist.SetMarkerColor(self.data_color)
            ratio_hist.SetMarkerStyle(20)
            ratio_hist.SetMarkerSize(self.style.data_marker_size)

            ratio_hist.SetTitle("")
            ratio_hist.GetXaxis().SetTitle(var_label)
            ratio_hist.GetYaxis().SetTitle("#frac{data}{model}")
            ratio_hist.GetYaxis().SetRangeUser(0.5, 1.5)
            ratio_hist.GetXaxis().SetTitleSize(0.14)
            ratio_hist.GetYaxis().SetTitleSize(0.14)
            ratio_hist.GetXaxis().SetLabelSize(0.12)
            ratio_hist.GetYaxis().SetLabelSize(0.12)
            ratio_hist.GetYaxis().SetTitleOffset(0.45)
            ratio_hist.GetXaxis().SetTitleOffset(1.15)
            ratio_hist.GetYaxis().SetNdivisions(505)
            ratio_hist.GetXaxis().CenterTitle(True)
            ratio_hist.GetYaxis().CenterTitle(True)
            
            # Draw ratio histogram first to establish axis formatting
            ratio_hist.Draw("PEX0")
            
            # Create and draw MC uncertainty band for ratio plot
            mc_ratio_uncertainty = self._create_mc_ratio_uncertainty_band(total_mc_hist)
            if mc_ratio_uncertainty:
                mc_ratio_uncertainty.Draw("E2 SAME")
            
            # Reference line at 1
            x_min_ratio = ratio_hist.GetXaxis().GetXmin()
            x_max_ratio = ratio_hist.GetXaxis().GetXmax()
            line = ROOT.TLine(x_min_ratio, 1, x_max_ratio, 1)
            line.SetLineStyle(2)
            line.Draw()
            
            # Keep objects alive
            canvas.ratio_hist = ratio_hist
            canvas.total_mc_hist = total_mc_hist
            canvas.mc_ratio_uncertainty = mc_ratio_uncertainty
            canvas.line = line

        pad1.SetFixedAspectRatio()
        pad2.SetFixedAspectRatio()
            
        canvas.Modified()
        canvas.Update()
        
        # Keep objects alive
        canvas.pad1 = pad1
        canvas.pad2 = pad2
        canvas.stack = stack
        canvas.mc_histograms = mc_histograms
        canvas.mc_uncertainty = mc_uncertainty
        canvas.data_hist = data_hist
        canvas.legend = legend
        
        return canvas
    
    def _get_background_color_index(self, filename):
        """Get the color index for a specific background based on physics process."""
        import re
        from src.utils import parse_background_name

        def _normalize(s):
            # Pad + with spaces and collapse whitespace so "W+jets" == "W + jets"
            return re.sub(r'\s+', ' ', re.sub(r'\s*\+\s*', ' + ', s)).strip()

        bg_name = parse_background_name(filename)

        # Background to color mapping (using original hex color indices)
        # QCD=purple, WJets=teal, ZJets=yellow/gold, TTX=red/orange, GJets=pink/rose
        background_color_map = {
            'QCD multijets': 1179,        # #5A4484 - Purple
            'W + jets': 1180,             # #347889 - Teal/Blue-green
            'Z + jets': 1181,             # #F4B240 - Yellow/Gold
            't#bar{t} + X': 1182,         # #E54B26 - Red/Orange
            't#bar{t} + jets': 1182,      # #E54B26 - Red/Orange (same as TTX)
            '#gamma + jets': 1183,        # #C05780 - Pink/Rose
            # Assign remaining backgrounds to remaining colors
            'Drell-Yan': 1184,            # #7A68A6 - Light purple
            'Diboson': 1185,              # #2E8B57 - Sea green
            'Single top': 1186,           # #8B4513 - Saddle brown
        }

        # Try parsed name first, then raw filename (handles YAML group names like "W+jets")
        for candidate in [bg_name, filename]:
            color = background_color_map.get(_normalize(candidate))
            if color is not None:
                return color

        return 1179  # Default to purple if not found

    def _ensure_mc_colors(self):
        """Force recreation of MC colors at specific indices to override palette interference."""
        # Define the hex colors and expected indices from rootlogon.C
        hex_colors = ["#5A4484", "#347889", "#F4B240", "#E54B26", "#C05780", "#7A68A6", "#2E8B57", "#8B4513"]
        expected_indices = [1179, 1180, 1181, 1182, 1183, 1184, 1185, 1186]
        
        for i, hex_color in enumerate(hex_colors):
            expected_index = expected_indices[i]
            
            # Parse hex color to RGB
            hex_clean = hex_color.replace("#", "")
            r = int(hex_clean[0:2], 16) / 255.0
            g = int(hex_clean[2:4], 16) / 255.0  
            b = int(hex_clean[4:6], 16) / 255.0
            
            # Get existing color or create new one
            existing_color = ROOT.gROOT.GetColor(expected_index)
            if existing_color:
                # Update existing color's RGB values
                existing_color.SetRGB(r, g, b)
                existing_color.SetAlpha(1.0)
            else:
                # Create new color at specific index; release Python ownership so
                # the TColor isn't garbage-collected (which unregisters it).
                # Pass name and alpha explicitly: with only 4 args PyROOT can pick
                # an overload that treats b as the alpha (washed-out fills).
                color = ROOT.TColor(expected_index, r, g, b, "", 1.0)
                ROOT.SetOwnership(color, False)
                color.SetAlpha(1.0)
    
    def _combine_data_collections(self, data_collection):
        """Combine data from multiple files into single dataset."""
        if not data_collection:
            return None

        combined_data = {
            key: [] for key in sorted({key for data in data_collection.values() for key in data})
        }
        
        # Combine data from all files
        for file_data in data_collection.values():
            for key, values in file_data.items():
                combined_data[key].extend(values)
        
        # Convert to numpy arrays
        for key in combined_data:
            combined_data[key] = np.array(combined_data[key])
        
        return combined_data

    def create_unrolled_comparison(self, data_collection, mc_collection, scheme="merged_rs", blind_data=False, final_state_label=None, suffix="", normalized=False):
        """
        Creates an unrolled Data/MC comparison plot using the UnrolledBinning logic.
        Reuse as much of standard comparison logic as possible.
        """
        unroller = UnrolledBinning(scheme=scheme)

        right_margin = 0.22
        left_margin = 0.13
        
        # --- 1. Process MC Data ---
        mc_histograms = []
        for filename, data in mc_collection.items():
            if not all(k in data and len(data[k]) > 0 for k in ('rjr_Ms', 'rjr_Rs', 'weights')):
                continue
            # Calculate 3x3 yields
            y2d, e2d = unroller.calculate_2d_yields(data['rjr_Ms'], data['rjr_Rs'], data['weights'])
            # Unroll
            y1d, e1d, bin_labels, decorations = unroller.unroll(y2d, e2d)
            if np.sum(y1d) == 0:
                continue
            
            # Create Histogram - create empty histogram and set bin contents directly
            color = self._get_background_color_index(filename)
            nbins = len(y1d)
            
            # Create empty histogram with proper binning
            name = f"h_unrolled_{filename}_{np.random.randint(0, 10000)}"
            h = ROOT.TH1F(name, filename, nbins, 0, nbins)
            h.SetDirectory(0)
            h.Sumw2()
            
            # Set bin contents and errors directly from unrolled yields
            for i in range(nbins):
                h.SetBinContent(i+1, y1d[i])
                h.SetBinError(i+1, e1d[i])
            
            # Set colors
            h.SetFillColor(color)
            h.SetLineColor(ROOT.kBlack)
            h.SetLineWidth(1)
            h.SetStats(0)
            if h.Integral() == 0:
                continue
            
            bg_name = self._clean_mc_label(parse_background_name(filename))
            mc_histograms.append((h, bg_name))
        
        # Sort MC by yield
        mc_histograms.sort(key=lambda x: x[0].Integral())
        
        # --- 2. Process Data ---
        data_hist = None
        if not blind_data and data_collection:
            combined_data = self._combine_data_collections(data_collection)
            if combined_data and all(k in combined_data and len(combined_data[k]) > 0 for k in ('rjr_Ms', 'rjr_Rs', 'weights')):
                y2d, e2d = unroller.calculate_2d_yields(combined_data['rjr_Ms'], combined_data['rjr_Rs'], combined_data['weights'])
                y1d, e1d, bin_labels, decorations = unroller.unroll(y2d, e2d)
                if np.sum(y1d) == 0:
                    data_hist = None
                else:
                
                    nbins = len(y1d)
                
                    # Create empty data histogram and set bin contents directly
                    name = f"h_unrolled_data_{np.random.randint(0, 10000)}"
                    data_hist = ROOT.TH1F(name, "data", nbins, 0, nbins)
                    data_hist.SetDirectory(0)
                    data_hist.Sumw2()
                
                    # Set bin contents and errors directly from unrolled yields
                    for i in range(nbins):
                        data_hist.SetBinContent(i+1, y1d[i])
                        data_hist.SetBinError(i+1, e1d[i])
                
                    # Set data styling
                    data_hist.SetLineColor(self.data_color)
                    data_hist.SetMarkerColor(self.data_color)
                
                    data_hist.SetMarkerStyle(20)
                    data_hist.SetMarkerSize(self.style.data_marker_size)
                    data_hist.SetLineWidth(self.style.data_line_width)

        if not mc_histograms and data_hist is None:
            print(f"  Warning: No entries for unrolled plot {scheme} in {suffix}; skipping.")
            return None

        # --- 3. Normalization ---
        if normalized:
             # Normalize MC Stack
            total_mc_integral = sum(h[0].Integral() for h in mc_histograms)
            if total_mc_integral > 0:
                for h, _ in mc_histograms:
                    h.Scale(1.0 / total_mc_integral)
            
            # Normalize Data
            if data_hist and data_hist.Integral() > 0:
                data_hist.Scale(1.0 / data_hist.Integral())

        # --- 4. Plotting Infrastructure (Reuse internal logic if possible, or replicate essential parts) ---
        # We replicate essential parts of create_data_mc_comparison but adapt for custom axis labels and decorations
        
        canvas_name = f"unrolled_{scheme}_{suffix}"
        if normalized:
            canvas_name = f"unrolled_{scheme}_norm_{suffix}"
            
        self._ensure_mc_colors()
        
        # Use shared canvas setup with original unrolled dimensions
        canvas, pad1, pad2 = self._setup_comparison_canvas(canvas_name, 0, nbins, "", canvas_width=1200, canvas_height=600)
        
        # Setup main pad with exact original unrolled margins
        pad1.cd() 
        pad1.SetGridx(True)
        pad1.SetGridy(True)
        pad1.SetLogy(True)
        pad1.SetLeftMargin(left_margin)
        pad1.SetRightMargin(right_margin)
        pad1.SetBottomMargin(0.0)
        
        # Stack
        stack = ROOT.THStack("stack", "")
        for h, _ in mc_histograms:
            stack.Add(h)

        stack.Draw("HIST")
        pad1.RedrawAxis("G")  # Draw grid lines behind everything
        stack.Draw("HIST SAME")  # Redraw histogram content on top of grid
            
        # Range
        data_max = data_hist.GetMaximum() if data_hist else 0
        stack_max = stack.GetMaximum()
        max_val = max(data_max, stack_max)
        
        # Ensure positive max_val for log scale
        if max_val <= 0:
            max_val = 1.0
        
        # Apply EXACT same range logic as data/MC
        if normalized:
            # Use same normalized y-title format as data/MC 
            if "rs" in scheme.lower():
                import re
                clean_var = "R_{S}"  
                y_title = f"#frac{{1}}{{N}}  #frac{{dN}}{{d({clean_var})}}"
            else:  # ms scheme
                import re  
                clean_var = "M_{S}"
                y_title = f"#frac{{1}}{{N}}  #frac{{dN}}{{d({clean_var})}}"
            stack.SetMaximum(max_val * 5.)
            stack.SetMinimum(2e-4) 
            stack.GetHistogram().GetYaxis().SetRangeUser(2e-4, max_val * 5.)
        else:
            y_title = "number of events"
            stack.GetHistogram().GetYaxis().SetRangeUser(0.5, max_val * 10)
            stack.SetMaximum(max_val * 10.)
            stack.SetMinimum(0.5)
            stack.GetHistogram().GetYaxis().SetRangeUser(0.5, max_val * 10.)
            
        # Apply original unrolled axis formatting
        stack.GetYaxis().SetTitle(y_title)
        stack.GetYaxis().SetTitleSize(0.075)
        stack.GetYaxis().SetTitleOffset(0.75)
        stack.GetYaxis().SetLabelSize(0.07)
        stack.GetYaxis().CenterTitle(True)
        stack.GetXaxis().SetLabelSize(0)      # Hide default numbers
        
        # Create MC uncertainty using shared helper (EXACT same styling as data/MC)
        mc_uncertainty = self._create_mc_uncertainty_band(mc_histograms)
        if mc_uncertainty:
            mc_uncertainty.Draw("E2 SAME")

        if data_hist:
            data_hist.Draw("PEX0 SAME")
            
        # --- Unrolled Decorations ---
        # 1. Vertical Separator Lines (using proper NDC implementation)
        line_objs = unroller.add_separator_lines(canvas, mc_histograms[0][0] if mc_histograms else data_hist, scheme)
             
        # Switch to pad1 for all text elements (same as regular data/MC plots)
        pad1.cd()
        pad1.SetGridy(True)
        
        # 2. Group Labels (Top of pad) - original unrolled formatting
        latex = ROOT.TLatex()
        latex.SetNDC(True)  # Use NDC coordinates
        latex.SetTextFont(42)
        latex.SetTextSize(0.05)  # Original group label size
        latex.SetTextAlign(22)  # Center alignment
        
        # Get pad margins for NDC conversion (same as standard data/MC)
        main_pad = pad1
        left_ndc = main_pad.GetLeftMargin()
        right_ndc = 1.0 - main_pad.GetRightMargin()
        data_ndc_width = right_ndc - left_ndc
        
        label_objs = []
        for grp in decorations['group_labels']:
            x_start, x_end = grp['x_range']
            x_center = (x_start + x_end) / 2.0
            
            # Convert bin center to NDC coordinates 
            x_ndc = left_ndc + (x_center / nbins) * data_ndc_width
            y_ndc = 0.83  # Original unrolled group label y-position
            
            label_text = grp['text']
            if label_text:  # Only draw non-empty labels
                latex.DrawLatex(x_ndc, y_ndc, label_text)
        
        # 3. Add individual labels for merged schemes (exactly like original)
        individual_label_objs = unroller.add_individual_labels(canvas, scheme)
        
        # Create legend using original unrolled positioning
        legend = self._create_standard_legend(data_hist, mc_uncertainty, mc_histograms, x1=0.8, x2=1.0, y1=0.25, y2=0.9, text_size=0.065)
        legend.Draw()
        
        # Draw labels using original unrolled positioning
        self.style.draw_cms_labels(cms_x=0.13, cms_y=0.93, prelim_str="Preliminary", prelim_x=0.202, lumi_x=0.78, cms_text_size_mult=1.75)

        if final_state_label:
            self._draw_region_label(canvas, final_state_label, x_pos=0.46, y_pos=0.93, textsize=0.065, plot_type="unrolled")

        # --- Draw Bottom Pad (Ratio) ---
        if data_hist:
            pad2.cd()
            pad2.SetGridx(True)
            pad2.SetGridy(True)
            pad2.SetLeftMargin(left_margin)
            pad2.SetRightMargin(right_margin)
            pad2.SetTopMargin(0.0)
            pad2.SetBottomMargin(0.4)
            
            total_mc_hist = mc_histograms[0][0].Clone("total_mc_ratio")
            total_mc_hist.Reset()
            for h, _ in mc_histograms:
                total_mc_hist.Add(h)
                
            ratio_hist = data_hist.Clone("ratio")
            ratio_hist.SetStats(0)
            ratio_hist.Divide(total_mc_hist)
            
            # Style Ratio
            ratio_hist.SetLineColor(self.data_color)
            ratio_hist.SetLineWidth(self.style.data_line_width)
            ratio_hist.SetMarkerColor(self.data_color)
            ratio_hist.SetMarkerStyle(20)
            ratio_hist.SetMarkerSize(self.style.data_marker_size)
            
            ratio_hist.SetTitle("")
            ratio_hist.GetYaxis().SetTitle("#frac{data}{model}")
            ratio_hist.GetYaxis().SetRangeUser(0.0, 1.9) # Wider range for unrolled usually
            
            # Setup X-axis Labels (Custom Bins)
            ax = ratio_hist.GetXaxis()
            for i, label in enumerate(bin_labels):
                ax.SetBinLabel(i+1, label)
            
            # Set bin label size - use only one method
            ax.SetLabelSize(0.25)  # Increased size for better visibility
            
            ratio_hist.GetYaxis().SetTitleSize(0.18)
            ratio_hist.GetYaxis().SetLabelSize(0.16)
            ratio_hist.GetYaxis().SetTitleOffset(0.32)
            ratio_hist.GetYaxis().SetNdivisions(505)
            ratio_hist.GetYaxis().CenterTitle(True)

            ax.CenterTitle(True)
            
            # Add x-axis title based on scheme
            x_title = "R_{S}" if "rs" in scheme else "M_{S} [TeV]"
            ax.SetTitle(x_title)
            ax.SetTitleSize(0.18)
            ax.SetTitleOffset(1.)
            
            # Draw ratio histogram first to establish axis formatting
            ratio_hist.Draw("PEX0")
            
            # Create and draw MC uncertainty band for ratio plot
            mc_ratio_uncertainty = self._create_mc_ratio_uncertainty_band(total_mc_hist)
            if mc_ratio_uncertainty:
                mc_ratio_uncertainty.Draw("E2 SAME")
            
            # Force update to apply text changes
            pad2.Modified()
            pad2.Update()
            
            # Line at 1
            line = ROOT.TLine(0, 1, nbins, 1)
            line.SetLineStyle(2)
            line.Draw()
            
            ratio_lines = []

        # NOW add centered labels after both pads are drawn (overlay on top)
        centered_label_objs = unroller.add_merged_centered_labels(canvas, scheme)

        if data_hist:
            # Keep objects
            canvas.ratio_hist = ratio_hist
            canvas.mc_ratio_uncertainty = mc_ratio_uncertainty
            canvas.ratio_lines = ratio_lines
            canvas.line = line

        canvas.Update()
        
        # Keep references
        canvas.pad1 = pad1
        canvas.pad2 = pad2
        canvas.stack = stack
        canvas.mc_histograms = mc_histograms
        canvas.mc_uncertainty = mc_uncertainty
        canvas.data_hist = data_hist
        canvas.legend = legend
        canvas.line_objs = line_objs
        canvas.individual_label_objs = individual_label_objs
        canvas.centered_label_objs = centered_label_objs
        
        return canvas
