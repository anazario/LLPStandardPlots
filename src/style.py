import ROOT
try:
    import cmsstyle as CMS
    _CMS_AVAILABLE = True
except ImportError:
    _CMS_AVAILABLE = False


def parse_energy(spec):
    """
    Centre-of-mass energy setting -> (energy in TeV, header label or None).

    A single number (13.6 or '13.6') gives (13.6, None): the header keeps its
    usual '<energy> TeV'. Values joined by '+' ('13+13.6', for Run 2 + Run 3)
    give (13.0, '13 + 13.6 TeV'); the first value is used where one number is needed.
    """
    if isinstance(spec, (int, float)):
        return float(spec), None
    parts = [p.strip() for p in str(spec).split('+') if p.strip()]
    try:
        values = [float(p) for p in parts]
    except ValueError:
        values = []
    if not values:
        raise ValueError(f"energy: expected a number in TeV or numbers joined by '+', got {spec!r}")
    if len(values) == 1:
        return values[0], None
    return values[0], " + ".join(parts) + " TeV"


class StyleManager:
    """Manages CMS plotting style configuration."""
    
    def __init__(self, luminosity=400, energy=13, energy_label=None, run_lumis=None):
        self.luminosity = luminosity
        self.energy = energy
        # Overrides "<energy> TeV" in the header, e.g. "13 TeV + 13.6 TeV"
        self.energy_label = energy_label
        # Per-run luminosities {run: fb^-1} (src/lumi.py); with more than one run the
        # header reads e.g. "138 fb^{-1} (13 TeV) + 307 fb^{-1} (13.6 TeV)"
        self.run_lumis = run_lumis
        self.color_palette = ROOT.kViridis
        
        # Text sizes and positions (consistent with original script)
        self.cms_text_size = 0.052
        self.prelim_text_size = 0.04
        self.lumi_text_size = 0.04
        self.sample_label_size = 0.04
        
        self.cms_x_pos = 0.122
        self.cms_y_pos = 0.955
        self.prelim_x_pos = 0.205
        self.lumi_x_pos = 0.819
        self.lumi_y_pos = 0.955

        # Axis & Canvas Defaults
        self.axis_title_offset = 1.3
        self.axis_title_size = 0.045
        self.axis_label_size = 0.04
        self.canvas_width = 800
        self.canvas_height = 600
        self.margin_left = 0.12
        self.margin_right = 0.12
        self.margin_right_ratio = 0.25

        # Data MC
        self.data_marker_size = 1.3
        self.data_line_width = 2
        
        # Colors from plotting.py
        self.colors = [
            ROOT.kBlue - 4,
            ROOT.kGreen - 3,
            ROOT.kPink - 8,
            ROOT.kOrange + 7,
            ROOT.kMagenta - 2,
            ROOT.kBlack,
            ROOT.kAzure + 2,
            ROOT.kGray
        ]

    def get_color(self, index):
        """Return a color from the defined palette."""
        return self.colors[index % len(self.colors)]

    def set_style(self):
        """Apply global CMS style settings."""
        if _CMS_AVAILABLE:
            CMS.setCMSStyle()
            CMS.SetExtraText("Preliminary")
            CMS.SetLumi(self.luminosity)
        else:
            self._apply_fallback_cms_style()
        # ForceStyle bakes style into object attributes at draw time so saved
        # ROOT files don't embed a live style pointer that causes crashes on open.
        ROOT.gROOT.ForceStyle()
        ROOT.gROOT.SetBatch(True)

    def _apply_fallback_cms_style(self):
        """Replicate setCMSStyle() from the cmsstyle package when it is not installed."""
        s = ROOT.TStyle("cmsStyle", "Style for P-CMS")
        ROOT.gROOT.SetStyle(s.GetName())
        # Canvas
        s.SetCanvasBorderMode(0)
        s.SetCanvasColor(ROOT.kWhite)
        s.SetCanvasDefH(600)
        s.SetCanvasDefW(600)
        s.SetCanvasDefX(0)
        s.SetCanvasDefY(0)
        # Pad
        s.SetPadBorderMode(0)
        s.SetPadColor(ROOT.kWhite)
        s.SetPadGridX(False)
        s.SetPadGridY(False)
        s.SetGridColor(0)
        s.SetGridStyle(3)
        s.SetGridWidth(1)
        # Frame
        s.SetFrameBorderMode(0)
        s.SetFrameBorderSize(1)
        s.SetFrameFillColor(0)
        s.SetFrameFillStyle(0)
        s.SetFrameLineColor(1)
        s.SetFrameLineStyle(1)
        s.SetFrameLineWidth(1)
        # Histogram
        s.SetHistLineColor(1)
        s.SetHistLineStyle(0)
        s.SetHistLineWidth(1)
        s.SetEndErrorSize(2)
        s.SetMarkerStyle(20)
        s.SetMarkerSize(1)
        # Fit/function
        s.SetOptFit(1)
        s.SetFitFormat("5.4g")
        s.SetFuncColor(2)
        s.SetFuncStyle(1)
        s.SetFuncWidth(1)
        # Date
        s.SetOptDate(0)
        # Legend
        s.SetLegendTextSize(0.04)
        s.SetLegendFont(42)
        s.SetLegendBorderSize(0)
        s.SetLegendFillColor(0)
        # Stats box
        s.SetOptFile(0)
        s.SetOptStat(0)
        s.SetStatColor(ROOT.kWhite)
        s.SetStatFont(42)
        s.SetStatFontSize(0.025)
        s.SetStatTextColor(1)
        s.SetStatFormat("6.4g")
        s.SetStatBorderSize(1)
        s.SetStatH(0.1)
        s.SetStatW(0.15)
        # Margins
        s.SetPadTopMargin(0.05)
        s.SetPadBottomMargin(0.13)
        s.SetPadLeftMargin(0.16)
        s.SetPadRightMargin(0.02)
        # Global title
        s.SetOptTitle(0)
        s.SetTitleFont(42)
        s.SetTitleColor(1)
        s.SetTitleTextColor(1)
        s.SetTitleFillColor(10)
        s.SetTitleFontSize(0.05)
        # Axis titles
        s.SetTitleColor(1, "XYZ")
        s.SetTitleFont(42, "XYZ")
        s.SetTitleSize(0.06, "XYZ")
        s.SetTitleXOffset(1.1)
        s.SetTitleYOffset(1.35)
        # Axis labels
        s.SetLabelColor(1, "XYZ")
        s.SetLabelFont(42, "XYZ")
        s.SetLabelOffset(0.012, "XYZ")
        s.SetLabelSize(0.05, "XYZ")
        # Axis
        s.SetAxisColor(1, "XYZ")
        s.SetStripDecimals(True)
        s.SetTickLength(0.03, "XYZ")
        s.SetNdivisions(510, "XYZ")
        s.SetPadTickX(1)
        s.SetPadTickY(1)
        # Log plots
        s.SetOptLogx(0)
        s.SetOptLogy(0)
        s.SetOptLogz(0)
        # Postscript
        s.SetPaperSize(20.0, 20.0)
        s.SetHatchesLineWidth(2)
        s.SetHatchesSpacing(1.3)
        s.cd()
    
    def reset_palette_for_1d(self):
        """Reset palette to standard colors for 1D/data-MC plots."""
        ROOT.gStyle.SetPalette(ROOT.kBird)  # Reset to a standard palette

    def draw_cms_labels(self, cms_x=None, cms_y=None, prelim_str="Simulation", prelim_x=None, prelim_y=None, lumi_x=None, lumi_y=None, cms_text_size_mult=1.0):
        """
        Draw CMS, Preliminary, and Luminosity labels with customizable positions.
        Defaults are optimized for 2D plots.
        """
        # Use defaults if not provided
        cms_x = cms_x if cms_x is not None else self.cms_x_pos
        cms_y = cms_y if cms_y is not None else self.cms_y_pos
        prelim_x = prelim_x if prelim_x is not None else self.prelim_x_pos
        prelim_y = prelim_y if prelim_y is not None else cms_y # usually same y as CMS label
        lumi_x = lumi_x if lumi_x is not None else self.lumi_x_pos
        lumi_y = lumi_y if lumi_y is not None else cms_y

        # CMS Label
        cms_label = ROOT.TLatex()
        cms_label.SetNDC()
        cms_label.SetTextSize(self.cms_text_size * cms_text_size_mult)
        cms_label.SetTextFont(61)
        cms_label.DrawLatex(cms_x, cms_y, "CMS")
        
        # Preliminary Label
        cms_label.SetTextFont(52)
        cms_label.SetTextSize(self.prelim_text_size * cms_text_size_mult)
        cms_label.DrawLatex(prelim_x, prelim_y, prelim_str)
        
        # Luminosity Label (right-aligned). A long label (one term per run) can run into
        # 'Preliminary' when both sit on the same line: shrink it just enough to keep a gap.
        lumi_text = self.lumi_text()
        lumi_size = self.lumi_text_size * cms_text_size_mult
        if abs(lumi_y - prelim_y) < 0.02:
            prelim_size = self.prelim_text_size * cms_text_size_mult
            prelim_end = prelim_x + self._ndc_text_width(prelim_str, 52, prelim_size)
            available = lumi_x - (prelim_end + 0.5 * prelim_size)
            lumi_width = self._ndc_text_width(lumi_text, 42, lumi_size)
            if 0 < available < lumi_width:
                lumi_size *= available / lumi_width
        lumi_label = ROOT.TLatex()
        lumi_label.SetNDC()
        lumi_label.SetTextSize(lumi_size)
        lumi_label.SetTextFont(42)
        lumi_label.SetTextAlign(31)  # Right-aligned
        lumi_label.DrawLatex(lumi_x, lumi_y, lumi_text)

    @staticmethod
    def _ndc_text_width(text, font, size):
        """Width of a TLatex string in NDC units of the current pad (0 if there is none)."""
        pad = ROOT.gPad
        if not pad or pad.GetX2() == pad.GetX1():
            return 0.0
        latex = ROOT.TLatex(0, 0, text)
        latex.SetTextFont(font)
        latex.SetTextSize(size)
        return latex.GetXsize() / (pad.GetX2() - pad.GetX1())

    def lumi_text(self):
        """Header luminosity text: one term per run when several runs are used."""
        from src.lumi import RUN_ENERGY
        runs = [(r, l) for r, l in (self.run_lumis or {}).items() if l > 0]
        if len(runs) > 1:
            return " + ".join(f"{round(l)} fb^{{-1}} ({RUN_ENERGY[r]})" for r, l in runs)
        # Format luminosity without decimal if it's a whole number
        lumi = f"{self.luminosity:g}" if self.luminosity == int(self.luminosity) else f"{self.luminosity}"
        return f"{lumi} fb^{{-1}} ({self.energy_label or f'{self.energy} TeV'})"

    def draw_process_label(self, label_text, x_pos=0.65, y_pos=0.85, align=11):
        """Draw the process/sample label on the plot."""
        latex = ROOT.TLatex()
        latex.SetTextFont(42)
        latex.SetNDC()
        latex.SetTextSize(self.sample_label_size)
        latex.SetTextAlign(align)
        latex.DrawLatex(x_pos, y_pos, label_text)
    
    def draw_region_label(self, canvas, label, x_pos, y_pos, textsize, plot_type="default"):
        """
        Draw region label with proper handling of \\ell\\ell and hh symbols.
        plot_type: "1d", "2d", "datamc", or "default"
        Returns latex objects to keep alive.
        """
        # Only use TMathText symbol rendering for standard region labels
        is_region_label = label.startswith("Region:")
        has_ell = is_region_label and "\\ell\\ell" in label
        has_hh = is_region_label and "hh" in label
        
        if has_ell or has_hh:
            # Split approach: draw main label with placeholders, then overlay symbols
            main_label = label
            if has_ell:
                main_label = main_label.replace("\\ell\\ell", "  ")
            if has_hh:
                main_label = main_label.replace("hh", "  ")
            
            # Draw main label
            main_latex = ROOT.TLatex()
            main_latex.SetNDC()
            main_latex.SetTextSize(textsize)
            main_latex.SetTextFont(42)
            main_latex.SetTextAlign(11)  # Left aligned
            main_text = main_label
            main_latex.DrawLatex(x_pos, y_pos, main_text)
            
            latex_objects = [main_latex]
            
            # Calculate position offsets for symbols using plot-type-specific values
            y_offset = -0.014
            size_offset = -0.013
            if plot_type == "1d":
                x_offset = 0.14
            elif plot_type == "2d":
                x_offset = 0.135 
            elif plot_type == "datamc":
                x_offset = 0.122
                size_offset = -0.018
            elif plot_type == "unrolled":
                x_offset = 0.108
                y_offset = -0.018
                size_offset = -0.022
            else:  # default
                x_offset = 0.126
            
            # Draw symbols with TMathText
            if has_ell:
                ell_latex = ROOT.TMathText()
                ell_latex.SetNDC() 
                ell_latex.SetTextSize(textsize + size_offset)
                ell_latex.DrawMathText(x_pos + x_offset, y_pos + y_offset, "\\ell\\ell")
                ell_latex.Paint()
                latex_objects.append(ell_latex)
            
            if has_hh:
                hh_latex = ROOT.TMathText()
                hh_latex.SetNDC() 
                hh_latex.SetTextSize(textsize + size_offset)
                # Adjust x position if both symbols are present
                hh_x_offset = x_offset + (0.04 if has_ell else 0)
                hh_latex.DrawMathText(x_pos + hh_x_offset, y_pos + y_offset, "q\\bar{q}")
                hh_latex.Paint()
                latex_objects.append(hh_latex)
            
            return latex_objects
        else:
            # Simple case: no special symbols
            fs_latex = ROOT.TLatex()
            fs_latex.SetNDC()
            fs_latex.SetTextSize(textsize)
            fs_latex.SetTextFont(42)
            fs_latex.SetTextAlign(11)  # Left aligned
            fs_latex.DrawLatex(x_pos, y_pos, label)
            return fs_latex
