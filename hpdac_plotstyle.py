"""Estilo HP-DAC da célula de configuração de hpdac_plot_standard.ipynb (POLO)."""

import matplotlib as mpl
import matplotlib.pyplot as plt

# Formal palette: navy-to-grey ramp with a single rust accent.
COLORS = ["#14304A",   # 1 deep navy
          "#6C8FA8",   # 2 steel blue
          "#8C3A26",   # 3 rust        (accent - use sparingly)
          "#3A6EA5",   # 4 mid blue     (saturated, not grey; reads as a line)
          "#2C3E4C",   # 5 slate
          "#A39A6B",   # 6 olive
          "#767676",   # 7 mid grey
          "#000000"]   # 8 black
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
DASHES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)),
          (0, (3, 1, 3, 1)), (0, (1, 1)), (0, (7, 2))]

MM = 1 / 25.4          # millimetres to inches, for figsize

plt.rcParams.update({
    # --- series: colour, marker and dash advance together ---
    "axes.prop_cycle": (mpl.cycler(color=COLORS)
                        + mpl.cycler(marker=MARKERS)
                        + mpl.cycler(linestyle=DASHES)),
    "lines.markeredgecolor": "black",
    "lines.markeredgewidth": 1.0,
    "lines.markersize": 7.0,
    "lines.linewidth": 1.8,
    "scatter.edgecolors": "black",
    "errorbar.capsize": 3.0,

    # --- filled patches: histograms and bars ---
    "patch.force_edgecolor": True,
    "patch.edgecolor": "white",
    "patch.linewidth": 0.8,
    "hist.bins": "auto",

    # --- fonts ---
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "mathtext.default": "regular",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,

    # --- axes frame ---
    "axes.linewidth": 1.4,
    "axes.edgecolor": "black",
    "axes.labelpad": 8.0,
    "axes.titlepad": 10.0,
    "axes.axisbelow": True,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),

    # --- margins ---
    "axes.xmargin": 0.06,          # padding inside the axes
    "axes.ymargin": 0.09,
    "savefig.pad_inches": 0.08,    # border kept outside on save
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.06,
    "figure.constrained_layout.w_pad": 0.06,

    # --- grid ---
    "axes.grid": True,
    "axes.grid.which": "major",
    "grid.color": "black",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 1.0,

    # --- ticks ---
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 6.0, "ytick.major.size": 6.0,
    "xtick.minor.size": 3.0, "ytick.minor.size": 3.0,
    "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
    "xtick.major.pad": 6.0, "ytick.major.pad": 6.0,

    # --- legend ---
    "legend.frameon": True, "legend.framealpha": 1.0,
    "legend.edgecolor": "0.6", "legend.fancybox": False,
    "legend.borderpad": 0.5, "legend.labelspacing": 0.5,
    "legend.borderaxespad": 0.8,
    "legend.numpoints": 1, "legend.scatterpoints": 1,

    # --- size, layout and export quality ---
    "figure.figsize": (190 * MM, 120 * MM),    # full text width
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# --- legends show the coloured line/dash only, never a marker glyph ---
# (marker-only entries such as scatter, drawn with ls="none", keep their
#  marker so their legend still means something.)
import matplotlib.lines as _mlines
from matplotlib.legend import Legend as _Legend
from matplotlib.legend_handler import HandlerLine2D as _HandlerLine2D


class _HandlerLineNoMarker(_HandlerLine2D):
    def create_artists(self, legend, orig_handle, *args, **kwargs):
        artists = super().create_artists(legend, orig_handle, *args, **kwargs)
        if str(orig_handle.get_linestyle()).lower() not in ("none", "", " "):
            for a in artists:
                if isinstance(a, _mlines.Line2D):
                    a.set_marker("None")
        return artists


_Legend.update_default_handler_map({_mlines.Line2D: _HandlerLineNoMarker()})
