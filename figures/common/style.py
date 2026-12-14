"""Plot style, fonts and output handling shared by the figure scripts.

Every figure script takes the same output options:

    --out DIR       output directory (default: $THESIS_FIGURES_OUT)
    --png           also write a PNG preview next to each PDF
    --font-dir DIR  directory with the Latin Modern Roman OpenType files lmroman10-*.otf
                    (default: $THESIS_FONT_DIR). matplotlib does not see the fonts of a TeX installation; in
                    TeX Live and TinyTeX they are in <texmf-dist>/fonts/opentype/public/lm. Without them the style
                    falls back to the next serif family of thesis.mplstyle (finally DejaVu Serif), so the text
                    of the figures differs from the thesis while their content is the same.

The figures are written under their names in the thesis (fig-*.pdf).
"""
import glob
import io
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "thesis.mplstyle")
FULL = 6.10                 # \textwidth of the thesis in inches; figures are drawn at their printed size
FONT_FILES = "lmroman10-*.otf"
MIN_FONT = 7.0              # smallest text size at print size, in pt


def use_thesis_style(font_dir=None):
    """Register the Latin Modern fonts (if a directory is given) and load thesis.mplstyle."""
    if font_dir:
        logging.getLogger("fontTools").setLevel(logging.ERROR)    # timestamp warnings of the Latin Modern files
        files = sorted(glob.glob(os.path.join(os.path.expanduser(font_dir), FONT_FILES)))
        if not files:
            print(f"no {FONT_FILES} in {font_dir}; using the fallback fonts of the style")
        for f in files:
            font_manager.fontManager.addfont(f)
    plt.style.use(STYLE)


def add_output_args(ap):
    ap.add_argument("--out", default=os.environ.get("THESIS_FIGURES_OUT"),
                    help="output directory (default: $THESIS_FIGURES_OUT)")
    ap.add_argument("--png", action="store_true", help="also write a PNG preview next to each PDF")
    ap.add_argument("--font-dir", default=os.environ.get("THESIS_FONT_DIR"),
                    help="directory with lmroman10-*.otf (default: $THESIS_FONT_DIR)")
    return ap


def setup(args):
    """Check the output directory, create it and load the style. Call once after parsing the arguments."""
    if not args.out:
        raise SystemExit("no output directory: give --out or set THESIS_FIGURES_OUT")
    os.makedirs(args.out, exist_ok=True)
    use_thesis_style(args.font_dir)


def floor_fonts(fig, floor=MIN_FONT, skip=()):
    """Raise every piece of text of the figure that is smaller than `floor` to `floor` (tick labels, axis labels,
    titles, legends, annotations). Text objects listed in `skip` are left alone."""
    import matplotlib.text as mtext
    skip = {id(t) for t in skip}
    for ax in fig.axes:
        for axis, labels in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            if any(lab.get_fontsize() < floor for lab in labels):
                ax.tick_params(axis=axis, labelsize=floor)
    n = 0
    for t in fig.findobj(mtext.Text):
        if id(t) not in skip and t.get_text().strip() and t.get_fontsize() < floor:
            t.set_fontsize(floor)
            n += 1
    return n


def save(fig, name, args, dpi=200, png_first=False):
    """Write <out>/<name>.pdf (and a PNG at `dpi` with --png) after raising small text to MIN_FONT.

    png_first: render the PNG (to memory without --png) before the PDF. With constrained layout the positions in the
    PDF depend on the layout pass of a previous draw; the figures drawn this way were laid out by a PNG draw at
    `dpi` first."""
    floor_fonts(fig)
    path = os.path.join(args.out, name + ".pdf")
    png = os.path.join(args.out, name + ".png")
    if png_first:
        fig.savefig(png if args.png else io.BytesIO(), format="png", dpi=dpi)
    fig.savefig(path)
    if args.png and not png_first:
        fig.savefig(png, dpi=dpi)
    plt.close(fig)
    print("wrote", path)


def panel(ax, letter, dx=-0.04, dy=1.02):
    """Panel letter "(a)" at the top left of an axes, in axes coordinates."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
