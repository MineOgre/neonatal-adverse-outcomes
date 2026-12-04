"""Figure style and saving to the PLOS figure requirements.

PLOS (journals.plos.org/digitalhealth/s/figures): TIFF or EPS only; 300-600
dpi; RGB without alpha; LZW-compressed TIFF; at most 7.5 in (19.05 cm) wide
and 8.75 in (22.23 cm) high (5.2 in for the text column); at most 10 MB;
Arial, Times or Symbol at 8-12 pt; a small white border.

style() sets 8-9 pt text in Arial (or a metric-compatible substitute when
Arial is not installed; the font used is printed; fonts that are not
installed can be given as files: NEO_FONT_DIR=<folder with .ttf files>). save() writes
<base>.tif (600 dpi, or 300 dpi if the file would exceed 10 MB) and
<base>.pdf (for drafts), and prints a warning when the figure is larger
than the PLOS page.
"""
import io
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

MAX_WIDTH_IN = 7.5
MAX_HEIGHT_IN = 8.75
COLUMN_WIDTH_IN = 5.2
MAX_BYTES = 10 * 1024 * 1024
BORDER_IN = 2 / 72  # 2 pt
FONTS = ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans']


def font_name():
    folder = os.environ.get('NEO_FONT_DIR')
    if folder:
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith('.ttf'):
                font_manager.fontManager.addfont(os.path.join(folder, name))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next(f for f in FONTS if f in installed or f == FONTS[-1])


def style():
    font = font_name()
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [font],
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    if font != 'Arial':
        print(f'figures: Arial is not installed; using {font}')


def save(fig, path_base):
    fig.savefig(f'{path_base}.pdf', bbox_inches='tight', pad_inches=BORDER_IN)
    for dpi in (600, 300):
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=BORDER_IN, facecolor='white')
        img = Image.open(buf).convert('RGB')  # no alpha channel
        img.save(f'{path_base}.tif', compression='tiff_lzw', dpi=(dpi, dpi))
        if os.path.getsize(f'{path_base}.tif') <= MAX_BYTES:
            break
    w, h = img.size[0] / dpi, img.size[1] / dpi
    if w > MAX_WIDTH_IN or h > MAX_HEIGHT_IN:
        print(f'figures: WARNING {os.path.basename(path_base)} is {w:.2f} x {h:.2f} in, '
              f'larger than the PLOS maximum {MAX_WIDTH_IN} x {MAX_HEIGHT_IN} in')
    plt.close(fig)
