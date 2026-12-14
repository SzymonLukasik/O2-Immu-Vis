"""Colours, markers and labels of the models, shared by every figure that shows a model.

Hue = model family, lightness = size, marker = family:
  blue    circle    equivariant model (O2-ImmuVis)
  orange  square    base architecture trained in this project (ImmuVis)
  green   diamond   published checkpoint of the base architecture
Within a family the larger model takes the dark step. A variant of a model keeps its colour and changes the fill or
the line: "open" (white face, dashed line) or "tint" (pale face, full edge); the legend of the figure says what the
variant is (TTA, another decoder, another width).
"""

INK, INK2, GRID = "#111111", "#55534e", "#e4e2dd"      # text, secondary text and axes, grid lines

EQ, BASE = "O2-ImmuVis", "ImmuVis"                   # model names as printed in the thesis

FAMILY = {                                   # family -> (label, colour, marker); the colour is the light step
    "equivariant": (EQ, "#3987e5", "o"),
    "base": (BASE, "#e8632d", "s"),
    "published": (f"{BASE}, published", "#1f9e70", "D"),
}

MODELS = {                                   # key -> (label, colour, marker)
    "o2immuvis_256": (f"{EQ}-256", "#3987e5", "o"),
    "o2immuvis_512": (f"{EQ}-512", "#104281", "o"),
    "immuvis_768": (f"{BASE}-768", "#e8632d", "s"),
    "immuvis_1536": (f"{BASE}-1536", "#8f3410", "s"),
    "immuvis_conv_published": (f"{BASE} Conv, published", "#0a6652", "D"),
}


def label(key):
    return MODELS[key][0]


def colour(key):
    return MODELS[key][1]


def marker(key):
    return MODELS[key][2]


def tint(col, a=0.30):
    """The colour mixed with white (a = share of the colour)."""
    r = [int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(1 - a * (1 - c) for c in r)


def face(key, kind="full"):
    """(marker face colour, marker edge colour) of a model in one of the variants full / open / tint."""
    col = colour(key)
    return {"full": (col, col), "open": ("white", col), "tint": (tint(col), col)}[kind]
