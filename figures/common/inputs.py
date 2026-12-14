"""Locating the stored result files that the figure scripts read.

Directories default to places under $THESIS_RESULTS (see figures/README.md); every default can be replaced by a
command-line argument. A table is found by its file name in a list of directories, so the per-marker tables of
virtual staining may stay in more than one directory.
"""
import glob
import os


def under_results(*parts):
    """$THESIS_RESULTS/<parts>, or None if THESIS_RESULTS is not set."""
    root = os.environ.get("THESIS_RESULTS")
    return os.path.join(root, *parts) if root else None


def require(value, what):
    if not value:
        raise SystemExit(f"{what} not given and THESIS_RESULTS not set")
    return value


def find(dirs, name):
    """The one file called `name` in the directories `dirs`."""
    hits = [os.path.join(d, name) for d in dirs if os.path.exists(os.path.join(d, name))]
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: {len(hits)} matches in {dirs}")
    return hits[0]


def find_all(dirs, pattern):
    """Every file matching the glob `pattern` in the directories `dirs`, sorted by name within each directory."""
    return [p for d in dirs for p in sorted(glob.glob(os.path.join(d, pattern)))]
