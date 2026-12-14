"""Clinical prediction from frozen image embeddings (cords and danenberg endpoints).

Importing this package puts the upstream clinical code (``third_party/immuvis_downstream/clinical``)
on ``sys.path``, so that its top-level packages ``core``, ``loaders`` and ``models`` resolve. The
upstream cell-typing tree has a package of the same name ``core``; the two are never imported in
the same process.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_CLINICAL = REPO_ROOT / "third_party" / "immuvis_downstream" / "clinical"

if str(UPSTREAM_CLINICAL) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_CLINICAL))
