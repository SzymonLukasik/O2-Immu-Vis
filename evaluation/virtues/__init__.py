"""VirTues as a further baseline: cell embeddings in the eight D4 views, with the model code of its authors.

The VirTues model code is not part of this repository. The scripts expect a checkout of the VirTues repository of
its authors at the path given by ``repo_path`` in ``configs/registry.yaml`` (default ``${VIRTUES_REPO}``); it is put
on ``sys.path`` so that its packages ``datasets``, ``modules`` and ``utils`` resolve. The model hook itself is the
upstream ``core.models.virtuesours_arcsinh`` (``third_party/immuvis_downstream/celltyping``).
"""
