"""Folders. Photographs are read from ../images (or from the folder in the environment variable VC3_IMAGES),
results of the paper from results/, and new output is written to work/ (or VC3_WORK)."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
IMAGES = os.environ.get("VC3_IMAGES", os.path.join(HERE, "..", "images"))
WORK = os.environ.get("VC3_WORK", os.path.join(HERE, "work"))


def work(name):
    """Folder work/<name>, created when needed."""
    d = os.path.join(WORK, name)
    os.makedirs(d, exist_ok=True)
    return d
