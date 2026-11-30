"""Folders used by every notebook and script of this workflow.

    DATA      input data, downloaded by the user. Read only.
    RESULTS   the saved outputs that the figure code reads. By default this is Paper_Outputs/, the
              results behind the published figures. Set the environment variable ESFS_RESULTS=Outputs
              to read the results of your own run of the workflow instead.
    OUT       everything a script writes. Always Outputs/.

Paper_Outputs/ is never written to: `out()` is the only way scripts build an output path, and it
refuses any path that is not inside Outputs/.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Data")
PAPER = os.path.join(ROOT, "Paper_Outputs")
OUT = os.path.join(ROOT, "Outputs")
RESULTS = os.path.join(ROOT, os.environ.get("ESFS_RESULTS", "Paper_Outputs"))


def out(*parts):
    """Path of a file to write, inside Outputs/. The folder is created if needed."""
    path = os.path.abspath(os.path.join(OUT, *parts))
    assert path.startswith(os.path.abspath(OUT) + os.sep), "outputs must be written inside Outputs/: " + path
    assert os.sep + "Paper_Outputs" + os.sep not in path + os.sep, "Paper_Outputs/ is never written to"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def result(*parts):
    """Path of a saved output to read: from RESULTS, or from Outputs/ if this run has already made it."""
    fresh = os.path.join(OUT, *parts)
    saved = os.path.join(RESULTS, *parts)
    return saved if os.path.exists(saved) or not os.path.exists(fresh) else fresh


def data(*parts):
    """Path of a downloaded input file to read."""
    return os.path.join(DATA, *parts)
