import sys

from paths import REPO_ROOT

root = str(REPO_ROOT)
if root not in sys.path:
    sys.path.insert(0, root)
