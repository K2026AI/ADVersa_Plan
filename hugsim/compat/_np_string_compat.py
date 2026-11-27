# Loaded via zz_np_string_compat.pth at interpreter startup for this venv only.
# trajdata 1.4.0 (pinned by HUGSIM) still uses np.string_, removed in numpy 2.0; this
# venv's torch 2.8/cu128 wheels pull numpy>=2. Restoring the alias keeps HUGSIM/trajdata
# sources untouched. (/usr/lib/python3.12/sitecustomize.py shadows a venv sitecustomize.py
# since it comes first on sys.path, so this uses the .pth mechanism instead.)
import numpy as np

if not hasattr(np, "string_"):
    np.string_ = np.bytes_
