## Gate script, carried over from the session that built v3.
## Two paths it needs -- EDIT IF YOUR LAYOUT DIFFERS:
##   * the v3 tree      : ESFS_v3/src  (relative to where you run this)
##   * the ESFS2 build  : the reference the bit-identity gate compares
##     against, at ES_Theory_2026/ESFS2
##   * the colon data   : ESFS_Paper/Paper_Submission/Data/
##                        Paragi2022_Mouse_Colon_Example/ES_adata.h5ad
## Run from the directory that contains ESFS_v3/ and ESFS2/.

import sys, os, json
which, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
D="/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/Paper Revisions/ES_Theory_2026"
if which=="new": sys.path.insert(0, os.path.abspath("ESFS_v3/src"))
else:            sys.path.insert(0, os.path.join(D,"ESFS2"))
import numpy as np, anndata
## _gen.py lives next to THIS script, but the documented cwd is the directory
## containing ESFS_v3/ and ESFS2/ -- so resolve it from __file__, not getcwd(),
## or the import fails whichever directory you run from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gen import make
if which=="new":
    import esfs as P
    from esfs import backend as _b; _b.configure(gpu=False, upcast=False, verbose=False)
else:
    import esfs2 as P
    from esfs2 import backend as _b; _b.configure(gpu=False, upcast=False, verbose=False)
X=make(kind)
ad=anndata.AnnData(X.copy()); ad.var_names=[f"g{i}" for i in range(X.shape[1])]
ad=P.create_scaled_matrix(ad)
ad=P.parallel_calc_es_matrices(ad, secondary_features_label="Self",
    save_matrices=np.array(["ESSs","EPs","SWs","SGs"]), use_cores=-1)
json.dump({k: np.asarray(ad.varm["Self_"+k],float).tolist()
           for k in ("ESSs","EPs","SWs","SGs")} | {"module": P.__file__},
          open(out,"w"))
