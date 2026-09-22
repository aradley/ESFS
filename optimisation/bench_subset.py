## Gate script, carried over from the session that built v3.
## Two paths it needs -- EDIT IF YOUR LAYOUT DIFFERS:
##   * the v3 tree      : ESFS_v3/src  (relative to where you run this)
##   * the ESFS2 build  : the reference the bit-identity gate compares
##     against, at ES_Theory_2026/ESFS2
##   * the colon data   : ESFS_Paper/Paper_Submission/Data/
##                        Paragi2022_Mouse_Colon_Example/ES_adata.h5ad
## Run from the directory that contains ESFS_v3/ and ESFS2/.

import sys, os, time
import numpy as np, scanpy as sc
which=sys.argv[1]
if which=="v3": sys.path.insert(0,os.path.abspath("ESFS_v3/src")); os.environ["NUMBA_CACHE_DIR"]=os.path.abspath(".numba_v3")
else:           sys.path.insert(0,os.path.abspath("ESFS_v2/src"))
import esfs as P
P.backend.configure(gpu=False, upcast=False, verbose=False)
PTH=("/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/ESFS_Paper/"
     "Paper_Submission/Data/Paragi2022_Mouse_Colon_Example/ES_adata.h5ad")
ad=sc.read_h5ad(PTH)
for k in list(ad.varm): del ad.varm[k]
ad=P.create_scaled_matrix(ad)
sub=ad[:, :4000].copy()
t0=time.perf_counter()
sub=P.parallel_calc_es_matrices(sub, secondary_features_label="Self",
    save_matrices=np.array(["ESSs","EPs"]), use_cores=-1)
print("  %-3s  4000 genes, all cores, CPU: %6.1f s" % (which, time.perf_counter()-t0))
