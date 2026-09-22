## Gate script, carried over from the session that built v3.
## Two paths it needs -- EDIT IF YOUR LAYOUT DIFFERS:
##   * the v3 tree      : ESFS_v3/src  (relative to where you run this)
##   * the ESFS2 build  : the reference the bit-identity gate compares
##     against, at ES_Theory_2026/ESFS2
##   * the colon data   : ESFS_Paper/Paper_Submission/Data/
##                        Paragi2022_Mouse_Colon_Example/ES_adata.h5ad
## Run from the directory that contains ESFS_v3/ and ESFS2/.

import sys, os, json, time
which, out = sys.argv[1], sys.argv[2]
D="/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/Paper Revisions/ES_Theory_2026"
if which=="new":
    sys.path.insert(0, os.path.abspath("ESFS_v3/src")); os.environ["NUMBA_CACHE_DIR"]=os.path.abspath(".numba_v3")
else:
    sys.path.insert(0, os.path.join(D,"ESFS2"))
import numpy as np, scanpy as sc
from scipy.sparse import csc_matrix
if which=="new":
    import esfs as P; from esfs import backend as B
else:
    import esfs2 as P; from esfs2 import backend as B
B.configure(gpu=False, upcast=False, verbose=False)
PTH=("/Users/radleya/The Francis Crick Dropbox/BriscoeJ/Radleya/ESFS_Paper/"
     "Paper_Submission/Data/Paragi2022_Mouse_Colon_Example/ES_adata.h5ad")
ad=sc.read_h5ad(PTH)
for k in list(ad.varm): del ad.varm[k]
for k in list(ad.obsm):
    if k.startswith("Leiden_") or k.endswith("_Max_ESS_Features"): del ad.obsm[k]
ad=P.create_scaled_matrix(ad)
rec={"module":P.__file__,"n_obs":int(ad.n_obs),"n_vars":int(ad.n_vars)}
t0=time.time()
ad=P.parallel_calc_es_matrices(ad, secondary_features_label="Self",
    save_matrices=np.array(["ESSs","EPs"]), use_cores=-1)
rec["cell8_s"]=round(time.time()-t0,1)
E=np.asarray(ad.varm["Self_ESSs"],dtype=np.float64)
Q=np.asarray(ad.varm["Self_EPs"],dtype=np.float64)
iu=np.triu_indices(E.shape[0],1)
rec["ess_sample"]=E[iu][::7919].tolist()
rec["eps_sample"]=Q[iu][::7919].tolist()
rec["ess_finite"]=int(np.isfinite(E[iu]).sum()); rec["ess_absmax"]=float(np.nanmax(np.abs(E)))
np.save(out.replace(".json","_ess.npy"), E.astype(np.float32))
np.save(out.replace(".json","_eps.npy"), Q.astype(np.float32))
## ES_CCF / ES_FMG on a cluster set, v3 only
if which=="new":
    rng=np.random.default_rng(0); lab=rng.integers(0,8,size=ad.n_obs)
    ad.obsm["L"]=csc_matrix(np.eye(8)[lab].astype("f"))
    sub=ad[:, :1200].copy()
    sub=P.parallel_calc_es_matrices(sub, secondary_features_label="L",
        save_matrices=np.array(["ESSs","SGs"]), use_cores=-1)
    t0=time.time(); sub=P.ES_CCF(sub,"L"); rec["es_ccf_s"]=round(time.time()-t0,1)
    sub=P.parallel_calc_es_matrices(sub, secondary_features_label="L_Max_ESS_Features",
        save_matrices=np.array(["ESSs"]), use_cores=-1)
    cc,cg,_=P.ES_FMG(sub,50,"L_Max_ESS_Features",resolution=0.7)
    rec["es_fmg_clusters"]=len(cc); rec["es_fmg_genes"]=len(cg)
json.dump(rec, open(out,"w"), indent=2)
