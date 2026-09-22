## Gate script, carried over from the session that built v3.
## Two paths it needs -- EDIT IF YOUR LAYOUT DIFFERS:
##   * the v3 tree      : ESFS_v3/src  (relative to where you run this)
##   * the ESFS2 build  : the reference the bit-identity gate compares
##     against, at ES_Theory_2026/ESFS2
##   * the colon data   : ESFS_Paper/Paper_Submission/Data/
##                        Paragi2022_Mouse_Colon_Example/ES_adata.h5ad
## Run from the directory that contains ESFS_v3/ and ESFS2/.

import numpy as np
from scipy import stats
def make(kind, n=600, G=10, seed=5):
    rng=np.random.default_rng(seed)
    if kind=="binary":
        return (rng.random((n,G))<rng.uniform(0.15,0.6,size=G)).astype(np.float32)
    z=rng.normal(size=(n,G))
    return stats.beta.ppf(stats.norm.cdf(z),2.0,3.0).astype(np.float32)
