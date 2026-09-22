## Gate script, carried over from the session that built v3.
## Two paths it needs -- EDIT IF YOUR LAYOUT DIFFERS:
##   * the v3 tree      : ESFS_v3/src  (relative to where you run this)
##   * the ESFS2 build  : the reference the bit-identity gate compares
##     against, at ES_Theory_2026/ESFS2
##   * the colon data   : ESFS_Paper/Paper_Submission/Data/
##                        Paragi2022_Mouse_Colon_Example/ES_adata.h5ad
## Run from the directory that contains ESFS_v3/ and ESFS2/.

import sys, os, types, time, json
import numpy as np
from scipy import sparse, stats
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.abspath(".numba_v3"))
sys.path.insert(0, os.path.abspath("ESFS_v3/src"))
import esfs as P
from esfs import ESFS as K
P.backend.configure(gpu=False, upcast=False, verbose=False)
alias=types.ModuleType("xp_alias"); alias.__dict__.update(np.__dict__)
rng=np.random.default_rng(5); n,G=600,1200
X=np.clip(stats.beta.ppf(stats.norm.cdf(rng.normal(size=(n,G))),2.0,3.0),0,1)
q=np.percentile(X,97.5,axis=0); q[q<=0]=1.0
Xs=sparse.csc_matrix((X/q).clip(0,1).astype(np.float32)); Ts=float(n)
K.global_scaled_matrix=Xs; K.secondary_features=Xs
fs=K._exact_column_sums(Xs); ms=fs.copy(); i2=fs>=Ts/2; ms[i2]=Ts-fs[i2]
allFF=np.zeros((G,G),dtype=bool)
for i in range(G): allFF[i]=ms[i]>ms
RFms=np.where(~allFF, ms[:,None], ms[None,:]); QFms=np.where(allFF, ms[:,None], ms[None,:])
RFMs=Ts-RFms; QFMs=Ts-QFms
meo=np.array([(RFms*QFms)/(RFms+RFMs),(QFMs*RFms)/(RFms+RFMs),
              (RFMs*QFms)/(RFms+RFMs),(RFMs*QFMs)/(RFms+RFMs)])
ovl,iovl,ci,cp,ol=K.get_overlap_info_vec(Xs, fs, Ts, fs, allFF)
nm=np.ascontiguousarray(K._null_block(Xs, Xs, np.arange(G)),dtype=np.float64)
args=(RFms,QFms,RFMs,QFMs,meo,Ts,ovl,iovl,ci,cp,ol,nm,alias)
_=K.calc_ESSs_vec(*args)                       # warm
t0=time.perf_counter(); r=K.calc_ESSs_vec(*args); dt=time.perf_counter()-t0
E,D,O,SW,SG=[np.asarray(a,dtype=np.float64) for a in r]
out=sys.argv[1]
np.savez(out, ESS=E, D=D, O=O, SW=SW, SG=SG)
print("  ARRAY path, %d x %d: %.2f s" % (G,G,dt))
