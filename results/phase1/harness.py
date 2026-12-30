import os,sys,logging,json,time; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),'.']
logging.disable(logging.CRITICAL)
import numpy as np, sim, quantum_model as qm
from physics import OrbitalMechanics
from classical_models import ClassicalBaselines
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import *
from imblearn.over_sampling import SMOTE
seed=int(sys.argv[1]); L=2
q=qm.QuantumClassifier(); q.n_layers=L
x=np.array([.7,-1.2]); w=q.weights.copy()
g=qm.qml.grad(q._loss_fn,argnum=1)(x,w,1); gs,_=sim.grad(sim.embed(x)[0],1,w,L)
assert np.allclose(g,gs,atol=1e-9) and np.isclose((1-q.quantum_circuit(x,w))/2,sim.prob(x,w,L)[0])
phys=OrbitalMechanics(); np.random.seed(seed)
pos,y=phys.generate_kaggle_orbits('sample_satellite_data.csv','mixed'); X=pos[0][:,:2]; r=np.linalg.norm(pos[0],axis=1)
idx=np.arange(1000); a,te=tts(idx,test_size=.2,stratify=y,random_state=seed); tr,va=tts(a,test_size=.2,stratify=y[a],random_state=seed)
sc=StandardScaler().fit(X[tr]); S=sc.transform(X)
def met(p,yt,t): 
    d=p>=t; return dict(acc=accuracy_score(yt,d),prec=precision_score(yt,d,zero_division=0),rec=recall_score(yt,d),f1=f1_score(yt,d,zero_division=0),auc=roc_auc_score(yt,p),ap=average_precision_score(yt,p))
def bestt(p,yt):
    T=np.linspace(.1,.9,81); return T[np.argmax([((p>=t)&(yt==1)).sum()/(yt==1).sum()-((p>=t)&(yt==0)).sum()/(yt==0).sum() for t in T])]
Xr,yr=SMOTE(random_state=42,k_neighbors=5).fit_resample(S[tr],y[tr]); st=sim.embed(Xr)
np.random.seed(seed); w=np.random.uniform(0,2*np.pi,36); cur=[]; t0=time.time(); out={'seed':seed,'npos':int(y.sum())}
for ep in range(1,31):
    for i in np.random.permutation(len(Xr)): w-=.01*sim.grad(st[i],yr[i],w,L)[0]
    ptr,pv=sim.prob(Xr,w,L),sim.prob(S[va],w,L)
    bal=np.where(y[va]==1,.5/(y[va]==1).sum(),.5/(y[va]==0).sum())
    cur.append((round(float(((ptr-yr)**2).mean()),4),round(float((bal*(pv-y[va])**2).sum()),4),round(roc_auc_score(yr,ptr),3),round(roc_auc_score(y[va],pv),3)))
    if ep in(5,30):
        pt=sim.prob(S[te],w,L); out[f'vqc{ep}']=met(pt,y[te],bestt(pv,y[va])); out[f'vqc{ep}_t_on_test']=met(pt,y[te],bestt(pt,y[te]))
out['curve']=cur; out['time30']=time.time()-t0
for n,m in ClassicalBaselines().models.items():
    m.fit(Xr,yr); f=(lambda Z:m.predict_proba(Z)[:,1]) if hasattr(m,'predict_proba') else (lambda Z:1/(1+np.exp(-m.decision_function(Z))))
    out[n]=met(f(S[te]),y[te],bestt(f(S[va]),y[va]))
from sklearn.ensemble import RandomForestClassifier as RF
R=(r-r[tr].mean()).reshape(-1,1)
out['rf_radius_leak']=met(RF(random_state=0,class_weight='balanced').fit(R[tr],y[tr]).predict_proba(R[te])[:,1],y[te],.5)
json.dump(out,open(f'out{seed}.json','w'))
