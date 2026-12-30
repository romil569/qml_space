import sys,time,logging; sys.path.insert(0,'.')
logging.disable(logging.CRITICAL)
import numpy as np, quantum_model as qm
from physics import OrbitalMechanics
c=qm.QuantumClassifier(); q=qm.QuantumSVM()
rng=np.random.default_rng(0); X=rng.normal(size=(6,2))
t=time.time(); g=qm.qml.grad(c._loss_fn,argnum=1)
for i in range(20): gr=g(X[i%6],c.weights,1)
print('grad s',(time.time()-t)/20, 'grad norm',np.linalg.norm(gr))
# does scaling the input radius matter? wire usage
f=lambda x:float(c.quantum_circuit(np.array(x),c.weights))
print('same angle, radius 1 vs 1.0001:',f([1,.5]),f([1.0001,.50005]))
print('flip sign x:',f([1,.5]),f([-1,-.5]))
src=open('quantum_model.py').read().replace('[0]*self.n_qubits)','[0]*self.n_qubits, wires=range(self.n_qubits))'); ns={'__name__':'patched'}; exec(src,ns); q=ns['QuantumSVM']()
t=time.time();K=q.quantum_kernel(X,X);print('kernel s/entry',(time.time()-t)/36)
print('kernel diag',np.diag(K).round(3),'max asym',abs(K-K.T).max().round(3),'min eig',np.linalg.eigvalsh((K+K.T)/2).min().round(4))
# labels = noise?
p=OrbitalMechanics(); pos,lab=p.generate_kaggle_orbits('sample_satellite_data.csv','mixed')
P=pos; m=1e18
for i in range(4):
  for j in range(i+1,4): m=min(m,np.linalg.norm(P[i]-P[j],axis=1).min())
r=np.linalg.norm(P[0],axis=1); rule=(abs(r-r.mean())>2*r.std()).astype(int)
print('CSV: positives',lab.sum(),'closest inter-sat m',round(m),'radius std m',r.std().round(2),'labels==radius rule',(rule==lab).all())
for s in range(6):
  np.random.seed(s); pp,l=p.generate_satellite_orbits(); 
  mm=min(np.linalg.norm(pp[i]-pp[j],axis=1).min() for i in range(4) for j in range(i+1,4))
  print('synthetic seed',s,'positives',l.sum(),'closest km',round(mm/1e3))
