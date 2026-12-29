"""The project's original two-input circuit and its original training rule (SGD, one sample at a time, MSE).

Exact numpy version of quantum_model.QuantumClassifier, with adjoint gradients for speed.
"""
import numpy as np
N=4; I=np.eye(2); Xp=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1]).astype(complex)
def on(m,q):
    o=np.eye(1)
    for k in range(N): o=np.kron(o,m if k==q else I)
    return o
def ctrl(m,a,b): return on(np.diag([1,0]),a)+on(np.diag([0,1]),a)@on(m,b)
P=[[on(Y,q),on(Z,q),on(Xp,q)] for q in range(N)]
crx=np.cos(np.pi/8)*np.eye(2)-1j*np.sin(np.pi/8)*Xp
def ent(l):
    U=np.eye(16,dtype=complex)
    for q in range(3): U=ctrl(Xp,q,q+1)@U
    if l%2==0:
        for q in (0,2): U=ctrl(Z,q,q+1)@U
    else: U=ctrl(crx,1,2)@U
    return U
E_=[ent(l) for l in range(2)]; O=on(Z,0)
def embed(X):
    X=np.atleast_2d(X); n=np.linalg.norm(X,axis=1); s=np.zeros((len(X),16),complex)
    s[:,0]=X[:,0]/n; s[:,4]=X[:,1]/n*np.exp(1j*np.pi*X[:,1]); return s
def unitary(w,L):
    U=np.eye(16,dtype=complex);k=0
    for l in range(L):
        for q in range(N):
            for a in range(3):
                U=np.cos(w[k]/2)*U-1j*np.sin(w[k]/2)*(P[q][a]@U);k+=1
        U=E_[l%2]@U
    return U
def prob(X,w,L):
    s=embed(X)@unitary(w,L).T; return (1-np.einsum('ij,jj,ij->i',s.conj(),O,s).real)/2
def grad(s,y,w,L):
    v=s;g=np.zeros_like(w);k=0
    for l in range(L):
        for q in range(N):
            for a in range(3):
                v=np.cos(w[k]/2)*v-1j*np.sin(w[k]/2)*(P[q][a]@v);k+=1
        v=E_[l%2]@v
    lam=O@v;p=(1-np.vdot(v,lam).real)/2
    for l in reversed(range(L)):
        v=E_[l%2].conj().T@v;lam=E_[l%2].conj().T@lam
        for q in reversed(range(N)):
            for a in reversed(range(3)):
                k-=1; g[k]=np.vdot(lam,P[q][a]@v).imag
                c,t=np.cos(w[k]/2),np.sin(w[k]/2)
                v=c*v+1j*t*(P[q][a]@v);lam=c*lam+1j*t*(P[q][a]@lam)
    return -(p - y) * g, p


def train(X, y, seed, layers=3, lr=0.01, epochs=5):
    rng = np.random.default_rng(seed)
    w = rng.uniform(0, 2 * np.pi, layers * N * 3)
    states = embed(X)
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            w -= lr * grad(states[i], y[i], w, layers)[0]
    return w
