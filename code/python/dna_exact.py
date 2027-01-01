import numpy as np, itertools, sys, math
from scipy.linalg import expm
def model(x,y,t,kappa,lam):
    L=len(x); code={'A':0,'C':1,'G':2,'T':3}; X=[code[c] for c in x]; Y=[code[c] for c in y]
    pi=np.zeros(4)
    for a in X+Y: pi[a]+=1
    pi/=2*L
    idx=lambda s: sum(v*4**i for i,v in enumerate(s))
    N=4**L; A=np.zeros((N,N))
    for s in itertools.product(range(4),repeat=L):
        j=idx(s)
        for i in range(L):
            a=s[i]
            for b in range(4):
                if b==a: continue
                r=pi[b]*(kappa if (a^b)==2 else 1)
                if (a==1 and b==3 and i+1<L and s[i+1]==2) or (a==2 and b==0 and i>0 and s[i-1]==1): r*=lam
                s2=list(s); s2[i]=b; A[idx(s2),j]+=r; A[j,j]-=r
    return math.log(expm(t*A)[idx(Y),idx(X)])
if __name__=="__main__":
    x,y=open(sys.argv[1]).read().split()[:2]; t=float(sys.argv[2]); k=float(sys.argv[3])
    for lam in map(float,sys.argv[4:]): print(lam, model(x,y,t,k,lam))
