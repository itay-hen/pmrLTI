"""Exact ln P(x -> y; t) of the CpG model for short sequences (up to about 9 sites) with a sparse solver.
Usage: dna_exact_sparse.py file t kappa lambda [lambda ...]"""
import numpy as np, sys, math, scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
x,y=open(sys.argv[1]).read().split()[:2]; t=float(sys.argv[2]); kappa=float(sys.argv[3]); L=len(x)
code={'A':0,'C':1,'G':2,'T':3}; X=[code[c] for c in x]; Y=[code[c] for c in y]
pi=np.zeros(4)
for a in X+Y: pi[a]+=1
pi/=2*L
N=4**L; idx=np.arange(N); dig=[(idx>>(2*i))&3 for i in range(L)]
ix=sum(v<<(2*i) for i,v in enumerate(X)); iy=sum(v<<(2*i) for i,v in enumerate(Y))
for lam in map(float,sys.argv[4:]):
    rows=[];cols=[];vals=[]
    for i in range(L):
        a=dig[i]
        for b in range(4):
            m=a!=b; r=np.where((a^b)==2,kappa,1.0)*pi[b]
            cp=np.zeros(N,bool)
            if b==3 and i+1<L: cp|=(a==1)&(dig[i+1]==2)
            if b==0 and i>0: cp|=(a==2)&(dig[i-1]==1)
            r=np.where(cp,r*lam,r)
            rows.append((idx+((b-a)<<(2*i)))[m]); cols.append(idx[m]); vals.append(r[m])
    rows=np.concatenate(rows);cols=np.concatenate(cols);vals=np.concatenate(vals)
    A=sp.csr_matrix((vals,(rows,cols)),shape=(N,N)); A=A-sp.diags(np.asarray(A.sum(axis=0)).ravel())
    v=np.zeros(N); v[ix]=1; w=expm_multiply(t*A,v); print(lam, math.log(w[iy]), 'sum',w.sum(),flush=True)
