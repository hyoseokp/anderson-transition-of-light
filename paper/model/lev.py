import os,sys,time,math; import run as R,numpy as np,scipy.sparse as sp,scipy.linalg as sl,cubes as M,matrices as H
WS=[0,.5,1,1.5,2,2.5,3,4]; DE=np.array([-.3,0,.3]); C=2.
def one(a):
    L,i,k=a; fn=f'{R.W}/out/lev/{L}_{i}_{k}.npy'
    if os.path.exists(fn): return a
    R.use('D10'); pos,rod=M.cube(L,C/100,[11,L,i,2000]); A,S=M.matrices(pos,rod,L); A,S=((v+v.T)/2 for v in (A,S)); e=WS[k]*np.random.default_rng([52,L,i,2000]).normal(size=len(pos))/100; E=sp.diags((1+e)**2-1); A=(A+(E@S+S@E)/2).toarray(); S=S.toarray()
    u,gi,go=H.surface(pos,rod,L); s=abs(u).max(); al=M.AL0*(1+DE/100); o=[]
    for x in al:
        Q=M.lam(x)*S-A+0j; Q[np.diag_indices(len(pos))]+=1j*(gi+go); v=sl.solve(Q,(u/s).astype(complex),overwrite_a=True,check_finite=False,assume_a='gen'); o.append(math.log((go*abs(v)**2).sum()))
    np.save(fn,np.array(o)+2*math.log(s)+math.log(M.K0/(H.NA*L)**2)+M.ln_modes(L,al)); return a
if __name__=='__main__':
    from multiprocessing import Pool
    T=[(L,i,k) for L,n in ((8,200),(12,100),(16,48),(24,16)) for i in range(n) for k in range(len(WS))]; t0=time.time()
    with Pool(4) as p:
        for q,a in enumerate(p.imap_unordered(one,T)):
            if q%200==0 or q==len(T)-1: print(q+1,'/',len(T),a,round(time.time()-t0),'s',flush=True)
