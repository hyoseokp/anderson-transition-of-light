"""python run.py KEY DEFECTS RC R3 'L:c:count[:first],...' -> out/KEY.npz-like files per cube: lng[defect, detuning]"""
import os,sys,math,time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
W=os.path.dirname(os.path.abspath(__file__)); os.environ['D_TAB']=W+'/lib/D10.npz'; sys.path.insert(0,W+'/lib')
import numpy as np,scipy.sparse as sp,scipy.linalg as sl; from scipy.spatial import cKDTree; import matrices as H,cubes as M
ND=dict(D10=1.,D15=1.5,D20=2.,D25=2.5); DEL=np.array([-.6,-.4,-.3,-.2,-.1,0,.1,.2,.3,.4,.6]); TB={}
def use(d):
    if d not in TB:
        with np.load(f'{W}/lib/{d}.npz') as z: TB[d]={k:z[k] for k in z if k in('al0','rmax','r','look','A2','S2','F','shared_ii','shared_ij','u','Gamma_left','Gamma_right')}
    H._C.clear(); H._C.update(TB[d]); H.N2=1+3.6**2-ND[d[:3]]**2; M.AL0=float(TB[d]['al0']); M.L0=float(H.lam_of(M.AL0)); M.K0=math.sqrt(M.L0)
def lcao(pos,rod,L,rc,r3,Mf=16):      # conv.py: all lateral images within the cut-off
    t=H.tables(); n=len(pos); P=np.round(pos*20-2.5*H.SG[rod]).astype(int); s=np.array([[a,b,0] for a in (-1,0,1) for b in (-1,0,1)]); q=(pos[None]+L*s[:,None]).reshape(-1,3); PQ=(P[None]+20*L*s[:,None]).reshape(-1,3); jj=np.tile(np.arange(n),9)
    m=cKDTree(pos).sparse_distance_matrix(cKDTree(q),rc+1e-6,output_type='coo_matrix'); i,k=m.row,m.col; o=m.data>1e-6; i,k=i[o],k[o]; j=jj[k]
    d=(PQ[k]-P[i])*H.SG[rod[i]]; assert (d%10==0).all(); d//=10; h=t['look'].shape[1]//2; r=t['look'][rod[i]^rod[j],d[:,0]+h,d[:,1]+h,d[:,2]+h]; assert (r>=0).all()
    c=lambda v,a=slice(None):sp.csr_matrix((v,(j[a],i[a])),(n,n)); u=t['r'][r]<=r3; F=H.blocks(t['F'][r[u]][:,None,:Mf],j[u],i[u],n); X=(H.N2-1)*(F@F.T); e=t['r'][r]<.36; X=X+c(np.full(e.sum(),float(t['shared_ij'])),e)+sp.diags(np.bincount(i[e],minlength=n)*float(t['shared_ii']))
    near=((c(np.ones(len(i)))+sp.identity(n))>0).astype(float); I=sp.identity(n,format='csr'); A=(I+c(t['A2'][r])).tocsr(); S=(I+c(t['S2'][r])-X.multiply(near)).tocsr(); return (A+A.T)/2,(S+S.T)/2
def lng(d,pos,rod,L,rc,r3,full=False):
    use(d); A,S=lcao(pos,rod,L,rc,r3); al=M.AL0*(1+DEL/100); u,gi,go=H.surface(pos,rod,L); s=abs(u).max(); A,S=A.toarray(),S.toarray(); o=[]; psi=[]
    for x in al:
        Q=M.lam(x)*S-A+0j; Q[np.diag_indices(len(pos))]+=1j*(gi+go); v=sl.solve(Q,(u/s).astype(complex),overwrite_a=True,check_finite=False,assume_a='gen'); o.append(math.log((go*abs(v)**2).sum())); psi.append(abs(v)**2*s*s)
    y=np.array(o)+2*math.log(s)+math.log(M.K0/(H.NA*L)**2)+M.ln_modes(L,al); return (y,np.array(psi)) if full else y
def one(a):
    key,D,rc,r3,L,c,i=a; fn=f'{W}/out/{key}/{L}_{c:g}_{i}.npy'
    if not os.path.exists(fn): pos,rod=M.cube(L,c/100,[11,L,i,int(round(1000*c))]); np.save(fn,np.array([lng(d,pos,rod,L,rc,r3) for d in D]))
    return a
if __name__=='__main__':
    from multiprocessing import Pool
    key,D,rc,r3=sys.argv[1],sys.argv[2].split(','),float(sys.argv[3]),float(sys.argv[4]); os.makedirs(f'{W}/out/{key}',exist_ok=True); T=[]
    for s in sys.argv[5].split(','): v=s.split(':'); T+=[(key,D,rc,r3,int(v[0]),float(v[1]),i) for i in range(int(v[2]))]
    t0=time.time()
    with Pool(4) as p:
        for k,a in enumerate(p.imap_unordered(one,T)):
            if k%200==0 or k==len(T)-1: print(k+1,'/',len(T),a[4:],round(time.time()-t0),'s',flush=True)
