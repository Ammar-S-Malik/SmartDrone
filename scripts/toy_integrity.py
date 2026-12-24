"""Synthetic test: do runs of consistent false map fixes fool the filter, and does
solution separation catch them? Invented noise levels; for design insight only."""
import numpy as np

AL = 100.0            # alert limit, metres
ALPHA = 0.01          # probability mass allowed outside the filter bound
AREA = 4000.0 ** 2    # search area for a false fix, square metres

def flight(rng,n=400,decoy=True):
    h=np.cumsum(rng.normal(0,.05,n)); step=50*np.c_[np.cos(h),np.sin(h)]; p=np.cumsum(step,0)
    b=np.deg2rad(rng.normal(0,1.)); c,s=np.cos(b),np.sin(b)
    od=step@np.array([[c,s],[-s,c]])*(1+rng.normal(0,.01))+rng.normal(0,.8,(n,2))
    z=np.full((n,2),np.nan); bad=np.zeros(n,bool); off=np.zeros((n,2))
    if decoy:                                  # aliased stretches: consistent wrong place
        for _ in range(3):
            a=rng.integers(40,n-40); L=rng.integers(5,25); t=rng.uniform(0,2*np.pi)
            off[a:a+L]=rng.uniform(120,500)*np.array([np.cos(t),np.sin(t)]); bad[a:a+L]=True
    iso=(rng.random(n)<.05)&~bad; off[iso]=rng.uniform(-2000,2000,(iso.sum(),2)); bad|=iso
    seen=rng.random(n)<.7; z[seen]=(p+off+rng.normal(0,8,(n,2)))[seen]
    q=np.where(bad,rng.normal(-.7,1.2,n),rng.normal(2,1,n))
    return p,od,z,q,bad
def fitlog(q,y):                               # P(false | quality) by logistic regression
    X=np.c_[q,np.ones_like(q)]; w=np.zeros(2)
    for _ in range(50):
        m=1/(1+np.exp(-X@w)); w+=np.linalg.solve((X.T*(m*(1-m)))@X+1e-6*np.eye(2),X.T@(y-m))
    return w
def kf(f):
    p,od,z,q,_=f; x=p[0]-od[0]; P=25.; out=[]
    for k in range(len(p)):
        x=x+od[k]; P+=2.
        if np.isfinite(z[k,0]):
            d=z[k]-x
            if d@d<9.21*(P+64): K=P/(P+64); x=x+K*d; P*=1-K
        out.append((np.linalg.norm(x-p[k]),np.sqrt(-2*np.log(ALPHA)*P)))
    return np.array(out)
def pf(f,w,rng,N=1500):
    p,od,z,q,_=f; X=p[0]-od[0]+rng.normal(0,5,(N,2)); hb=rng.normal(0,.02,N); sc=rng.normal(1,.012,N); W=np.full(N,1/N); out=[]
    for k in range(len(p)):
        hb+=rng.normal(0,.001,N); sc+=rng.normal(0,.0005,N); c,s=np.cos(hb),np.sin(hb); o=od[k]
        X=X+sc[:,None]*np.c_[c*o[0]-s*o[1],s*o[0]+c*o[1]]+rng.normal(0,1.5,(N,2))
        if np.isfinite(z[k,0]):
            e=np.clip(1/(1+np.exp(-(w[0]*q[k]+w[1]))),.01,.99)
            M=int(.03*N*(1-e)); j=rng.choice(N,M,replace=False)   # injection, low weight
            if M: X[j]=z[k]+rng.normal(0,8,(M,2)); W[j]=.02/N
            d2=((X-z[k])**2).sum(1)
            W=W*((1-e)*np.exp(-d2/128)/(2*np.pi*64)+e/AREA); W/=W.sum()
        m=W@X; r=np.linalg.norm(X-m,axis=1); i=np.argsort(r); cw=np.cumsum(W[i])
        out.append((*m,r[i][min(np.searchsorted(cw,1-ALPHA),N-1)]))
        if 1/(W@W)<N/2:
            j=np.searchsorted(np.cumsum(W),(np.arange(N)+rng.random())/N).clip(0,N-1); X,hb,sc=X[j],hb[j],sc[j]; W=np.full(N,1/N)
    return np.array(out)

def separation(f,o,Ws=(10,30,60),growth=.01):
    """Compare each estimate with older ones carried forward by odometry alone."""
    od=f[1]; X,PL=o[:,:2],o[:,2]; cs=np.cumsum(od,0); out=PL.copy()
    for W in Ws:
        for k in range(W,len(X)):
            dist=np.linalg.norm(od[k-W+1:k+1],axis=1).sum()
            gap=np.linalg.norm(X[k]-(X[k-W]+cs[k]-cs[k-W]))
            out[k]=max(out[k],gap+PL[k-W]+growth*dist)
    return out
def report(name,R):
    a=np.concatenate(R); e,P=a[:,0],a[:,1]
    print(f"{name:22s} median error {np.median(e):5.1f} m | HMI {100*((e>AL)&(P<=AL)).mean():5.2f}% | available {100*(P<=AL).mean():5.1f}%")

if __name__=="__main__":
    rng=np.random.default_rng(7)
    train=[flight(rng) for _ in range(20)]; test=[flight(rng) for _ in range(60)]
    seen=[np.isfinite(f[2][:,0]) for f in train]
    q=np.concatenate([f[3][s] for f,s in zip(train,seen)])
    y=np.concatenate([f[4][s] for f,s in zip(train,seen)]).astype(float)
    w=fitlog(q,y)
    runs=[pf(f,w,rng) for f in test]
    err=[np.linalg.norm(o[:,:2]-f[0],axis=1) for f,o in zip(test,runs)]
    report("gated Kalman",[kf(f) for f in test])
    report("particle filter",[np.c_[e,o[:,2]] for e,o in zip(err,runs)])
    report("+ solution separation",[np.c_[e,separation(f,o)] for e,f,o in zip(err,test,runs)])
