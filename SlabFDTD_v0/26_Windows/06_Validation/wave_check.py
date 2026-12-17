"""Independent reference using the same interface recursion as Z01.
Functions profile, scattering and read originate in the previous audit_suite.py.
The older Case001 special-case is omitted because the long run is checked against Z01.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]



def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as z:
        for b in iter(lambda:z.read(1048576),b""):h.update(b)
    return h.hexdigest().upper()


def obj(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def data(f):
    return np.genfromtxt(f, names=True, delimiter=",", dtype=None, encoding="utf-8-sig",ndmin=1)


def check(test, label):
    if not test: raise ValueError(label)


def near(x,y,limit,tag):
    delta=float(np.max(np.abs(x-y)))
    check(np.isfinite(delta) and delta<=limit, f"{tag} failed, delta {delta}")
    return delta


def profile(file,refine=1):
    rows=np.loadtxt(file,delimiter=',',skiprows=1,ndmin=2,encoding="utf-8-sig")
    check(rows.shape[1]==5 and sum(rows[:,0])==150,'model shape')
    fields=[]
    # Integrate directly across each interval. Fractions run from the high-z end.
    for length,low,high,exponent,hz in rows:
        n=int(length)*refine
        s=np.linspace(0.,1.,n+1)
        ne=high+(low-high)*np.diff(s**(exponent+1))[::-1]*n/(exponent+1)
        fields.append(np.column_stack((ne,np.full(n,hz))))
    return np.vstack(fields)


def scattering(f,p):
    """Independent interface recursion from transmission side to incidence side.
    Includes all internal returns. Uses no ray shift. Vacuum phases cancel.
    """
    eps0=8.854187818e-12; k=2*np.pi*f*np.sqrt(4e-7*np.pi*eps0)
    D=.006813465
    unit=np.ones_like(f,dtype=complex)
    q0=np.sqrt(.5)
    zr=unit*q0
    R=unit*0;T=unit.copy()
    for ne,nu in p:    # add a new layer to the left of the current stack
        fp2=ne*(1.6e-19)**2/(eps0*9.11e-31*(2*np.pi)**2)
        eps=1-fp2/(f*(f-1j*nu))
        q=np.sqrt(eps-.5)
        z=q/eps
        r=(zr-z)/(zr+z)
        a=np.exp(-1j*k*q*(D/len(p)))
        den=1+r*R
        T=T*(1+r)*a/den
        R=(r+R)*a*a/den
        zr=z
    r=(zr-q0)/(zr+q0)
    return T*(1+r)/(1+r*R)*np.exp(1j*k*q0*D)


def read(folder,cfg,name):
    path=folder/name
    s=obj(path/'status.json')
    check(s['name']==name and s['state']=='complete' and s['exit_code']==0 and s['steps']==cfg['steps'],'bad status '+name)
    vac=(name=='vacuum')
    k=cfg['vacuum_input'] if vac else name
    check(s['exe_sha256']==cfg['sha256']['SlabFDTD.exe'],'different exe')
    check(s['input_sha256']==cfg['sha256'][k+'.csv']==sha(path/'model.csv'),'different model')
    r=path/'Rcs'
    for f,d in s['output_sha256'].items():check(sha(r/f)==d,'bad hash '+f)
    p=profile(path/'model.csv')
    if vac:p[:,0]=0
    d2=data(r/'d2_z.csv');d3=data(r/'slab_cells.csv');g=data(r/'yee_z.csv')
    for a,b in [(d2[:150],p),(d3,p)]:
        check(np.allclose(a['Ne_m3'],b[:,0],rtol=1e-12) and np.allclose(a['nu_Hz'],b[:,1],rtol=1e-12),'Z map')
    dt=.3125/(110e9*60*10)
    J=p[:,0]*(1.602e-19)**2/9.109e-31*np.exp(-np.pi*p[:,1]*dt)*dt
    check(np.allclose(d2['drive'][:150],J,rtol=1e-11,atol=1e-50),'2D drive')
    check(np.allclose(d2['decay'][:150],np.exp(-2*np.pi*p[:,1]*dt),rtol=1e-12),'2D decay')
    for comp in ['ex','ey','ez']:
        y=g[g['component']==comp];z=y['k_1based'];ex=(comp!='ez')
        inside=((z>=91+int(ex)) & (z<=241+int(ex)) & (not vac))
        check(np.array_equal(y['marker']==4,inside),'marker '+comp)
        check(np.array_equal(y['active_xy_points'],(90000+300*int(ex))*inside),'plane '+comp)
        ii=np.clip(z-92,0,149)
        check(np.allclose(y['ne_m3'],p[ii,0]*inside,rtol=1e-12),'Ne '+comp)
        check(np.allclose(y['nu_rads'],2*np.pi*p[ii,1]*inside,rtol=1e-12),'nu '+comp)
    t=np.loadtxt(r/'probe_data.txt',skiprows=5,encoding="utf-8-sig")
    n=cfg['steps']
    x=np.fromfile(r/'checkpoints.f64',dtype='<f8').reshape(n,40)
    a=np.fromfile(r/'aligned_BA.f64',dtype='<f8').reshape(n,2)
    check(np.array_equal(t[:,0],np.arange(1,n+1)) and t.shape==(n,41),'bad step or shape')
    near(x,t[:,1:],1e-12,'raw vs text')
    check(np.isfinite(x).all() and np.isfinite(a).all(),'non-finite')
    print(f"{name} {n} steps, mean Ne={p[:,0].mean():.8g}, elapsed={s['elapsed_s']:.1f}s. SHA256 and material grids OK")
    # Use the original text columns, not MATLAB-selected channel positions.
    return np.column_stack([-t[:,5],t[:,13],a[:,0]])
