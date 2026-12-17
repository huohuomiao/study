"""Optional, read-only numerical audit of a finished MATLAB suite with NumPy.
From 06_Validation: python audit_suite.py Z01_100k
Use --through <tag> before full completion to check raw data up to a tag.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "00_Baseline"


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
    if n==100000 and (vac or (name=='three' and np.array_equal(p[:,0],np.repeat([3e19,3e18,3e17],50)) and (p[:,1]==2e9).all())):
        key='vacuum' if vac else 'plasma'
        for tag,v in [('checkpoints',x),('aligned_BA',a)]:
            base=np.fromfile(V1/f'{key}_{tag}.f64',dtype='<f8').reshape(v.shape)
            print(f"   vs Case001 {tag} max abs diff {np.max(abs(v-base)):.10g}")
    # Use the original text columns, not MATLAB-selected channel positions.
    return np.column_stack([-t[:,5],t[:,13],a[:,0]])


def audit(name,through):
    check(re.fullmatch('[A-Za-z0-9_-]+',name),'invalid name')
    folder=ROOT/'05_Results'/name
    cfg=obj(folder/'batch.json')
    for k,v in cfg['sha256'].items():
        check(sha(folder/'sources'/k)==v,'snapshot mismatch '+k)
    dt=.3125/(110e9*60*10);n=cfg['steps']
    freq=np.fft.rfftfreq(n,dt)
    j=np.flatnonzero((freq>=50e6)&(freq<=110e9));f=freq[j]
    v=read(folder,cfg,'vacuum')
    if through=='vacuum':return
    vf=np.fft.rfft(v,axis=0)[j]
    common=(abs(vf[:,1])>=np.max(abs(vf[:,1]))*.01)
    report=folder/'analysis'
    for key in cfg['models']:
        x=read(folder,cfg,key)
        tx=np.fft.rfft(x,axis=0)[j]/vf
        file=folder/key/'model.csv'
        coarse=profile(file)
        full=profile(file,32) if np.any(np.ptp(np.loadtxt(file,delimiter=',',skiprows=1,ndmin=2)[:,1:3],axis=1)>0) else coarse
        tm=scattering(f,full)
        ratios=np.column_stack([tx[:,0]/tm,tx[:,1]/tm,tx[:,1]/tx[:,0]])
        dB=20*np.log10(abs(ratios))
        ph=np.angle(ratios,deg=True)
        rms=lambda u:np.sqrt(np.mean(u[common]**2,axis=0))
        print('   RMSE [2D-TM,3D-TM,3D-2D] dB',rms(dB),'deg',rms(ph))
        if through:
            if key==through:return
            continue
        r=report/key
        t=data(r/'transmission.csv')
        near(t['GHz'],f/1e9,1e-10,'frequencies')
        check(np.array_equal(t['valid'],common),'reference selection')
        for col,u in enumerate(('D2','D3','aligned')):
            delta=near(tx[:,col],t[u+'_re']+1j*t[u+'_im'],1e-9,u+' FFT')
            print(f'   {u} complex FFT max abs diff {delta:.10g}')
        delta=near(tm,t['TM_re']+1j*t['TM_im'],1e-7,'recursive TM')
        print(f'   independently computed TM max abs diff {delta:.10g}')
        m=data(r/'metrics.csv')
        near(rms(dB),m['RMSE_dB'][:3],1e-6,'RMSE dB')
        near(rms(ph),m['RMSE_deg'][:3],1e-5,'RMSE phase')
        w=data(r/'frequency_diagnostic.csv')
        dense=data(r/'diagnostic_50MHz.csv')
        check(len(dense)==2200, 'dense sample count')
        near(dense['GHz'],np.arange(1,2201)*.05,1e-10,'50 MHz grid')
        dense_tm=scattering(dense['GHz']*1e9,full)
        near(20*np.log10(abs(dense_tm)),dense['TM_dB'],1e-6,'off-grid theory')
        for hz in [.05,15.65,30.25,47.25,49.25,110]:
            rec=dense[int(round(hz/.05))-1]
            wgt=np.exp(-2j*np.pi*hz*1e9*np.arange(n)*dt)
            ratios=(wgt@x[:,:2])/(wgt@v[:,:2])
            near(20*np.log10(abs(ratios)),np.array([rec['D2_dB'],rec['D3_dB']]),1e-7,'50 MHz direct check')
            phase=np.array([rec['D2_deg'],rec['D3_deg']])
            near(np.angle(ratios*np.exp(-1j*np.deg2rad(phase)),deg=True),0,1e-6,'50 MHz phase')
        print('   2200 theory samples and direct two-channel DFT at six selected frequencies OK')
        for hz in [.05,110]:
            rec=w[w['GHz']==hz][0]
            for count,label in [(n,'full'),(int(.75*n),'75pct')]:
                scale=np.exp(-2j*np.pi*hz*1e9*np.arange(count)*dt)
                value=20*np.log10(abs((scale@x[:count,:2])/(scale@v[:count,:2])))
                near(value,np.array([rec['D2_'+label+'_dB'],rec['D3_'+label+'_dB']]),1e-7,'boundary DFT')
    if through:raise ValueError('No such model')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('name',nargs='?',default='Z01_100k')
    arg.add_argument('--through',default='')
    args=arg.parse_args()
    audit(args.name,args.through)
    print('PASS',args.name,args.through or 'complete')
