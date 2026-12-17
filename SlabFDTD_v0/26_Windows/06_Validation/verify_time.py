"""Independent validation of prefix identity, frequencies, TM, spectra and window metrics."""
import argparse
import hashlib
import re
import numpy as np
from wave_check import ROOT, sha, obj, data, check, near, profile, scattering, read

OLD=ROOT/'00_Reference'/'Z01_100k'
DT=.3125/(110e9*60*10)
MODELS=['uniform','three','ten','continuous']
COLUMNS=['D2-TM','D3-TM','D3-D2']


def load_signals(b,cfg,key,replay):
    d=b/key
    ref=OLD/key
    saved=obj(ref/'status.json')
    new=obj(d/'status.json')
    check(new['exe_sha256']==saved['exe_sha256'] and new['input_sha256']==saved['input_sha256'],key)
    for f in ['geometry.txt','d2_z.csv','slab_cells.csv','yee_z.csv']:
        check(sha(d/'Rcs'/f)==saved['output_sha256'][f],f)
    if replay or ((b/'signals_v0.json').is_file() and not (d/'Rcs/checkpoints.f64').is_file()):
        from v0_signals import signals
        check(replay or b.name=='Z02_400k','Unexpected compact batch')
        a=signals(key)[:cfg['steps'],:3]
        print(key, 'v0 six-channel archive and 100k prefix checked')
        return a
    for f,w in [('checkpoints.f64',40),('aligned_BA.f64',2)]:
        with (d/'Rcs'/f).open('rb') as handle:
            prefix=handle.read(8*100000*w)
        check(hashlib.sha256(prefix).hexdigest().upper()==saved['output_sha256'][f],'prefix '+f)
    print(key, 'all 42 time series reproduce Z01, identical grid and material maps')
    check('3070' in new['gpu'],'GPU name changed')
    return read(b,cfg,key)


def db(t):return 20*np.log10(np.abs(t))
def phase(t):return np.angle(t,deg=True)
def rms(t):return np.sqrt((np.abs(t)**2).mean(axis=0))
def pairs(z,t):return np.column_stack((z[:,0]/t,z[:,1]/t,z[:,1]/z[:,0]))
def val(tab,k):return tab[k+'_re']+1j*tab[k+'_im']


def check_metrics(table,grid,n,z,tm):
    r=table[(table['steps']==n)&(table['grid']==grid)&(table['band']=='all')]
    check(np.array_equal(r['comparison'],COLUMNS) and all(r['bins']==len(tm)),'labels/bins')
    u=pairs(z,tm)
    near(r['RMSE_dB'],rms(db(u)),2e-6,'amplitude RMSE')
    near(r['RMSE_deg'],rms(phase(u)),2e-5,'phase RMSE')
    near(r['complex_RMSE'],rms(np.column_stack((z[:,0]-tm,z[:,1]-tm,z[:,1]-z[:,0]))),1e-8,'complex error')


def validate(b,folder,cfg,key,x,v,N):
    source=b/key/'model.csv'
    p=profile(source,32 if key=='continuous' else 1)
    nh=N[-1]
    bins=np.arange(1,int(np.floor(110e9*DT*nh))+1)
    f=bins/(DT*nh)
    dense=np.arange(1,2201)*50e6
    th=scattering(np.r_[f,dense],p)
    tm=th[:len(bins)];td=th[len(bins):]
    a=folder/key
    native=data(a/'native.csv')
    samples=data(a/'dense.csv')
    fixed=data(a/'common.csv')
    m=data(a/'metrics.csv');shift=data(a/'changes.csv');trend=data(a/'trends.csv')
    series=[]
    for n in N:
        j=bins[:int(np.floor(110e9*DT*n))]
        select=j*(nh//n)-1
        use=j[:len(bins)//4]*(n//N[0])-1
        window=native[native['steps']==n]
        z=np.fft.rfft(x[:n,:],axis=0)[j]
        v0=np.fft.rfft(v[:n,:],axis=0)[j]
        tr=z/v0
        mask=(abs(v0[:,1])>=abs(v0[:,1]).max()*.01)
        check(np.array_equal(window['valid'],mask) and np.all(mask[use]),'spectrum validity')
        near(window['GHz'],f[select]*1e-9,1e-9,'native grid')
        errors=[near(tr[:,i],val(window,col),1e-9,'native FFT '+col) for i,col in enumerate(('D2','D3','aligned'))]
        errtm=near(tm[select],val(window,'TM'),1e-7,'interface recursion')
        check_metrics(m,'native',n,tr[mask],tm[select][mask])
        y=tr[use];ref=tm[select[use]]
        w=fixed[fixed['steps']==n]
        near(w['GHz'],f[select[use]]*1e-9,1e-9,'common grid')
        near(y[:,:2],np.column_stack([val(w,'D2'),val(w,'D3')]),1e-9,'common spectra')
        check_metrics(m,'common',n,y,ref)
        series.append(pairs(y,ref))
        # Same records, arbitrary frequencies: direct summation does not use the padding FFT.
        grid=samples[samples['steps']==n]
        near(grid['GHz'],dense/1e9,1e-9,'50 MHz axis')
        near(val(grid,'TM'),td,1e-7,'fine TM reference')
        tt=np.column_stack((val(grid,'D2'),val(grid,'D3')))
        check_metrics(m,'dense',n,tt,td)
        dd=[]
        for g in [.05,.1,.5,2.1,4.2,15.65,30.25,38,44.35,46.45,47.25,48.6,50.7,52.8,105,110]:
            wgt=np.exp((-2j*np.pi*g*1e9*DT)*np.arange(n))
            ratio=(wgt@x[:n,:2])/(wgt@v[:n,:2])
            dd.append(near(ratio,tt[round(g*20)-1],1e-8,'dense direct sum'))
        print(f'   {n}: {len(j)} bins, {len(use)} fixed, native FFT max delta {max(errors):.4g}, TM {errtm:.4g}, 16 off-grid DFT checks {max(dd):.4g}')
    for i,j in [(0,1),(1,2),(0,2)]:
        s=shift[(shift['grid']=='common')&(shift['band']=='all')&(shift['from_steps']==N[i])&(shift['to_steps']==N[j])]
        r=series[j]/series[i]
        near(s['shift_RMS_dB'],rms(db(r)),1e-8,'window dB')
        near(s['shift_RMS_deg'],rms(phase(r)),1e-7,'window phase')
    k=trend[(trend['grid']=='common')&(trend['band']=='all')]
    for label,fn in [('amp',db),('phase',phase)]:
        # Take TM values for strict point counts to avoid round-off in the independent TM constants.
        u=[]
        for n in N:
            r=fixed[fixed['steps']==n]
            t=pairs(np.column_stack([val(r,'D2'),val(r,'D3')]),val(r,'TM'))
            u.append(abs(fn(t)))
        near(k[label+'_improved'],np.sum(u[2]<u[0],axis=0),0,'point count')
        near(k[label+'_strictly_down'],np.sum((u[2]<u[1])&(u[1]<u[0]),axis=0),0,'monotonic count')
    if (folder/'summary.csv').exists():
        top=data(folder/'summary.csv')
        sub=m[(m['grid']=='common')&(m['band']=='all')]
        for col in ['RMSE_dB','RMSE_deg','bins','steps']:
            near(top[col][top['model']==key],sub[col],1e-10,'aggregate table '+col)
    print('   PASS',key,'all windows, phase, amplitude, trend counts and window changes')


def run(name):
    replay=name=='replay'
    check(re.fullmatch('[a-zA-Z0-9_-]+',name),'batch name')
    b=OLD if replay else ROOT/'05_Results'/name
    folder=ROOT/'06_Validation'/'replay' if replay else b/'analysis'
    cfg=obj(b/'batch.json')
    check(cfg['steps']==(100000 if replay else 400000),'step count')
    n=cfg['steps']
    N=[n//4,n//2,n]
    for entry in obj(OLD.parent/'provenance.json'):
        check(sha(ROOT/entry['file']).lower()==entry['sha256'],'reference digest '+entry['file'])
    if not replay:
        check(cfg['sha256']==obj(OLD/'batch.json')['sha256'],'different input batch')
        for f,h in cfg['sha256'].items():check(sha(b/'sources'/f)==h,'run snapshot '+f)
    v=load_signals(b,cfg,'vacuum',replay)
    for k in MODELS:
        x=load_signals(b,cfg,k,replay)
        validate(b,folder,cfg,k,x,v,N)
    print('PASS',name,'complete')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name',nargs='?',default='Z02_400k')
    run(cli.parse_args().name)
