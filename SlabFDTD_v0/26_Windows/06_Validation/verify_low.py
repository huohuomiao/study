"""Read-only replay of low-frequency, peak and native-frequency tables."""
import csv
import numpy as np
from v0_signals import signals, BATCH, ROOT
from wave_check import data, check, profile, scattering, near

EXTRA=ROOT/'07_Docs'/'低频核验'
NAMES={'uniform':'均匀','three':'三层','ten':'十层','continuous':'连续'}
DT=.3125/(110e9*60*10)


def rows(file):
    with (EXTRA/file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))[1:]


def run():
    low=rows('低频逐频直接求和_含50MHz.csv')
    peaks=rows('最大误差及对应频点原值.csv')
    native=rows('透射系数_原生频点逐频原值.csv')
    check((len(native),len(peaks),len(low))==(1456,144,456),'row counts')
    v=signals('vacuum')[:,:2]
    axis=np.r_[.05,np.arange(1,19)*.528]
    cols=['TM_dB','D2_dB','D3_dB','TM_deg','D2_deg','D3_deg',
          'D2_minus_TM_dB','D3_minus_TM_dB','D2_minus_TM_deg','D3_minus_TM_deg',
          'TM_re','TM_im','D2_re','D2_im','D3_re','D3_im']
    for key,name in NAMES.items():
        x=signals(key)[:,:2]
        source=data(BATCH/'analysis'/key/'native.csv')
        same=[r for r in native if r[0]==name]
        check(len(same)==364 and len([r for r in same if r[3]=='是'])==156,'native rows')
        near(np.array([[r[1],r[2],*r[4:]] for r in same],float),
             np.column_stack([source[c] for c in ['steps','GHz',*cols]]),1e-10,'native data')
        for r,rec in zip(same,source):
            check((r[3]=='是')==(abs(rec['GHz']/2.112-round(rec['GHz']/2.112))<1e-9),'common mask')
        targets=[r for r in peaks if r[0]==name]
        check(len(targets)==36,'peak rows')
        for r in targets:
            z=source[source['steps']==int(r[1])]
            if r[2]=='共同52点':
                z=z[int(r[1])//100000-1::int(r[1])//100000]
            elif r[2]=='低于10GHz':
                z=z[z['GHz']<10]
            else:
                check(r[2]=='全部原生点','frequency selection')
            channel={'二维':'D2','三维':'D3'}[r[3]]
            unit=r[4]
            diff=z[channel+'_minus_TM_'+unit]
            j=int(np.argmax(abs(diff)))
            vals=[z['GHz'][j],abs(diff[j]),diff[j]]+[z[c+'_'+unit][j] for c in ('TM','D2','D3')]
            near(np.array(r[5:],float),vals,1e-8,'maximum error')
        tm=scattering(axis*1e9,profile(BATCH/key/'model.csv',32 if key=='continuous' else 1))
        high=0.
        for n in (100000,200000,300000,350000,375000,400000):
            block=[r for r in low if r[0]==name and int(r[1])==n]
            check(len(block)==19,'low-frequency rows')
            for j,(ghz,r) in enumerate(zip(axis,block)):
                wt=np.exp((-2j*np.pi*ghz*1e9*DT)*np.arange(n))
                z=(wt@x[:n])/(wt@v[:n])
                err=z[1]/tm[j]
                db=20*np.log10(abs(np.array([tm[j],*z,err])))
                vals=[ghz,*db[:3],np.angle(z[1],deg=True),db[3],np.angle(err,deg=True)]
                high=max(high,near(np.array(r[2:9],float),vals,1e-7,'low-frequency direct sum'))
                hits=ghz*1e9*DT*n
                check((r[-1]=='是')==(abs(hits-round(hits))<1e-9),'native frequency flag')
        print('PASS',key,'low-frequency max numeric delta',high)
    print('PASS 1456 native rows, 144 peak rows, 456 low-frequency rows')


if __name__=='__main__':
    run()
