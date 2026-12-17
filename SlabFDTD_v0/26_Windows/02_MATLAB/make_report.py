"""Build a local file:// report, embedding the numeric series and no external resources."""
import argparse
import csv
import json
from pathlib import Path
import re

HOME=Path(__file__).resolve().parents[1]
KEYS=['uniform','three','ten','continuous']


def rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def build(name):
    if not re.fullmatch('[a-zA-Z0-9_-]+',name):
        raise ValueError("Batch name")
    p=HOME/'06_Validation'/'replay' if name=='replay' else HOME/'05_Results'/name/'analysis'
    diag=rows(p/'diagnostics.csv')[:3]
    d={'name':name,'keys':KEYS,'steps':[int(r['steps']) for r in diag],
       'duration':[float(r['duration_ns']) for r in diag],
       'spacing':[float(r['df_GHz']) for r in diag],
       'count':[int(r['valid_bins']) for r in diag]}
    for grid in ('common','dense'):
        g={}
        for key in KEYS:
            tab=rows(p/key/(grid+'.csv'))
            levels=[[r for r in tab if int(r['steps'])==n] for n in d['steps']]
            axis=[float(r['GHz']) for r in levels[0]]
            assert all([float(r['GHz']) for r in y]==axis for y in levels)
            if 'f' in g:
                assert axis==g['f']
            g['f']=axis
            g[key]={}
            for suffix in ['dB','deg']:
                # A single sequence for TM and one per length for each dimension.
                g[key][suffix]=[[round(float(row[col+'_'+suffix]),10) for row in y]
                                for col,y in [('TM',levels[0])]+[(c,y) for c in ['D2','D3'] for y in levels]]
        d[grid]=g
    t=(Path(__file__).with_name('windows.html')).read_text(encoding='utf-8-sig')
    assert t.count('__EMBED__')==1
    payload=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (p/'report.html').write_text(t.replace('__EMBED__',payload),encoding='utf-8')
    print('Report',p/'report.html',d['steps'],len(d['common']['f']),len(d['dense']['f']))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name',nargs='?',default='Z02_400k')
    build(cli.parse_args().name)
