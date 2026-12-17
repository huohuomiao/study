"""Lossless v0 decoder. Output columns are the six columns of read_scene.m's S.sig."""
from pathlib import Path
import hashlib
import numpy as np
from wave_check import ROOT, obj, sha, check

BATCH = ROOT / '05_Results' / 'Z02_400k'
KEYS = ('vacuum', 'uniform', 'three', 'ten', 'continuous')
COLS = ['B_D2_231','B_D3','B_D2_229p5','A_D2_231','A_D3','A_D2_229p5']


def signals(key):
    check(key in KEYS, 'unknown scene')
    m = obj(BATCH / 'signals_v0.json')
    check(m['format'] == 'SLAB_V0_U64D6_LE' and m['steps'] == 400000 and m['channels'] == COLS, 'signal layout')
    rec = m['records'][key]
    folder = BATCH / key
    src = folder / 'Rcs' / 'signals_v0.bin'
    run = obj(folder / 'status.json')
    cfg = obj(BATCH / 'batch.json')
    inp = (cfg['vacuum_input'] if key == 'vacuum' else key) + '.csv'
    check(run['state'] == 'complete' and run['exit_code'] == 0 and run['steps'] == 400000, key)
    check(run['exe_sha256'] == cfg['sha256']['SlabFDTD.exe'] == sha(BATCH/'sources/SlabFDTD.exe'), 'exe')
    check(run['input_sha256'] == cfg['sha256'][inp] == sha(folder/'model.csv'), 'model')
    check(all(run['output_sha256'][k] == h for k,h in rec['inputs'].items()), 'raw data provenance')
    for name in ('geometry.txt','d2_z.csv','slab_cells.csv','yee_z.csv'):
        check(sha(folder / 'Rcs' / name) == run['output_sha256'][name], name)
    check(sha(src).lower() == rec['packed_sha256'], 'packed digest ' + key)
    # Each unsigned sum wraps modulo 2^64. No floating point arithmetic here.
    planes = np.fromfile(src,dtype='u1').reshape(6,8,400000)
    a = planes.transpose(2,0,1).copy().view('<u8').reshape(400000,6)
    for _ in range(6):
        np.cumsum(a,axis=0,dtype=np.uint64,out=a)
    check(hashlib.sha256(a).hexdigest() == rec['sha256'], 'decoded digest ' + key)
    check(hashlib.sha256(a[:100000]).hexdigest() == rec['first100k'], 'Z01 prefix ' + key)
    a = a.view('<f8')
    check(np.isfinite(a).all(), 'nonfinite signals')
    return a


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Export interleaved six-channel little-endian doubles to a NEW folder.')
    parser.add_argument('directory',type=Path)
    target = parser.parse_args().directory
    target.mkdir(parents=True,exist_ok=False)
    for k in KEYS:
        signals(k).tofile(target / (k + '.f64'))
        print(k,400000,COLS)
