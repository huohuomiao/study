"""Optional independent Case001 audit. Only needs Python 3 + NumPy, no GPU.
Run after analyze_case001:  python verify_probe_fft.py Case001_100k
For the historical reanalysis:  python verify_probe_fft.py historical
This file reads results only. The reference simulation is still the CUDA pair.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E03 = ROOT / "00_Original" / "MATLAB"


def sha(file):
    digest = hashlib.sha256()
    with file.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def compare(tag, x, ref, tol):
    diff = float(np.max(np.abs(x - ref)))
    print(f"{tag} max abs diff = {diff:.10g}")
    if not np.isfinite(diff) or diff > tol:
        raise ValueError(tag)


def tm_at_fixed_position(freq):
    """Normalize TM impedance to vacuum, with no lateral ray phase."""
    e0, m0, theta_cos = 8.854187818e-12, 4*np.pi*1e-7, np.sqrt(0.5)
    k0 = 2*np.pi*freq*np.sqrt(e0*m0)
    d = .006813465/3
    mat = np.repeat(np.eye(2, dtype=complex)[None, :, :], len(freq), axis=0)
    # Here layers are traversed from incidence to transmission.
    for ne in (3e17, 3e18, 3e19):
        fp2 = ne*(1.6e-19)**2/(e0*9.11e-31*(2*np.pi)**2)
        eps = 1 - fp2/(freq*(freq - 1j*2e9))
        q = np.sqrt(eps - 0.5)
        z = q/(eps*theta_cos)
        a = q*k0*d
        layer = np.empty_like(mat)
        layer[:, 0, 0] = layer[:, 1, 1] = np.cos(a)
        layer[:, 0, 1] = 1j*z*np.sin(a)
        layer[:, 1, 0] = 1j*np.sin(a)/z
        mat = mat @ layer
    return 2*np.exp(1j*k0*3*d*theta_cos)/np.sum(mat, axis=(1, 2))


def read_table(path):
    return np.genfromtxt(path, names=True, delimiter=',', encoding='utf-8-sig')


def audit(name):
    if not re.fullmatch('[A-Za-z0-9_-]+', name):
        raise ValueError('Invalid run name')
    history = (name == 'historical')
    case = ROOT / ('06_Validation/E03_replay' if history else '05_Results/'+name)
    result = case / 'analysis'
    info = json.loads((result/'summary.json').read_text(encoding='utf-8-sig'))
    if (info['name'], info['history'], info['N'], info['peak_Ne_m3'], info['nu_Hz']) != (name, history, 100000, 3e19, 2e9):
        raise ValueError('Only the nominal Case001 100k data are comparable to E03')
    if not history:
        with (case/'source_hashes.csv').open(encoding='utf-8-sig') as file:
            hashes = {row['file']: row['Hash'].lower() for row in csv.DictReader(file)}
        for file, expected in hashes.items():
            if expected != sha(case/'sources'/file):
                raise ValueError('Source snapshot changed '+file)
        print(f"Verified {len(hashes)} files in the CUDA snapshot")
    raw = []
    for scene, filename in [('plasma', 'probe_data等离子体(1).txt'), ('vacuum', 'probe_data 无等离子体.txt')]:
        archived = np.loadtxt(E03 / filename, skiprows=5, encoding='utf-8-sig')
        if history:
            values = archived[:, 1:]
        else:
            folder = case/scene
            status = json.loads((folder/'status.json').read_text(encoding='utf-8-sig'))
            txt = folder/'Rcs'/'probe_data.txt'
            if (status['state'], status['exit_code'], status['steps']) != ('complete', 0, 100000):
                raise ValueError('Status check '+scene)
            if (status['probe_sha256'].lower() != sha(txt) or
                status['input_sha256'].lower() != sha(folder/'case.in') or
                status['input_sha256'].lower() != hashes['case.in'] or
                status['exe_sha256'].lower() != hashes['TF23D.exe']):
                raise ValueError('SHA256 check '+scene)
            values = np.fromfile(folder/'Rcs'/'checkpoints.f64', dtype='<f8').reshape(100000, 40)
            tab = np.loadtxt(txt, skiprows=5, encoding='utf-8-sig')
            compare(scene+' steps', tab[:, 0], np.arange(1, 100001), 0)
            compare(scene+' raw vs TXT', values, tab[:, 1:], 1e-12)
            print(scene+' all 40 signals vs historical max abs =', np.max(np.abs(values-archived[:, 1:])))
        if values.shape != (100000, 40) or not np.isfinite(values).all():
            raise ValueError('Invalid data')
        raw.append(values[:, [4, 12]])  # columns 6 and 14 in the original 41-column text
    dt = .3125/(110e9*60*10)
    i = np.arange(1, 53)
    freq = i/(dt*100000)
    # DC mean removal cancels at nonzero native bins.
    tx = np.fft.rfft(raw[0], axis=0)[i]/np.fft.rfft(raw[1], axis=0)[i]
    t = read_table(result/'transmission.csv')
    old = read_table(E03/'三维0度极化_透射系数结果.csv')
    compare('native GHz', t['GHz'], freq/1e9, 1e-10)
    for j, key in enumerate(('D2', 'D3')):
        compare(key+' FFT vs MATLAB', tx[:, j], t[key+'_re']+1j*t[key+'_im'], 1e-10)
    tg = t['theory_re']+1j*t['theory_im']
    compare('TM fixed-point matrix vs historical theory routine', tm_at_fixed_position(freq), tg, 1e-8)
    historical = 10**(old['theory_tm_db']/20)*np.exp(1j*np.deg2rad(old['theory_phase_wrapped_deg']))
    compare('TM MATLAB vs E03', tg, historical, 1e-10)
    ratios = np.column_stack([tx[:, 0]/historical, tx[:, 1]/historical, tx[:, 1]/tx[:, 0]])
    db = 20*np.log10(abs(ratios))
    deg = np.angle(ratios, deg=True)
    metrics = read_table(result/'metrics.csv')
    if not np.all(t['valid_E03']==1) or len(t)!=52:
        raise ValueError('Unexpected frequency selection')
    for tag, y in [('amplitude_RMSE_dB', db), ('phase_RMSE_deg', deg)]:
        rmse = np.sqrt(np.mean(y*y, axis=0))
        print(tag, '[2D/TM, 3D/TM, 3D/2D]', np.array2string(rmse, precision=11))
        compare('Recomputed '+tag, rmse, metrics[tag], 1e-9)
    diagnostic = read_table(result/'frequency_diagnostic.csv')
    for ghz in (.05, 110):
        row = diagnostic[diagnostic['GHz']==ghz][0]
        for field, length in [('D3_75pct_dB',75000), ('D3_full_dB',100000)]:
            w = np.exp(-2j*np.pi*(ghz*1e9)*dt*np.arange(length))
            value = 20*np.log10(abs((w@raw[0][:length,1])/(w@raw[1][:length,1])))
            compare(f'{ghz}GHz {field}', value, row[field], 1e-8)
    print('PASS:', name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', nargs='?', default='Case001_100k')
    audit(parser.parse_args().name)
