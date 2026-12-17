"""Verify a fresh SlabFDTD v0 release. Optional replay works on a new copy."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MAP = ROOT / 'audit' / 'SHA256SUMS.txt'
BATCHES = ('24_Case001/05_Results/Case001_100k', '25_Layers/05_Results/Z01_100k',
           '26_Windows/05_Results/Z02_400k')


def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def local(base, key):
    f = (base / key).resolve()
    if base not in f.parents:
        raise ValueError('Path outside directory: ' + key)
    return f


def verify():
    files = {}
    for line in MAP.read_text('utf-8-sig').splitlines():
        h, key = line.split('  ', 1)
        if key in files:
            raise ValueError('Duplicate file: ' + key)
        f = local(ROOT, key)
        if not f.is_file() or sha(f) != h:
            raise ValueError('Missing or changed: ' + key)
        files[key] = f
    if not files:
        raise ValueError('Empty manifest')
    print('PASS v0 SHA-256:', len(files), 'files', flush=True)
    return files


def make_copy(files, replay, raw_root):
    tasks = {}
    if raw_root:
        base = raw_root.resolve(strict=True)
        raw = json.loads((ROOT/'audit/raw_sources.json').read_text('utf-8-sig'))
        for key, record in raw.items():
            src = local(base, record['source'])
            if key in files or not src.is_file() or src.stat().st_size != record['bytes']:
                raise ValueError('Cannot restore: ' + str(src))
            tasks[key] = (src, record['sha256'])
    # Always write to a fresh work tree. Never modify a release or an original project.
    target = Path(tempfile.mkdtemp(prefix='v0_work_', dir=ROOT.parent)).resolve()
    print('Working directory:', target, flush=True)
    for key, f in files.items():
        if replay and any(key.startswith(b+'/analysis/') for b in BATCHES):
            continue
        dest = local(target, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    shutil.copy2(MAP, target/'audit'/'release_SHA256SUMS.txt')
    for key, (src, h) in tasks.items():
        dest = local(target, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with src.open('rb') as si, dest.open('xb') as so:
            shutil.copyfileobj(si, so, 2**20)
        if sha(dest) != h:
            raise ValueError('Wrong original file: ' + str(src))
    if tasks:
        print('PASS restored raw files:', len(tasks), flush=True)
    return target


def replay(folder, full):
    # No solver is called. MATLAB prints the analysis state in replay.log.
    calls = [
        "base=pwd",
        "cd(fullfile(base,'24_Case001','02_MATLAB'))",
        "analyze_case001('Case001_100k')",
    ]
    if full:
        calls.append("verify_case001('Case001_100k',true)")
    calls.extend([
        "cd(fullfile(base,'25_Layers','02_MATLAB'))",
        "validate_profiles", "reference_test", "analyze_layers('Z01_100k')",
        "cd(fullfile(base,'26_Windows','02_MATLAB'))",
        "R=time_windows('Z02_400k')", "assert(height(R.summary)==36)",
    ])
    subprocess.run(['matlab.exe','-wait','-nosplash','-nodesktop','-logfile',str(folder/'replay.log'),
                    '-batch',';'.join(calls)+';'], cwd=folder, check=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    def run(script, batch):
        subprocess.run([sys.executable, '-B', '-X', 'utf8', script, batch], cwd=folder, env=env, check=True)
    run('26_Windows/02_MATLAB/make_report.py', 'Z02_400k')
    run('26_Windows/06_Validation/verify_time.py', 'Z02_400k')
    if full:
        run('24_Case001/06_Validation/verify_probe_fft.py','Case001_100k')
        run('25_Layers/06_Validation/audit_suite.py','Z01_100k')
    # Read the expected hashes from the release, not the work tree.
    rows = json.loads((ROOT/'audit/replay_csv.json').read_text('utf-8-sig'))
    counts = [0,0,0]
    different = []
    for key, rec in rows.items():
        if rec['raw_only'] and not full:
            continue
        f = local(folder, key)
        if not f.is_file() or sha(f) != rec['sha256']:
            different.append(key)
        else:
            counts[rec['stage']-24] += 1
    print('Byte-identical CSVs for stages 24/25/26:', counts)
    if different:
        raise ValueError('Output differs. Check formatting and numerical tolerances on this host: ' + str(different))
    print('PASS v0 replay:', sum(counts), 'CSV files. Reports in', folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Recreate 24/25/26 results with MATLAB and NumPy.')
    parser.add_argument('--restore', type=Path, metavar='ORIGINAL_PARENT',
                        help='Copy the optional raw inputs from the original 24/25/26 folders into a fresh work tree.')
    args = parser.parse_args()
    files = verify()
    if args.replay or args.restore:
        target = make_copy(files, args.replay, args.restore)
        if args.replay:
            replay(target, bool(args.restore))
