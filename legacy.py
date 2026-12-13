"""Run the study computations using repository-relative, prepared inputs."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MINE = ROOT / "models/mine"
COAL = ROOT / "models/coal"
THERMAL = ROOT / "models/thermal"

def build():
    for model in (MINE, COAL, THERMAL):
        for name in ("results", "cache", "logs", "qa"):
            (model / name).mkdir(exist_ok=True)
    src = MINE / "src/dispatch.c"
    lib = MINE / "cache/libdispatch.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([os.environ.get("CC","cc"), "-O3", "-shared", "-fPIC", str(src), "-lm", "-o", str(lib)],check=True)

def run(script,*arguments):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS","ARROW_NUM_THREADS"):
        env[key] = "1"
    print(f"Running {script.relative_to(ROOT)}",flush=True)
    subprocess.run([sys.executable,str(script),*arguments],cwd=ROOT,env=env,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['check','mine','coal','thermal','hydrology','impact','queue','screen','all'])
    name=p.parse_args().stage
    build()
    if name in ('check','screen','all'):
        run(ROOT/'analysis'/'screening.py')
    if name in ('mine','all'):
        for script in ('run_global.py','analyze_results.py','run_coal.py'):
            run(MINE/'src'/script)
    if name in ('coal','all'):
        if not (MINE/'results/coal_703_scenarios.parquet').exists() or not (MINE/'results/global_site_scenarios.parquet').exists():
            p.error('Run the mine stage first; its outputs are used to cross-check the coal comparator.')
        for script in ('run_scenarios.py','analyze_results.py'):
            run(COAL/'src'/script)
    if name in ('thermal','all'):
        for script in ('run_thermal.py','thermal_refinement.py','thermal_redundancy.py'):
            run(THERMAL/'src'/script)
    if name in ('hydrology','all'):
        run(THERMAL/'src'/'hydrology.py')
    if name in ('queue','all'):
        run(ROOT/'analysis'/'interconnection.py')
    if name in ('impact','check','all'):
        run(ROOT/'analysis'/'impacts.py', *(['--recalculated'] if name=='all' else []))
    if name in ('check','all'):
        run(ROOT/'analysis'/'verify.py', *(['--full'] if name=='all' else []))

if __name__ == '__main__':
    main()
