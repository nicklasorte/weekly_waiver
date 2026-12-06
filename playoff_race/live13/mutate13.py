"""Mutation check for live13: apply each mutant to a scratch copy of live13, regenerate
its CSVs there, and run tests/test_live13.py against it (LIVE13_DIR). Every mutant must be caught.
Run: python playoff_race/live13/mutate13.py"""
import os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE; REPO = os.path.dirname(os.path.dirname(HERE))
MUTANTS = {
 "M1 tiebreak flip (pf before wins)": ("    key = wins * 1e5 + pf", "    key = pf * 1e5 + wins"),
 "M2 Week 13 score left out of pf": ("        pf[:, idx[a]] += s[a]\n        pf[:, idx[b]] += s[b]\n", ""),
 "M3 no share scaling": ('            left = r["projected"] * sh', '            left = r["projected"]'),
 "M4 grid starts one step late": ("    t = START\n", "    t = START + STEP\n"),
 "M5 swapped matchup pair": ("MATCHUPS = [(11, 2), (10, 5),", "MATCHUPS = [(11, 5), (10, 2),"),
 "M6 D/ST double count restored": ('        if r["slot"] == "D/ST" and sh < 1:', '        if False:'),
 "M7 sd ignores points left": ("            sd = sd_full * np.sqrt(rem[k] / 110) if rem[k] > 0 else 0.0", "            sd = sd_full if rem[k] > 0 else 0.0"),
 "M8 ESPN override dropped": ("            act[k] = live\n            rem[k] = max(v - act[k], 0.0)", "            pass"),
}
res = []
for name, (old, new) in MUTANTS.items():
    d = f"{os.environ.get("TMPDIR", "/tmp")}/mut13/{re.sub(r'[^A-Za-z0-9]+', '_', name)}"
    shutil.rmtree(d, ignore_errors=True); shutil.copytree(SRC, d)
    p = f"{d}/upd13.py"; s = open(p).read()
    assert s.count(old) == 1, (name, s.count(old))   # mutant must match exactly once
    open(p, "w").write(s.replace(old, new))
    r1 = subprocess.run([sys.executable, "upd13.py"], cwd=d, capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_live13.py"], cwd=REPO,
                        env={**os.environ, "LIVE13_DIR": d}, capture_output=True, text=True)
    caught = r1.returncode != 0 or r2.returncode != 0
    failed = re.findall(r"FAILED \S+::(\w+)", r2.stdout)
    res.append((name, "caught" if caught else "MISSED", ", ".join(failed) or (r1.stderr.strip().splitlines() or [""])[-1][:60]))
for r in res: print(" | ".join(r))
n = sum(r[1] == "caught" for r in res)
print(n, "of", len(res), "caught")
sys.exit(0 if n == len(res) else 1)
