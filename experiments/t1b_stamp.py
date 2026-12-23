"""T1-B: write the Slurm job ids and the GPU minutes actually used (from sacct) into results/t1/B_results.json.
Run (login node, seconds; system Python, WITHOUT env.sh, because sacct is not visible inside the PyTorch container):
    /usr/bin/python3 experiments/t1b_stamp.py <job id> <job id> ...
"""
import json, pathlib, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; f = ROOT / "results" / "t1" / "B_results.json"
jobs = {}
for j in sys.argv[1:]:
    out = subprocess.run(["sacct", "-j", j, "-X", "-n", "-P", "--format=JobID,JobName,ElapsedRaw,State"], capture_output=True, text=True).stdout.strip().split("|")
    jobs[j] = dict(name=out[1], seconds=int(out[2]), state=out[3])
R = json.load(open(f)); R["job_ids"] = jobs; R["gpu_minutes"] = round(sum(v["seconds"] for v in jobs.values()) / 60, 2)
json.dump(R, open(f, "w"), indent=1); print(R["gpu_minutes"], jobs)
