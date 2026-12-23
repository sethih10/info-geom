"""T1-A, last step: add the Slurm job ids and the GPU minutes used to results/t1/A_results.json and A_results_4.json.
Run (login node, seconds; sacct is not visible from inside the Python environment, hence the pipe):
  sacct -j 4266101,4267086,4268223,4269281,4270377,4271361 -X -n -P -o jobid,jobname,elapsed,state | python experiments/t1a_jobs.py
GPU minutes = elapsed wall time of each job (one GPU per job).
"""
import json, pathlib, sys
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "t1"
PURPOSE = {"4266101": "grid stage 1", "4267086": "grid stages 2 and 3", "4268223": "rest of stage 3, stage 4 (reruns to convergence)",
           "4269281": "grid stage 5", "4270377": "final models (3 models x 3 seeds), test evaluation, precision, sanity checks",
           "4271361": "secondary: four-site models and their evaluation"}
jobs = []
for line in sys.stdin.read().split():
    j, name, el, state = line.split("|")
    h, m, s = map(int, el.split(":"))
    jobs.append(dict(job=int(j), name=name, purpose=PURPOSE.get(j), elapsed=el, state=state, gpu_minutes=round(h * 60 + m + s / 60, 2)))
tot = round(sum(x["gpu_minutes"] for x in jobs), 2)
for f in ("A_results.json", "A_results_4.json"):
    if (OUT / f).exists():
        r = json.load(open(OUT / f))
        r["jobs"], r["gpu_minutes_total_all_t1a_jobs"] = jobs, tot
        json.dump(r, open(OUT / f, "w"), indent=1)
print(json.dumps(jobs, indent=1), "total", tot)
