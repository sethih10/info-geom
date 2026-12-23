"""T1-A, steps 1 to 4: the tuning grids on validation (seed 0). Protocol: notes/PREREG.md (T1-A).
  stage 1: 18 settings for (b) and for (c), 12 for (a), from t1a_lib.SPACE;
  stage 2: 12 more settings per model from t1a_lib.SPACE2 (ranges moved towards the best region of stage 1);
  stage 3: 6 one-factor moves from the best setting of stages 1 and 2.
  stage 4: every setting that reached the cap of 300 epochs while still improving is run again from the start with a
           cap of 1500 epochs, so that each validation score in the grid is that of a converged run (the 300-epoch
           result is kept in the file under "run_300"). No new settings.
  stage 5: 6 more moves from the best setting of stages 1 to 4 (t1a_lib.stage5), cap 1500 epochs.
           Total: (b) 42, (c) 42, (a) 36.
Each finished setting is one file results/t1/A_grid/<name>.json, so a step can be repeated until complete.
Run (GPU, restartable):   sbatch experiments/t1a_grid.sbatch 1    then    sbatch experiments/t1a_grid.sbatch 23
                          then    sbatch experiments/t1a_grid.sbatch 34   (repeat until the log says "stage 4: nothing left")
                          then    sbatch experiments/t1a_grid.sbatch 5    (repeat until 6 *_s5_* per model)
The sbatch file starts several workers of:  python experiments/t1a_grid.py --stage N --minutes M
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1a_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--stage", type=int, default=1)
ap.add_argument("--minutes", type=float, default=13.0)
ap.add_argument("--smoke", action="store_true")      # one epoch per setting, nothing saved
args = ap.parse_args()
t_start = time.time()
deadline = t_start + 60 * args.minutes
dev = "cuda" if torch.cuda.is_available() else "cpu"
task = L.Task(nmax=3, device=dev)
G = L.OUT / "A_grid"; G.mkdir(parents=True, exist_ok=True)

if args.stage == 1:
    per = {k: L.stage1(k) for k in "bca"}
elif args.stage == 2:
    per = {k: L.stage2(k) for k in "bca"}
elif args.stage == 3:
    per = {k: L.stage3(k, L.select_base_for_stage3(k)["cfg"]) for k in "bca"}
elif args.stage == 5:
    per = {k: L.stage5(k, L.select_base_for_stage5(k)["cfg"]) for k in "bca"}
else:
    per = {k: [dict(name=r["name"], kind=k, cfg=r["cfg"], moved=r.get("moved"), old=r) for r in L.load_grid(k, stages=(1, 2, 3))
               if not r["stopped_early"] and r.get("max_epochs", L.MAX_EPOCHS_GRID) < L.MAX_EPOCHS_LONG] for k in "bca"}
    if not any(per.values()):
        print("stage 4: nothing left", flush=True)
todo = [s for i in range(max(map(len, per.values()))) for k in per for s in per[k][i:i + 1]]     # interleave the models


def log(msg):
    print(f"[{os.getpid()} {time.time() - t_start:5.0f}s] {msg}", flush=True)


for s in todo:
    out, lock = G / f"{s['name']}.json", G / f"{s['name']}.lock"
    if out.exists() and args.stage != 4:
        continue
    if args.stage == 4:                                             # finished by another worker in the meantime
        cur = json.load(open(out))
        if cur["stopped_early"] or cur.get("max_epochs", L.MAX_EPOCHS_GRID) >= L.MAX_EPOCHS_LONG:
            continue
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))            # another worker has it otherwise
    except FileExistsError:
        continue
    try:
        log(f"{s['name']} {s['cfg']}")
        torch.manual_seed(0)
        model = L.build(s["kind"], task, s["cfg"]).to(dev)
        if args.smoke:
            r = L.train(model, task, s["cfg"], 0, max_epochs=1, log=log)
            log(f"   smoke val {r['best_val']:.3f} params {r['params']} {r['seconds']}s")
            continue
        if args.stage >= 4:
            r = L.train(model, task, s["cfg"], 0, max_epochs=L.MAX_EPOCHS_LONG, deadline=deadline, log=log, resume=G / f"{s['name']}.resume.pt")
        else:
            r = L.train(model, task, s["cfg"], 0, max_epochs=L.MAX_EPOCHS_GRID, deadline=deadline, log=log)
        if r is None:
            log("   out of time, " + ("state saved, to be continued" if args.stage >= 4 else "not saved"))
            break
        stage = s["old"]["stage"] if args.stage == 4 else args.stage
        r.update(name=s["name"], kind=s["kind"], cfg=s["cfg"], seed=0, stage=stage, moved=s.get("moved"), job=os.environ.get("SLURM_JOB_ID"))
        if args.stage == 4:
            r["run_300"] = s["old"]
        tmp = G / f"{s['name']}.tmp{os.getpid()}"
        json.dump(r, open(tmp, "w")); os.replace(tmp, out)
        log(f"   done val {r['best_val']:.4f} @ep {r['best_epoch']} of {r['epochs_run']} params {r['params']} {r['seconds']}s")
    finally:
        os.unlink(lock)
log("worker finished")
