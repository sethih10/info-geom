"""T1-A, step 3: train the selected setting of one model with one seed and save the weights.
The selected setting of (a), (b), (c) is the one with the lowest validation score in results/t1/A_grid (36, 42, 42 settings).
Run (GPU):  sbatch experiments/t1a_final.sbatch      (trains a, b, c with seeds 0, 1, 2 in parallel, then runs t1a_eval.py)
One model:  python experiments/t1a_final.py --model b --seed 0
Output: results/t1/A_ckpt/<model>_seed<seed>.pt and .json (validation curve). The test set is not read here.
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1a_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["a", "b", "c"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=11.0)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
C = L.OUT / "A_ckpt"; C.mkdir(parents=True, exist_ok=True)
out = C / f"{args.model}_seed{args.seed}"
if out.with_suffix(".json").exists():
    sys.exit(0)
sel = L.select(args.model, L.N_TOTAL[args.model])
task = L.Task(nmax=3, device=dev)
torch.manual_seed(args.seed)
model = L.build(args.model, task, sel["cfg"]).to(dev)
r = L.train(model, task, sel["cfg"], args.seed, max_epochs=L.MAX_EPOCHS_LONG, deadline=time.time() + 60 * args.minutes,
            resume=out.with_suffix(".resume.pt"), log=lambda m: print(f"[{args.model} seed {args.seed}] {m}", flush=True))
if r is None:
    sys.exit(f"[{args.model} seed {args.seed}] out of time: state saved, run the same command again")
r.update(kind=args.model, seed=args.seed, cfg=sel["cfg"], selected_from=sel["name"], grid_val_of_selected=sel["best_val"],
         job=os.environ.get("SLURM_JOB_ID"))
torch.save(dict(state=model.state_dict(), cfg=sel["cfg"], kind=args.model, seed=args.seed), out.with_suffix(".pt"))
json.dump(r, open(out.with_suffix(".json"), "w"))
print(f"[{args.model} seed {args.seed}] val {r['best_val']:.4f} @ep {r['best_epoch']} of {r['epochs_run']} "
      f"(grid run of this setting: {sel['best_val']:.4f}) params {r['params']}", flush=True)
