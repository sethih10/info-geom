"""T0-a: reproduce the M0 acceptance table with two solvers. Run: python experiments/t0_m0_table.py"""
import json, pathlib, sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
from test_m0 import CASES
from mbo import style
from mbo.projection import decompose, uniform_on

out = pathlib.Path(__file__).resolve().parents[1] / "results" / "t0"
out.mkdir(parents=True, exist_ok=True)
rows = []
for name, shape, support, total, expected in CASES:
    P = uniform_on(support, shape)
    tg, bg, _ = decompose(P, method="grad")
    ti, bi, _ = decompose(P, method="ipf", sweeps=5000)
    rows.append(dict(case=name, sites=len(shape), states=shape[0], total_expected=float(total),
                     total=tg, expected={k: float(v) for k, v in expected.items()},
                     grad=bg, ipf=bi,
                     max_err_grad=max(abs(bg[k] - v) for k, v in expected.items()),
                     max_err_ipf=max(abs(bi[k] - v) for k, v in expected.items())))
    print(f"{name:32s} total {tg:.4f} (exp {total:.4f})  grad {[round(bg[k],4) for k in sorted(bg)]}  "
          f"ipf {[round(bi[k],4) for k in sorted(bi)]}")
json.dump(rows, open(out / "m0_table.json", "w"), indent=1)

style.use()
fig, ax = plt.subplots(figsize=(6.4, 3.0))
y = np.arange(len(rows))[::-1]
for yi, r in zip(y, rows):
    two = max(r["grad"][2], 0)
    hi = max(sum(v for k, v in r["grad"].items() if k > 2), 0)
    ax.barh(yi, two, color=style.PAIR, height=0.55, edgecolor="white", linewidth=1.5)
    ax.barh(yi, hi, left=two, color=style.HIGHER, height=0.55, edgecolor="white", linewidth=1.5)
    ax.text(two + hi + 0.05, yi, f"{two + hi:.3f} bits", va="center", color=style.INK2, fontsize=8)
ax.set_yticks(y, [f"{r['case']}  ({r['sites']}×{r['states']})" for r in rows])
ax.set_xlabel("dependence among sites, KL(P ‖ P⁽¹⁾), bits")
ax.set_xlim(0, 3.7); ax.grid(axis="y", visible=False)
ax.barh([np.nan], [np.nan], color=style.PAIR, label="two-body"); ax.barh([np.nan], [np.nan], color=style.HIGHER, label="three-body and above")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("M0 toy targets: where the dependence sits, by interaction order")
fig.savefig(out / "fig_m0_orders.png")
print("worst error (bits): grad", max(r["max_err_grad"] for r in rows), "ipf", max(r["max_err_ipf"] for r in rows))
