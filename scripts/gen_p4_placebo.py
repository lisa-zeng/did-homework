"""P4: Generate placebo_distribution.png (200 fake-treatment iterations)"""
import pandas as pd, numpy as np
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "digital_transformation_firm_panel.csv"
OUT  = ROOT / "output"

df = pd.read_csv(DATA)
firms = df["firm_id"].unique()
treated_firms = df[df["treated"]==1]["firm_id"].unique()
n_treat_count = len(treated_firms)

print(f"Running 200 placebo iterations (true treated={n_treat_count} firms)...")
estimates = []
for i in range(200):
    rng = np.random.RandomState(42 + i)
    fake_ids = set(rng.choice(firms, size=n_treat_count, replace=False))
    tmp = df.copy()
    tmp["fake_digital"] = ((tmp["firm_id"].isin(fake_ids)) & (tmp["year"] >= 2020)).astype(int)
    res = smf.ols(
        "log_tfp ~ fake_digital + capital_intensity + export_share + soe + C(firm_id) + C(year)",
        data=tmp
    ).fit(cov_type="cluster", cov_kwds={"groups": tmp["firm_id"]})
    estimates.append(res.params["fake_digital"])
    if (i+1) % 20 == 0:
        print(f"  {i+1}/200 done")

estimates = np.array(estimates)

# Save iteration-level estimates
pd.DataFrame({"iteration": range(1, 201), "estimate": estimates}).to_csv(
    OUT / "placebo_fake_treatment_iterations.csv", index=False)

# Draw histogram
true_tau = 0.121
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(estimates, bins=30, color="steelblue", alpha=0.7, edgecolor="white",
        label="Placebo estimates (200 iterations)")
ax.axvline(true_tau, color="red", linewidth=2, linestyle="--",
           label=f"True DID estimate ({true_tau:.3f})")
ax.axvline(estimates.mean(), color="orange", linewidth=2,
           label=f"Placebo mean ({estimates.mean():.3f})")
p5, p95 = np.percentile(estimates, [5, 95])
ax.axvline(p5, color="gray", linestyle=":", alpha=0.7)
ax.axvline(p95, color="gray", linestyle=":", alpha=0.7,
           label=f"95% range [{p5:.3f}, {p95:.3f}]")
ax.set_xlabel("DID coefficient estimate")
ax.set_ylabel("Frequency")
ax.set_title("Placebo Test: Fake-Treatment-Group Distribution")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "placebo_distribution.png", dpi=150)
plt.close()
print(f"P4 done: placebo_distribution.png")
print(f"  mean={estimates.mean():.4f}, std={estimates.std():.4f}, 5%={p5:.4f}, 95%={p95:.4f}")
