import os

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 14})

DATA = "data/chlorella_cleaned.csv"
OBS = {"N_rem": "N Removal Efficiency (%)", "P_rem": "P Removal Efficiency (%)",
       "Biomass": "Biomass Yield (g/L)"}
LABEL = {"N_rem": "Nitrogen removal (%)", "P_rem": "Phosphorus removal (%)",
         "Biomass": "Biomass yield (g/L)"}


def plot(x, pareto, obs, save_dir):
    plt.figure(figsize=(7.5, 5.5))
    o = obs[[OBS[x], OBS["Biomass"]]].dropna()
    plt.scatter(o[OBS[x]], o[OBS["Biomass"]], s=45, facecolors="none",
                edgecolors="grey", label=f"Observed rows (n={len(o)})")
    plt.errorbar(pareto[x], pareto["Biomass"],
                 xerr=pareto[x + "_tree_sd"], yerr=pareto["Biomass_tree_sd"],
                 fmt="o", color="tab:green", ecolor="tab:green", alpha=0.8,
                 capsize=3, label="Model optimum (±1 SD across trees)")
    plt.xlabel(LABEL[x])
    plt.ylabel(LABEL["Biomass"])
    plt.title(f"Biomass vs {LABEL[x].split(' (')[0].lower()}: model optimum and data")
    plt.legend(fontsize=10)
    plt.tight_layout()
    path = os.path.join(save_dir, f"pareto_biomass_vs_{x.split('_')[0]}.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print("[SUCCESS] saved", path)


if __name__ == "__main__":
    save_dir = "results/figures"
    os.makedirs(save_dir, exist_ok=True)
    pareto = pd.read_csv("results/pareto/pareto_front.csv")
    obs = pd.read_csv(DATA)
    for x in ["N_rem", "P_rem"]:
        plot(x, pareto, obs, save_dir)
