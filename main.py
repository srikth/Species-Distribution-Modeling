import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Prepare Data for Plotting ---
# Determine a binary threshold based on training target ratio or median suitability
threshold = 0.5
grid_df["predicted_presence"] = (grid_df["suitability"] >= threshold).astype(int)

# For the validation plot, evaluate predictions on the Test Set
test_results = X_test.copy()
test_results["true_presence"] = y_test
test_results["suitability"] = model.predict_proba(X_test)[:, 1]
test_results["pred_presence"] = (test_results["suitability"] >= threshold).astype(int)

# Categorize Validation Points:
# True Positive (TP): True=1, Pred=1
# False Positive (FP): True=0, Pred=1
# False Negative (FN): True=1, Pred=0
# True Negative (TN): True=0, Pred=0
test_results["evaluation"] = "True Negative"
test_results.loc[(test_results["true_presence"] == 1) & (test_results["pred_presence"] == 1), "evaluation"] = "True Positive"
test_results.loc[(test_results["true_presence"] == 0) & (test_results["pred_presence"] == 1), "evaluation"] = "False Positive"
test_results.loc[(test_results["true_presence"] == 1) & (test_results["pred_presence"] == 0), "evaluation"] = "False Negative"

# Create the 2x2 Grid Figure
fig, axs = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)
fig.suptitle("Mountain Lion (Puma concolor) Species Distribution Modeling - USA", fontsize=18, fontweight="bold", y=0.96)

# 1. Observed Occurrences (Top Left)
occ_mask = data[target] == 1
abs_mask = data[target] == 0
axs[0, 0].scatter(data.loc[abs_mask, "longitude"], data.loc[abs_mask, "latitude"], color="lightgrey", s=8, alpha=0.5, label="Background/Absence")
axs[0, 0].scatter(data.loc[occ_mask, "longitude"], data.loc[occ_mask, "latitude"], color="black", s=15, alpha=0.8, label="Observed Occurrences")
axs[0, 0].set_title("1. Observed Occurrences", fontsize=14, fontweight="bold")
axs[0, 0].legend(loc="upper right")
axs[0, 0].grid(True, linestyle="--", alpha=0.3)

# 2. Habitat Suitability Map (Top Right)
sc2 = axs[0, 1].scatter(
    grid_df.loc[valid_grid_mask, "longitude"],
    grid_df.loc[valid_grid_mask, "latitude"],
    c=grid_df.loc[valid_grid_mask, "suitability"],
    cmap="coolwarm",
    s=10,
    alpha=0.8
)
fig.colorbar(sc2, ax=axs[0, 1], label="Habitat Suitability Index (0-1)")
axs[0, 1].set_title("2. Environmental Habitat Suitability", fontsize=14, fontweight="bold")
axs[0, 1].grid(True, linestyle="--", alpha=0.3)

# 3. Predicted Distribution Mask (Bottom Left)
suit_mask = grid_df["predicted_presence"] == 1
unsuit_mask = grid_df["predicted_presence"] == 0
axs[1, 0].scatter(grid_df.loc[unsuit_mask, "longitude"], grid_df.loc[unsuit_mask, "latitude"], color="#f0f0f0", s=8, alpha=0.5)
axs[1, 0].scatter(grid_df.loc[suit_mask, "longitude"], grid_df.loc[suit_mask, "latitude"], color="forestgreen", s=10, alpha=0.8, label="Suitable Habitat Predicted")
axs[1, 0].set_title("3. Predicted Binary Distribution", fontsize=14, fontweight="bold")
axs[1, 0].legend(loc="upper right")
axs[1, 0].grid(True, linestyle="--", alpha=0.3)

# 4. Spatial Model Accuracy Validation Map (Bottom Right)
tp_data = test_results[test_results["evaluation"] == "True Positive"]
fp_data = test_results[test_results["evaluation"] == "False Positive"]
fn_data = test_results[test_results["evaluation"] == "False Negative"]
tn_data = test_results[test_results["evaluation"] == "True Negative"]

axs[1, 1].scatter(tn_data["longitude"], tn_data["latitude"], color="lightgrey", s=15, alpha=0.5, label="True Negatives")
axs[1, 1].scatter(tp_data["longitude"], tp_data["latitude"], color="green", s=40, marker="o", label="True Positives (Correct)")
axs[1, 1].scatter(fp_data["longitude"], fp_data["latitude"], color="orange", s=40, marker="^", label="False Positives")
axs[1, 1].scatter(fn_data["longitude"], fn_data["latitude"], color="red", s=40, marker="x", label="False Negatives")

axs[1, 1].set_title("4. Model Prediction Performance Space", fontsize=14, fontweight="bold")
axs[1, 1].legend(loc="upper right", prop={'size': 9})
axs[1, 1].grid(True, linestyle="--", alpha=0.3)

# Global label decoration
for ax in axs.flat:
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

plt.tight_layout()
plt.savefig("species_distribution_modeling_4panel.png", dpi=300)
plt.show()
print("\n Layout compiled successfully! Saved visualization grid to species_distribution_modeling_4panel.png")
