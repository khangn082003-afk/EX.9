"""Exercise 9 (Section 3.9): Standardization -> PCA to R^2 -> Projections -> Two-Class LDA.

Reproduces all numerical results and visualizations for Exercise 9.
Run: python3 ex9_pca_lda.py
"""

import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# ---------------------- DATA DEFINITION ----------------------
names = [
    "Bucknell",
    "Davidson",
    "Florida State",
    "Georgia Tech",
    "Lafayette",
    "UNC",
    "Richmond",
    "Virginia",
    "Villanova",
    "William & Mary",
]

# Columns: out-of-state tuition, undergraduates, acceptance rate, graduation rate
X = np.array(
    [
        [56092, 4900, 0.31, 0.90],
        [51447, 1843, 0.20, 0.93],
        [18786, 32812, 0.50, 0.80],
        [33020, 16049, 0.23, 0.85],
        [53630, 2642, 0.31, 0.90],
        [35170, 19117, 0.24, 0.90],
        [52610, 3227, 0.33, 0.88],
        [49032, 11786, 0.27, 0.93],
        [56730, 10983, 0.29, 0.91],
        [45272, 6377, 0.34, 0.90],
    ],
    dtype=float,
)
uva_index = names.index("Virginia")

# ---------------------- PART (a): STANDARDIZATION & PCA ----------------------
# Standardize features using sample standard deviation (ddof=1)
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)

# SVD -> principal directions V and scores T = Z @ V[:, :2]
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
V = Vt.T

# Enforce deterministic sign convention: largest absolute loading positive
for j in range(V.shape[1]):
    if V[np.argmax(np.abs(V[:, j])), j] < 0:
        V[:, j] *= -1.0

T = Z @ V[:, :2]
explained_var = (S**2) / np.sum(S**2)

print("=" * 60)
print("SINGULAR VALUES:", S)
print("PROPORTION OF VARIANCE EXPLAINED:", explained_var)
print("CUMULATIVE VARIANCE (PC1 + PC2):", round(float(np.sum(explained_var[:2])), 3))

# Euclidean distance to Virginia in the 2D PCA plane
dist_to_uva = np.linalg.norm(T - T[uva_index], axis=1)
print("\n(a) Distance to Virginia in R^2:")
print({name: round(float(dist_to_uva[i]), 3) for i, name in enumerate(names) if i != uva_index})

# ---------------------- PART (b): PC1 COORDINATE ----------------------
print("\n(b) Absolute difference along PC1 axis:")
pc1_diff = np.abs(T[:, 0] - T[uva_index, 0])
print({name: round(float(pc1_diff[i]), 3) for i, name in enumerate(names) if i != uva_index})

# ---------------------- PART (c): PROJECTION ONTO LINE ----------------------
# Line: y = x/4 - 1/2 -> direction vector u = (4, 1), point p0 = (0, -0.5)
u = np.array([4.0, 1.0])
p0 = np.array([0.0, -0.5])

# Signed coordinate along the unit direction of the line
t = (T - p0) @ u / np.linalg.norm(u)

print("\n(c) Absolute difference in position along the line:")
print({name: round(float(np.abs(t[i] - t[uva_index])), 3) for i, name in enumerate(names) if i != uva_index})

# ---------------------- PART (d): GROUPING & SCATTER MATRICES ----------------------
# Group 1: < 10,000 undergraduates | Group 2: >= 10,000 undergraduates
group1_mask = X[:, 1] < 10000

T_g1 = T[group1_mask]
T_g2 = T[~group1_mask]

mean_g1 = T_g1.mean(axis=0)
mean_g2 = T_g2.mean(axis=0)

# Within-class scatter S_W and between-class scatter (up to scaling in 2-class case)
S_W = (T_g1 - mean_g1).T @ (T_g1 - mean_g1) + (T_g2 - mean_g2).T @ (T_g2 - mean_g2)
S_B = np.outer(mean_g1 - mean_g2, mean_g1 - mean_g2)

print("\n" + "=" * 60)
print("(d) CLASS MEANS IN R^2:")
print("  Mean (Group 1, <10k):", mean_g1)
print("  Mean (Group 2, >=10k):", mean_g2)
print("\nWithin-class scatter matrix S_W:\n", S_W)
print("\nBetween-class scatter matrix S_B:\n", S_B)

# ---------------------- PART (e): FISHER LDA DIRECTION ----------------------
# Solve generalized/2-class Fisher direction: v proportional to S_W^{-1} (mu_1 - mu_2)
v = np.linalg.solve(S_W, mean_g1 - mean_g2)
v_unit = v / np.linalg.norm(v)
u_unit = u / np.linalg.norm(u)


def rayleigh_fisher(w: np.ndarray) -> float:
    """Compute Fisher ratio (w^T S_B w) / (w^T S_W w) for nonzero vector w."""
    return float((w.T @ S_B @ w) / (w.T @ S_W @ w))


print("\n" + "=" * 60)
print("(e) LDA DIRECTION IN R^2:")
print("  v (unnormalized) =", v)
print("  v_unit           =", v_unit)
print("  J(LDA)           =", round(rayleigh_fisher(v_unit), 3))
print("  J(PC1 axis)      =", round(rayleigh_fisher(np.array([1.0, 0.0])), 3))
print("  J(PC2 axis)      =", round(rayleigh_fisher(np.array([0.0, 1.0])), 3))
print("  J(line dir)      =", round(rayleigh_fisher(u_unit), 3))

angle_deg = float(np.degrees(np.arccos(np.clip(np.abs(v_unit[0]), 0.0, 1.0))))
print("  Angle between LDA and PC1 (deg):", round(angle_deg, 3))

# Nearest-mean classification on each 1D projection
print("\nMisclassification by projection (nearest-mean rule):")
for label, scores in [("PC1", T[:, 0]), ("Line", t), ("LDA", T @ v_unit)]:
    mean_s1 = scores[group1_mask].mean()
    mean_s2 = scores[~group1_mask].mean()
    threshold = 0.5 * (mean_s1 + mean_s2)
    predictions = scores > threshold if mean_s1 > threshold else scores < threshold
    misclassified = [names[i] for i in range(len(names)) if predictions[i] != group1_mask[i]]
    print(f"  {label:4s}: Misclassified -> {misclassified if misclassified else 'None'}")

# ---------------------- ROBUSTNESS CHECK: LDA IN FULL 4-D SPACE ----------------------
Z_g1 = Z[group1_mask]
Z_g2 = Z[~group1_mask]
M1_full = Z_g1.mean(axis=0)
M2_full = Z_g2.mean(axis=0)

S_W_full = (Z_g1 - M1_full).T @ (Z_g1 - M1_full) + (Z_g2 - M2_full).T @ (Z_g2 - M2_full)
v4_full = np.linalg.solve(S_W_full, M1_full - M2_full)
v4_unit = v4_full / np.linalg.norm(v4_full)
scores_4d = Z @ v4_unit

print("\n" + "=" * 60)
print("LDA IN FULL 4-DIMENSIONAL STANDARDIZED SPACE:")
print("  Unit direction vector:", v4_unit)
print("  Group 1 (<10k) score range : [{:.3f}, {:.3f}]".format(scores_4d[group1_mask].min(), scores_4d[group1_mask].max()))
print("  Group 2 (>=10k) score range: [{:.3f}, {:.3f}]".format(scores_4d[~group1_mask].min(), scores_4d[~group1_mask].max()))

# ---------------------- VISUALIZATION: PCA PLANE WITH LDA ----------------------
fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(
    T_g1[:, 0],
    T_g1[:, 1],
    c="steelblue",
    label="Group 1: < 10,000 Undergraduates",
    s=90,
    edgecolors="black",
    alpha=0.85,
)
ax.scatter(
    T_g2[:, 0],
    T_g2[:, 1],
    c="crimson",
    label="Group 2: >= 10,000 Undergraduates",
    s=90,
    edgecolors="black",
    alpha=0.85,
)

# Offset labels slightly to reduce overlap
offsets = {
    "Bucknell": (0.04, 0.03),
    "Davidson": (0.04, 0.03),
    "Florida State": (0.04, -0.06),
    "Georgia Tech": (0.04, 0.03),
    "Lafayette": (0.04, -0.05),
    "UNC": (0.04, 0.03),
    "Richmond": (0.04, -0.05),
    "Virginia": (0.04, 0.03),
    "Villanova": (0.04, -0.05),
    "William & Mary": (0.04, 0.03),
}
for idx, school in enumerate(names):
    dx, dy = offsets.get(school, (0.04, 0.02))
    ax.annotate(school, (T[idx, 0] + dx, T[idx, 1] + dy), fontsize=9)

# Class centroids
ax.scatter(
    mean_g1[0],
    mean_g1[1],
    c="darkblue",
    marker="X",
    s=190,
    linewidths=1.8,
    edgecolors="white",
    zorder=6,
    label="Centroid (<10k)",
)
ax.scatter(
    mean_g2[0],
    mean_g2[1],
    c="darkred",
    marker="X",
    s=190,
    linewidths=1.8,
    edgecolors="white",
    zorder=6,
    label="Centroid (>=10k)",
)

# Direction arrows using quiver so they appear cleanly in the legend
arrow_scale = 1.6
ax.quiver(
    0.0,
    0.0,
    v_unit[0] * arrow_scale,
    v_unit[1] * arrow_scale,
    angles="xy",
    scale_units="xy",
    scale=1.0,
    color="forestgreen",
    width=0.006,
    zorder=5,
    label="LDA Direction",
)
ax.quiver(
    0.0,
    0.0,
    1.2,
    0.0,
    angles="xy",
    scale_units="xy",
    scale=1.0,
    color="dimgray",
    width=0.004,
    alpha=0.75,
    zorder=4,
    label="PC1 Axis",
)

ax.axhline(0, color="gray", linewidth=0.7, linestyle=":")
ax.axvline(0, color="gray", linewidth=0.7, linestyle=":")
ax.set_xlabel("PC1", fontsize=12, fontweight="bold")
ax.set_ylabel("PC2", fontsize=12, fontweight="bold")
ax.set_title("PCA Projection Plane with LDA Direction and Group Means", fontsize=13, fontweight="bold", pad=12)
ax.legend(loc="best", fontsize=9.5)
ax.grid(True, alpha=0.35, linestyle="--")
ax.set_aspect("equal", adjustable="box")

fig.tight_layout()
fig.savefig("ex9_pca_lda.png", dpi=300)
plt.show()