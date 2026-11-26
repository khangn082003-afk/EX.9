"""Exercise 9 (Section 3.9): standardize -> PCA to R^2 -> projections -> two-class LDA.
Reproduces every number in the report.  Run:  python3 ex9_pca_lda.py"""
import numpy as np
np.set_printoptions(precision=4, suppress=True)

names = ["Bucknell", "Davidson", "Florida State", "Georgia Tech", "Lafayette",
         "UNC", "Richmond", "Virginia", "Villanova", "William & Mary"]
# columns: out-of-state tuition, undergraduates, acceptance rate, graduation rate
X = np.array([[56092,  4900, .31, .90], [51447,  1843, .20, .93], [18786, 32812, .50, .80],
              [33020, 16049, .23, .85], [53630,  2642, .31, .90], [35170, 19117, .24, .90],
              [52610,  3227, .33, .88], [49032, 11786, .27, .93], [56730, 10983, .29, .91],
              [45272,  6377, .34, .90]], float)
uva = names.index("Virginia")

# (a) standardize (sample sd, ddof=1), SVD, scores = Z V_2 = U_2 Sigma_2
Z = (X - X.mean(0)) / X.std(0, ddof=1)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
V = Vt.T
for j in range(4):                       # sign convention: largest |loading| positive
    if V[np.argmax(abs(V[:, j])), j] < 0:
        V[:, j] *= -1
T = Z @ V[:, :2]
print("singular values", S, " variance explained", S**2 / (S**2).sum())
d = np.linalg.norm(T - T[uva], axis=1)
print("(a) distance to Virginia in R^2:", {n: round(float(x), 3) for n, x in zip(names, d) if n != "Virginia"})

# (b) x-axis = PC1 coordinate
print("(b) |PC1 difference|:", {n: round(abs(float(T[i, 0] - T[uva, 0])), 3) for i, n in enumerate(names) if i != uva})

# (c) line y = x/4 - 1/2: direction u=(4,1), point p0=(0,-1/2); foot q = p0 + ((p-p0).u/u.u) u
u = np.array([4., 1.]); p0 = np.array([0., -.5])
t = (T - p0) @ u / np.linalg.norm(u)               # signed position along the line
print("(c) |position difference|:", {n: round(abs(float(t[i] - t[uva])), 3) for i, n in enumerate(names) if i != uva})

# (d) groups: < 10,000 undergraduates (class 1) versus >= 10,000 (class 2)
g1 = X[:, 1] < 10000
m1, m2 = T[g1].mean(0), T[~g1].mean(0)
Sw = (T[g1] - m1).T @ (T[g1] - m1) + (T[~g1] - m2).T @ (T[~g1] - m2)
Sb = np.outer(m1 - m2, m1 - m2)
print("mu1", m1, "mu2", m2, "\nSW\n", Sw, "\nSB\n", Sb)

# (e) Fisher direction v = SW^-1 (mu1 - mu2) and comparison with PC1
v = np.linalg.solve(Sw, m1 - m2); vu = v / np.linalg.norm(v)
J = lambda w: float(w @ Sb @ w / (w @ Sw @ w))
print("v", v, "unit", vu, " J(LDA)", J(v), " J(PC1 axis)", J(np.array([1., 0.])),
      " J(PC2 axis)", J(np.array([0., 1.])), " J(line dir)", J(u))
print("angle(LDA, PC1) deg", np.degrees(np.arccos(abs(vu[0]))))
for lab, s in [("PC1", T[:, 0]), ("line", t), ("LDA", T @ vu)]:     # nearest-mean rule
    thr = (s[g1].mean() + s[~g1].mean()) / 2
    pred1 = s > thr if s[g1].mean() > thr else s < thr
    print(lab, "misclassified:", [names[i] for i in range(10) if pred1[i] != g1[i]])

# LDA in the full standardized 4-D space (robustness check)
M1, M2 = Z[g1].mean(0), Z[~g1].mean(0)
Sw4 = (Z[g1] - M1).T @ (Z[g1] - M1) + (Z[~g1] - M2).T @ (Z[~g1] - M2)
v4 = np.linalg.solve(Sw4, M1 - M2)
s4 = Z @ v4
print("4-D unit v", v4 / np.linalg.norm(v4), " J", (M1 - M2) @ v4,
      " ranges <10k: %.2f..%.2f  >=10k: %.2f..%.2f" % (s4[g1].min(), s4[g1].max(), s4[~g1].min(), s4[~g1].max()))
