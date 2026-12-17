"""Task 5: Decision Trees and Random Forests (run from the project root)."""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)  # go to project root
os.makedirs("images", exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree

# 1. Load and clean
df = pd.read_csv("data/heart.csv").drop_duplicates()
X, y = df.drop(columns="target"), df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2. Overfitting analysis: pick depth by cross-validation on training data only
depths = range(1, 13)
train_acc, cv_acc = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42)
    cv_acc.append(cross_val_score(m, X_train, y_train, cv=cv).mean())
    train_acc.append(m.fit(X_train, y_train).score(X_train, y_train))
best_depth = depths[cv_acc.index(max(cv_acc))]
print("Best max_depth:", best_depth)

plt.figure(figsize=(8, 5))
plt.plot(depths, train_acc, marker="o", label="Train")
plt.plot(depths, cv_acc, marker="o", label="Cross-validation")
plt.xlabel("max_depth"); plt.ylabel("Accuracy"); plt.title("Overfitting vs tree depth")
plt.legend(); plt.tight_layout(); plt.savefig("images/depth_vs_accuracy.png", dpi=150); plt.close()

# 3. Train and compare models
models = {
    "Decision Tree (full depth)": DecisionTreeClassifier(random_state=42),
    f"Decision Tree (depth={best_depth})": DecisionTreeClassifier(max_depth=best_depth, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
rows = []
for name, m in models.items():
    scores = cross_val_score(m, X, y, cv=cv)
    m.fit(X_train, y_train)
    rows.append({"Model": name,
                 "Train": m.score(X_train, y_train),
                 "Test": accuracy_score(y_test, m.predict(X_test)),
                 "CV mean": scores.mean(), "CV std": scores.std()})
    print(f"\n{name}\n{classification_report(y_test, m.predict(X_test))}")
results = pd.DataFrame(rows).round(3)
print(results.to_string(index=False))
results.to_csv("images/model_comparison.csv", index=False)

# 4. Visualize the depth-limited tree
tree = models[f"Decision Tree (depth={best_depth})"]
names = ["class 0", "class 1"]
plt.figure(figsize=(18, 9))
plot_tree(tree, feature_names=list(X.columns), class_names=names, filled=True, fontsize=9)
plt.tight_layout(); plt.savefig("images/decision_tree.png", dpi=150); plt.close()
try:
    import graphviz
    dot = export_graphviz(tree, feature_names=list(X.columns), class_names=names,
                          filled=True, rounded=True)
    graphviz.Source(dot).render("images/decision_tree_graphviz", format="png", cleanup=True)
except Exception as e:
    print("Graphviz skipped:", e)

# 5. Feature importances
imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", figsize=(8, 6), title="Random Forest feature importances")
plt.tight_layout(); plt.savefig("images/feature_importance.png", dpi=150)
print("\nTop features:\n", imp.sort_values(ascending=False).head(5).round(3))
