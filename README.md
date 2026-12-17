# Task 5: Decision Trees and Random Forests

Elevate Labs AI & ML Internship. Heart disease classification using tree-based models.

## Dataset
UCI Heart Disease (`data/heart.csv`): 303 rows, 13 features, 1 target. One duplicate row was removed (302 rows).
The target is kept as class 0 / class 1, because copies of this dataset differ on which value means disease.

## What I did
1. Trained a Decision Tree and visualized it.
2. Studied overfitting by varying `max_depth`; chose depth 3 by cross-validation on the training data.
3. Trained a Random Forest (200 trees) and compared accuracy.
4. Interpreted feature importances.
5. Evaluated with stratified 5-fold cross-validation.

## Results
| Model | Train | Test | CV mean ± std |
|---|---|---|---|
| Decision Tree (full depth) | 1.000 | 0.721 | 0.735 ± 0.037 |
| Decision Tree (depth 3) | 0.846 | 0.754 | 0.794 ± 0.044 |
| Random Forest | 1.000 | 0.803 | 0.818 ± 0.043 |

## Observations
- The full-depth tree memorizes the training data (100% train, 72% test), which is overfitting.
- Limiting depth to 3 narrows the gap and improves test and CV accuracy.
- Random Forest scored highest on both test and CV, though the margin over the depth-3 tree is within the fold-to-fold variation.
- Top features: chest pain type (`cp`), `thal`, maximum heart rate (`thalach`), `oldpeak`, cholesterol. These show what the model used, not what causes disease.

## Visuals
![Decision tree](images/decision_tree.png)
![Depth vs accuracy](images/depth_vs_accuracy.png)
![Feature importance](images/feature_importance.png)

## How to run
```bash
pip install -r requirements.txt
python src/tree_models.py
```
The extra Graphviz image also needs the Graphviz system package; the script skips it if missing.

## Tools
Python, Pandas, Scikit-learn, Matplotlib, Graphviz
