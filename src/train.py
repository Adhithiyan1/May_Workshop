import numpy as np
import pandas as pd
from sklearn.datasets import make_regression

print("Imported the required libraries")

X,y = make_regression(n_samples=100, n_features=2, n_targets=1)

print("Make Regression")

print(X)
print(y)
