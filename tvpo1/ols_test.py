from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np

try:
    import dash 
    HAS_DASH = True
except Exception:
    HAS_DASH = False

def main():
    X, y = load_diabetes(return_X_y=True)
    X = X[:, np.newaxis, 2]          
    Xtr, Xte = X[:-20], X[-20:]
    ytr, yte = y[:-20], y[-20:]

    m = LinearRegression().fit(Xtr, ytr)
    yhat = m.predict(Xte)
    r2 = r2_score(yte, yhat)

    print("coef_:", float(m.coef_[0]))
    print("intercept_:", float(m.intercept_))
    print("R^2:", round(r2, 4))
    print("Dash installed:", HAS_DASH)

if __name__ == "__main__":
    main()
