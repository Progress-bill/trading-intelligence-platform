from sklearn.linear_model import LinearRegression
import joblib

reg_model = LinearRegression()


def train_regression(X, y):
    reg_model.fit(X, y)
    joblib.dump(reg_model, "profit_model.pkl")
