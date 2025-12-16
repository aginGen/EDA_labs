import pandas as pd
import joblib
import os
import time
from explainerdashboard import ClassifierExplainer, ExplainerDashboard

SHARED_DIR = "shared"
MODEL_PATH = os.path.join(SHARED_DIR, "model.pkl")
X_TEST_PATH = os.path.join(SHARED_DIR, "X_test.csv")
Y_TEST_PATH = os.path.join(SHARED_DIR, "y_test.csv")

def start_dashboard():
    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)
    
    y_test = y_test.values.ravel()

    explainer = ClassifierExplainer(
        model, X_test, y_test,
        labels=['No Purchase', 'Purchase']
    )

    db = ExplainerDashboard(explainer, title="Shoppers Random Forest Explainer", shap_interaction=False)
    db.run(host='0.0.0.0', port=9050, use_waitress=True)

if __name__ == '__main__':
    start_dashboard()