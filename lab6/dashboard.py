import pandas as pd
import joblib
import os
import time
import sys
from explainerdashboard import ClassifierExplainer, ExplainerDashboard

SHARED_DIR = "shared"
MODEL_PATH = os.path.join(SHARED_DIR, "model_rf_only.pkl")
X_TEST_PATH = os.path.join(SHARED_DIR, "X_test_transformed.csv")
Y_TEST_PATH = os.path.join(SHARED_DIR, "y_test.csv")

def start_dashboard():
    while True:
        if os.path.exists(MODEL_PATH) and os.path.exists(X_TEST_PATH):
            time.sleep(2)
            break
        else:
            time.sleep(5)

    try:
        model = joblib.load(MODEL_PATH)
        X_test = pd.read_csv(X_TEST_PATH)
        y_test = pd.read_csv(Y_TEST_PATH)
        y_test = y_test.values.ravel()

        explainer = ClassifierExplainer(
            model, X_test, y_test,
            labels=['No Purchase', 'Purchase']
        )

        db = ExplainerDashboard(explainer, title="Shoppers Explainer", shap_interaction=False)
        db.run(host='0.0.0.0', port=9050, use_waitress=True)
        
    except Exception as e:
        print({e}, flush=True)
        sys.exit(1)

if __name__ == '__main__':
    start_dashboard()