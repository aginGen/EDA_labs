import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

SHARED_DIR = "shared"
if not os.path.exists(SHARED_DIR):
    os.makedirs(SHARED_DIR)

MODEL_FULL_PATH = os.path.join(SHARED_DIR, "model.pkl")
MODEL_DASH_PATH = os.path.join(SHARED_DIR, "model_rf_only.pkl")
X_TEST_DASH_PATH = os.path.join(SHARED_DIR, "X_test_transformed.csv") 
Y_TEST_PATH = os.path.join(SHARED_DIR, "y_test.csv")

def train():
    df = pd.read_csv('online_shoppers_intention.csv')

    month_map = {'Feb': 2, 'Mar': 3, 'May': 5, 'June': 6, 'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}
    df['Month'] = df['Month'].map(month_map).fillna(0).astype(int)
    df['VisitorType'] = df['VisitorType'].apply(lambda x: 0 if x == 'New_Visitor' else 1)
    df['Weekend'] = df['Weekend'].astype(int)
    df['Revenue'] = df['Revenue'].astype(int)

    X = df.drop(columns=['Revenue'])
    y = df['Revenue']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cat_features = ['OperatingSystems', 'Browser', 'Region', 'TrafficType']
    num_features = [col for col in X.columns if col not in cat_features]

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
    ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    pipeline.fit(X_train, y_train)
    
    joblib.dump(pipeline, MODEL_FULL_PATH)
    
    preprocessor_fitted = pipeline.named_steps['preprocessor']
    rf_model = pipeline.named_steps['model']
    
    feature_names = preprocessor_fitted.get_feature_names_out()
    
    X_test_transformed = preprocessor_fitted.transform(X_test)
    X_test_df = pd.DataFrame(X_test_transformed, columns=feature_names)
    
    joblib.dump(rf_model, MODEL_DASH_PATH)
    X_test_df.to_csv(X_TEST_DASH_PATH, index=False)
    y_test.to_csv(Y_TEST_PATH, index=False)

if __name__ == '__main__':
    train()