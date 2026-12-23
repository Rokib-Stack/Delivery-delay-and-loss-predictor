import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv('data/clean_delivery_data.csv')

X = df[['order_distance_km', 'vehicle_condition', 'partner_experience_score',
        'weather_condition', 'traffic_condition', 'product_category']]
y = df['delayed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_features = ['order_distance_km', 'vehicle_condition', 'partner_experience_score']
cat_features = ['weather_condition', 'traffic_condition', 'product_category']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ]
)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42),
    'K-Nearest Neighbors (KNN)': KNeighborsClassifier(n_neighbors=7)
}

results = []
best_model = None
best_f1 = 0
best_model_name = ""

print("Model training started...\n")

for name, model in models.items():
    clf = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1-Score': round(f1, 4)
    })
    
    if f1 > best_f1:
        best_f1 = f1
        best_model = clf
        best_model_name = name

results_df = pd.DataFrame(results)
print("=== Model Comparison Results ===")
print(results_df.to_string(index=False))

results_df.to_csv('models/model_comparison.csv', index=False)
joblib.dump(best_model, 'models/best_delay_model.pkl')

print(f"\nBest Model: {best_model_name} (F1-Score: {round(best_f1, 4)})")
print("Successfully saved models/best_delay_model.pkl and models/model_comparison.csv!")
