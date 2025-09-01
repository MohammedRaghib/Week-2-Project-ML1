import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

print("Loading data...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
sample_submission_df = pd.read_csv('sample_submission.csv')
print("Data loaded successfully.")
print("-" * 50)

print("Training data info:")
train_df.info()
print("\nTest data info:")
test_df.info()
print("-" * 50)

X = train_df.drop(['id', 'yield'], axis=1)
y = train_df['yield']
test_ids = test_df['id']
X_test = test_df.drop('id', axis=1)

X['Raining_Bumbles_Interaction'] = X['RainingDays'] * X['bumbles']
X_test['Raining_Bumbles_Interaction'] = X_test['RainingDays'] * X_test['bumbles']
print("Added a new feature: Raining_Bumbles_Interaction")
print("-" * 50)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Validation set size: {X_val.shape[0]} samples")
print("-" * 50)

scaler = StandardScaler()

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'Elastic Net': ElasticNet()
}

results = {}

print("Training and evaluating models...")
for name, model in models.items():
    pipeline = Pipeline([
        ('scaler', scaler),
        ('model', model)
    ])

    if name in ['Ridge', 'Lasso', 'Elastic Net']:
        param_grid = {}
        if name == 'Ridge':
            param_grid['model__alpha'] = np.logspace(-3, 2, 6)
        elif name == 'Lasso':
            param_grid['model__alpha'] = np.logspace(-5, 0, 6)
        elif name == 'Elastic Net':
            param_grid['model__alpha'] = np.logspace(-4, 0, 5)
            param_grid['model__l1_ratio'] = [0.1, 0.5, 0.9]

        grid_search = GridSearchCV(pipeline, param_grid, cv=KFold(n_splits=5), scoring='neg_mean_absolute_error', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        y_pred_val = best_model.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred_val)
        results[name] = {'MAE': mae, 'Best Parameters': grid_search.best_params_}
        print(f"{name} - Best MAE on validation set: {mae:.4f}")
        print(f"Best parameters found: {grid_search.best_params_}")

    else:
        pipeline.fit(X_train, y_train)
        y_pred_val = pipeline.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred_val)
        results[name] = {'MAE': mae}
        print(f"{name} - MAE on validation set: {mae:.4f}")

print("-" * 50)

best_model_name = min(results, key=lambda k: results[k]['MAE'])
print(f"The best model is: {best_model_name}")
best_pipeline = Pipeline([
    ('scaler', scaler),
    ('model', models[best_model_name])
])

if best_model_name in ['Ridge', 'Lasso', 'Elastic Net']:
    best_params = results[best_model_name]['Best Parameters']
    model_instance = models[best_model_name]
    model_instance.set_params(**{k.split('__')[1]: v for k, v in best_params.items()})
    best_pipeline = Pipeline([
        ('scaler', scaler),
        ('model', model_instance)
    ])

print("\nRetraining the best model on the full training data...")
best_pipeline.fit(X, y)

print("Making predictions on the test set...")
final_predictions = best_pipeline.predict(X_test)
print("Predictions complete.")
print("-" * 50)

submission_df = pd.DataFrame({
    'id': test_ids,
    'yield': final_predictions
})

submission_df.to_csv('submission.csv', index=False)
print("submission.csv file created successfully.")

print("Project complete. You can now submit the 'submission.csv' file to Kaggle.")

joblib.dump(best_pipeline, 'blueberry_yield_model.pkl')
print("Model saved as 'blueberry_yield_model.pkl'")