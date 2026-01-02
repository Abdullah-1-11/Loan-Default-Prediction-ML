from Train import train
from sklearn.model_selection import GridSearchCV
import lightgbm as lgb

x_train_scaler_smote,y_train_smote=train()

model=lgb.LGBMClassifier(random_state=42)

param={
    "n_estimators":[200,300,400],
    "learning_rate":[0.1,0.05],
    "max_depth":[3,5],
     "num_leaves":[20, 31, 40]
}

grid=GridSearchCV(
    estimator=model,
    param_grid=param,
    cv=3,
    scoring="f1",
    n_jobs=-1
)

grid.fit(x_train_scaler_smote,y_train_smote)

print("Grid score: ",grid.best_score_)
print("Grid best parameter: ",grid.best_params_)