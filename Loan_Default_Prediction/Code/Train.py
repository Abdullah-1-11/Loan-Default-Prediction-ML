# Libraries & Module import 
from train_data_cleaning import cleaning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import joblib
import os

# Training function
def train():
    # Initilize data through module
    data=cleaning()
    # Input columns & Target column
    x=data.drop("SeriousDlqin2yrs",axis=1)
    y=data["SeriousDlqin2yrs"]
    
    # Train test split 80/20
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,stratify=y,random_state=42)
    
    # Use Standard Scaler
    standard=StandardScaler()
    x_train_scaler=standard.fit_transform(x_train)
    x_test_scaler=standard.transform(x_test)
    
    # Use SMOTE For Data Balancing
    sm=SMOTE(random_state=42)
    x_train_scaler_smote,y_train_smote=sm.fit_resample(x_train_scaler,y_train)
    
    # LightGbm model
    model=lgb.LGBMClassifier(n_estimators=100,learning_rate=0.1,max_depth=3)
    
    # Loop for Models accuracy check
    print("=======================================")
    model.fit(x_train_scaler_smote,y_train_smote)
    predict=model.predict(x_test_scaler)
    accuracy=accuracy_score(y_test,predict)*100
    f1=f1_score(y_test,predict)*100
    print("Lightgbm Accuracy score: ",accuracy)
    print("Lightgbm F1 Score: ",f1)
    
    # Save model and standardScaller in Models file
    path=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_folder=os.path.join(path,"Models")
    models_file=os.path.join(model_folder,"Model.pkl")
    standardScaller_file=os.path.join(model_folder,"Standard_scaller.pkl")
    joblib.dump(model,models_file)
    joblib.dump(standard,standardScaller_file)

    # Return x_train_scaler_smote & y_train_smote for use in GridSearchCV
    return x_train_scaler_smote,y_train_smote

# Call Function
if __name__=="__main__":
    train()