# Libraries
import joblib
import pandas as pd
import os
from test_data_cleaning import test_cleaning

def predic():
    # Models path
    path=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_final_path=os.path.join(path,"Models","Model.pkl")
    standard_final_path=os.path.join(path,"Models","Standard_scaller.pkl")
    
    # Load Models
    model=joblib.load(model_final_path)
    standard=joblib.load(standard_final_path)
    
    # Data
    data=test_cleaning()
    
    # Use StandardScaller for standrized data
    test_data_standard=standard.transform(data)
    
    test_data_standard = pd.DataFrame(
    test_data_standard,
    columns=data.columns
)

    # Model Prediction & Prediction probability
    prediction=model.predict(test_data_standard)
    prediction_probability=model.predict_proba(test_data_standard)[:,1]
    
    # Make columns of prediction & probability 
    data["Prediction"]=prediction
    data["Default_probability"]=prediction_probability
    
    # Save predicted Dataset into Data folder
    data_folder=os.path.join(path,"Data")
    output_file=os.path.join(data_folder,"Predicted dataset.csv")
    data.to_csv(output_file,index=False)   
    return data

if __name__==("__main__"):
    predic()