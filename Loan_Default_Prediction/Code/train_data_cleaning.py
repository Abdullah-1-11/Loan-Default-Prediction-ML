# ===== Libraries =====
import pandas as pd
import os

def cleaning():
    # Read csv through os
    base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path=os.path.join(base,"Data","GiveMeSomeCredit-training.csv")
    data=pd.read_csv(data_path)

    # Clean MonthlyIncome Column 
    data["MonthlyIncome"]=data["MonthlyIncome"].fillna(data["MonthlyIncome"].median())
    # Clean NumberOfDependents Column 
    data["NumberOfDependents"]=data["NumberOfDependents"].fillna(data["NumberOfDependents"].median())
    # Drop irrelevant column
    # Target column SeriousDlqin2yrs goes at end
    target_column=data["SeriousDlqin2yrs"]
    data.drop(columns=["Unnamed: 0","SeriousDlqin2yrs"],inplace=True)
    data["SeriousDlqin2yrs"]=target_column
    # Return data for use in other files as a module
    return data

# Call Function
if __name__==("__main__"):
    cleaning()