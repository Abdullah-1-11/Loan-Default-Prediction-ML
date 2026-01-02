# Libraries
import pandas as pd
import os

def test_cleaning():
    # Read file through os
    base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path=os.path.join(base,"Data","GiveMeSomeCredit-testing.csv")
    data=pd.read_csv(data_path)
    # Drop irrelevant columns
    data.drop(columns=["SeriousDlqin2yrs","Unnamed: 0"],inplace=True)
    # Clean MonthlyIncome column
    data["MonthlyIncome"]=data["MonthlyIncome"].fillna(data["MonthlyIncome"].median())
    # Clean NumberOfDependents column
    data["NumberOfDependents"]=data["NumberOfDependents"].fillna(data["NumberOfDependents"].median())
    # Return data
    return data

if __name__==("__main__"):
    test_cleaning()