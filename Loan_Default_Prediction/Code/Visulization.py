# Libraries
from train_data_cleaning import cleaning
from prediction import predic
import matplotlib.pyplot as plt
import os

# os path 
path=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder=os.path.join(path,"Visulization_Graphs")

# ====================================== Training Dataset Graphs ======================================
# Initilize data through module
data=cleaning()

# Varibale initilization
defaulters=(data[data["SeriousDlqin2yrs"]==1])
not_defaulters=(data[data["SeriousDlqin2yrs"]==0])

defaulters_count=len(defaulters)
not_defaulters_count=len(not_defaulters)

# ========== Defulter vs Not defaulter ==========
plt.figure(figsize=(6,4))
plt.pie([defaulters_count,not_defaulters_count],labels=["Defaulter","Not defaulter"],autopct="%1.1f%%")
plt.title("Defulters vs Not defaulters")
plt.tight_layout()
file_path=os.path.join(folder,"Defulter_vs_Not_defaulter.png")
plt.savefig(file_path)

# ========== Age Distribution of Defaulters ==========
plt.figure(figsize=(6,4))
plt.hist(defaulters["age"],bins=20,edgecolor="black")
plt.xlabel("Age")
plt.ylabel("Defaulters Distribution")
plt.title("Age Distribution of Defaulters")
plt.tight_layout()
file_path=os.path.join(folder,"Age_Distribution_of_Defaulters.png")
plt.savefig(file_path)

# ========== MonthlyIncome vs Default ==========
plt.figure(figsize=(6,4))
plt.hist(defaulters["MonthlyIncome"],bins=5,edgecolor="black")
plt.xlabel("Salary")
plt.ylabel("Defaulters Distribution")
plt.title("MonthlyIncome vs Defaulter")
plt.tight_layout()
file_path=os.path.join(folder,"MonthlyIncome_vs_Default.png")
plt.savefig(file_path)

# ====================================== Predicted Dataset Graphs ======================================
prediced_data=predic()
prediced_defaulters=prediced_data[prediced_data["Prediction"]==1]
prediced_not_defaulters=prediced_data[prediced_data["Prediction"]==0]
predicted_defaulters_count=len(prediced_defaulters)
predicted_not_defaulters_count=len(prediced_not_defaulters)

# ========== Model predicted Defulters vs Not defaulters ==========
plt.figure(figsize=(6,4))
plt.pie([predicted_defaulters_count,predicted_not_defaulters_count],labels=["Defaulters","Not Defaulters"],autopct="%1.1f%%")
plt.title("Model predicted Defulters vs Not defaulters")
plt.tight_layout()
file_path=os.path.join(folder,"predicted_Defulters_vs_Not_defaulters.png")
plt.savefig(file_path)

# ========== Default Probability Distribution ==========
plt.figure(figsize=(6,4))
plt.hist(prediced_defaulters["Default_probability"],bins=20,edgecolor="black")
plt.xlabel("Probability of defaulters")
plt.ylabel("Defaulters Distribution")
plt.title("Default Probability Distribution")
plt.tight_layout()
file_path=os.path.join(folder,"Default_Probability_Distribution.png")
plt.savefig(file_path)
