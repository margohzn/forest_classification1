import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree

data = pd.read_csv("student.csv", sep = ";")
"""print(data.head())
print(data.info())
print(data.shape)"""

le = LabelEncoder()
cat_columns = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
for column in cat_columns: 
    data[column] = le.fit_transform(data[column])

data.drop("G1", axis = 1, inplace = True)
data.drop("G2", axis = 1, inplace = True)

#segrgating feature and target 
Y = data["G3"]
X = data[["school","sex","age","address","famsize","Pstatus","Medu","Fedu","Mjob","Fjob",
          "reason","guardian","traveltime","studytime","failures","schoolsup","famsup","paid","activities","nursery","higher","internet","romantic",
          "famrel","freetime","goout","Dalc","Walc","health","absences"]]

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 40)

forest = RandomForestClassifier(n_estimators = 100, random_state = 42, max_depth = 4)
forest.fit(x_train, y_train)
prediction = forest.predict(x_test)
print(prediction)
print(accuracy_score(y_test, prediction))

metrics = confusion_matrix(y_test, prediction)
plt.figure(figsize = (5,5))
sns.heatmap(metrics, annot = True)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual value")
plt.show()

plt.figure(figsize = (20,20))
single_tree = forest.estimators_[1]
plot_tree(single_tree, feature_names = X.columns, class_names = [str(n)for n in single_tree.classes_], rounded = True, fontsize = 5, filled = True)
plt.show()