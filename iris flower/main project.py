#first i have imported libraries here
import pandas as pd
import numpy as np 
import sklearn as sk
# i explored the dataset here
df = pd.read_csv('Iris.csv')
print("shape of the dataset",df.shape)
print("statistical summary",df.describe())
print("null values",df.isnull().sum())
# now we will separate features of X and Y

X = df.drop(columns=['Species', 'Id'], errors='ignore')

y = df['Species']


print("Input Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)
print("\nSpecies Categories:")
print(y.unique())
print("\nSpecies Distribution:")
print(y.value_counts())
#now testing the model using sklearn

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Targets:", y_train.shape)
print("Testing Targets:", y_test.shape)
#model training using kneigbour classifier
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
print("Model training completed!")
#now we predict the model using test data

y_pred = model.predict(X_test)
print("Actual Values:")
print(y_test.head(10))

print("\nPredicted Values:")
print(y_pred[:10])

#Testing the model accuracy using sklearn metrics

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")
#testing the model performance using confusion matrix and classification report
from sklearn.metrics import classification_report, confusion_matrix
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

