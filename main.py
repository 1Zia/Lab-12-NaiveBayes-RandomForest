import pandas as pd
from models.naive_bayes_scratch import naive_bayes_predict
from models.naive_bayes_sklearn import train_naive_bayes
from models.random_forest import train_random_forest
from utils.evaluation import evaluate

# Load dataset
df = pd.read_csv("data.csv")

# Naive Bayes (Scratch)
sample = {'Outlook': 'Sunny', 'Wind': 'Weak'}
print("Naive Bayes Scratch Prediction:",
      naive_bayes_predict(df, sample))

# Naive Bayes (Sklearn)
nb_model, X, y = train_naive_bayes("data.csv")
nb_pred = nb_model.predict(X)
print("Naive Bayes Evaluation:", evaluate(y, nb_pred))

# Random Forest
rf_model, X_test, y_test = train_random_forest()
rf_pred = rf_model.predict(X_test)
print("Random Forest Evaluation:", evaluate(y_test, rf_pred))
