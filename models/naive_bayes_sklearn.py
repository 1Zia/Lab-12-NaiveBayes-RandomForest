import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB

def train_naive_bayes(csv_path):
    df = pd.read_csv(csv_path)
    le = LabelEncoder()

    for col in df.columns:
        df[col] = le.fit_transform(df[col])

    X = df.drop('Play', axis=1)
    y = df['Play']

    model = GaussianNB()
    model.fit(X, y)

    return model, X, y
