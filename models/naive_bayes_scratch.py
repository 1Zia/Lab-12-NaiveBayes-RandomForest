import pandas as pd

def naive_bayes_predict(df, sample):
    classes = df['Play'].unique()
    probs = {}

    for c in classes:
        class_df = df[df['Play'] == c]
        prob = len(class_df) / len(df)

        for feature in sample:
            prob *= len(class_df[class_df[feature] == sample[feature]]) / len(class_df)

        probs[c] = prob

    return max(probs, key=probs.get)
