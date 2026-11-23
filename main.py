import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import VotingClassifier
import random

def main():
    seed = 123
    np.random.seed(seed)

    dev = pd.read_csv("development.csv",header = 0)
    eva = pd.read_csv("evaluation.csv", header = 0)

    dev.dropna(inplace=True)
    eva.fillna('')

    def process(dataframe):
        text = dataframe['article'].fillna('').astype(str)
        text = text.str.encode('latin1', errors='ignore').str.decode('utf-8', errors='ignore')
        text = text.str.replace(r'\s+', ' ', regex=True).str.strip()
        dataframe['cap_ratio'] = text.apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))
        dataframe['non_alpha_ratio'] = text.apply(lambda x: sum(1 for c in x if not c.isalnum() and not c.isspace()) / max(len(x), 1))
        source = "SOURCE " + dataframe['source'].astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
        dataframe['topic'] = (source + " " + dataframe['title'].astype(str) + " " + dataframe['article'].astype(str))
        dataframe['topic'] = dataframe['topic'].str.replace(r'[^a-zA-Z0-9\s\$\%\-\+]', ' ',regex=True)
        dataframe['log_rank'] = np.log1p(dataframe['page_rank'])

        return dataframe

    dev = process(dev)
    eva = process(eva)

    top_sources = dev['source'].value_counts().head(50).index
    for s in top_sources:
        feature_name = f'is_source_{s}'
        col_name = feature_name.replace(' ', '_').replace('.', '_')
        dev[col_name] = (dev['source'] == s).astype(int)
        eva[col_name] = (eva['source'] == s).astype(int)

    source_cols = [f'is_source_{s}'.replace(' ', '_').replace('.', '_') for s in top_sources]

    X_train, X_test, y_train, y_test = train_test_split(dev, dev['label'], test_size=0.2, random_state=seed)

    tfidf = TfidfVectorizer(
        max_features=150000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8,
        sublinear_tf=True,
        strip_accents='unicode'
    )
    X_train_topic = tfidf.fit_transform(X_train['topic'])
    X_eval_topic = tfidf.transform(eva['topic'])

    scaler = MinMaxScaler()
    columns = source_cols + ['log_rank', 'cap_ratio', 'non_alpha_ratio']

    X_train_numerical = scaler.fit_transform(X_train[columns])
    X_eval_numerical = scaler.transform(eva[columns])

    X_train = hstack([X_train_topic, X_train_numerical])
    X_eval = hstack([X_eval_topic, X_eval_numerical])

    svm = LinearSVC(C=0.28, class_weight='balanced', dual=True, random_state=seed)
    ridge = RidgeClassifier(class_weight='balanced', random_state=seed)

    ensemble = VotingClassifier(
        estimators=[('svm', svm), ('ridge', ridge)],
        voting='hard',
        n_jobs=-1
    )

    ensemble.fit(X_train, y_train)

    y_pred = ensemble.predict(X_eval)

    submission = pd.DataFrame({
        'Id': eva['Id'],
        'Predicted': y_pred
    })

    submission.to_csv("submission.csv", index=False)
    return submission

if __name__ == "__main__":
    submission = main()