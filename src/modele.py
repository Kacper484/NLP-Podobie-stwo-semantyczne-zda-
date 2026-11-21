# Importy
import numpy as np

from sklearn.linear_model import LinearRegression

from sentence_transformers import SentenceTransformer



def f_cosine(df, model):
    emb_test_1 = model.encode(df['sentence1'].to_list(), batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    emb_test_2 = model.encode(df['sentence2'].to_list(), batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    cosine = (emb_test_1 * emb_test_2).sum(axis=1)

    return cosine

def f_cisine_tfidf(df, tfidf):
    sen_1 = tfidf.transform(df['sentence1'])
    sen_2 = tfidf.transform(df['sentence2'])
    cosine_tfidf = ((sen_1.toarray()) * (sen_2.toarray())).sum(axis=1)
    return cosine_tfidf

def f_kalibracji(cosine_test, cosine_wal, etykiety_wal):
    linReg = LinearRegression().fit(cosine_wal.reshape(-1, 1), etykiety_wal)
    predykcja_reg = linReg.predict(cosine_test.reshape(-1, 1))
    predykcje_clip = np.clip(predykcja_reg, 0, 5)

    coef = linReg.coef_
    intercept = linReg.intercept_

    return predykcje_clip, coef, intercept