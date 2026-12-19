import numpy as np
import torch
import torch.nn.functional as F

def licz_idf(zdania, tokenizer):
    ids_zdan = tokenizer(zdania, truncation=True)["input_ids"]
    df = np.zeros(tokenizer.vocab_size)

    for ids in ids_zdan:
        for id_token in set(ids):
            df[id_token] += 1

    N = len(zdania)
    idf = np.log((N + 1) / (df + 1)) + 1
    idf = torch.tensor(idf, dtype=torch.float32)

    return idf, df


def embedding(zdania, tokenizer, model_hf, pooling, idf=None, batch_size=64):
    wynik = []

    with torch.no_grad():
        for i in range(0, len(zdania), batch_size):
            batch = zdania[i:i + batch_size]
            wejscie = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")

            hidden = model_hf(**wejscie).last_hidden_state

            maska = wejscie["attention_mask"]
            ids = wejscie["input_ids"]

            if pooling == "cls":
                wektory = hidden[:, 0]
            elif pooling == "mean":
                maska_3d = maska.unsqueeze(-1).float()
                suma = (hidden * maska_3d).sum(dim=1)
                liczba_tokenow = maska_3d.sum(dim=1).clamp(min=1e-9)
                wektory = suma / liczba_tokenow
            elif pooling == "idf":
                if idf is None:
                    raise ValueError("IDF values must be provided for 'idf' pooling.")
                wagi = idf[ids] * maska.float()
                wagi_3d = wagi.unsqueeze(-1)
                suma = (hidden * wagi_3d).sum(dim=1)
                suma_wag = wagi_3d.sum(dim=1).clamp(min=1e-9)
                wektory = suma / suma_wag
            else:
                raise ValueError(f"Unknown pooling method: {pooling}")

            wektory = F.normalize(wektory, p=2, dim=1)
            wynik.append(wektory)

    return torch.cat(wynik, dim=0).numpy()


def f_cosine_pooling(df, tokenizer, model_hf, pooling, idf=None):
    e1 = embedding(df["sentence1"].tolist(), tokenizer, model_hf, pooling, idf)
    e2 = embedding(df["sentence2"].tolist(), tokenizer, model_hf, pooling, idf)

    return np.sum(e1 * e2, axis=1)
