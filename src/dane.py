# Importy
import random

import numpy as np
import pandas as pd 

from sklearn.model_selection import train_test_split

import torch 
from datasets import load_dataset



# Ustawianie Seed
def set_seed(seed=2026):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def load_dane():
    # load dataset
    dataset = load_dataset("sentence-transformers/stsb")

    # concat splitów 
    lista_dataset = []
    for n in dataset:
        df_data = dataset[n].to_pandas()
        lista_dataset.append(df_data)

    df = pd.concat(lista_dataset, ignore_index=True)

    # ustawienie podobienstwa 0-5
    df['podobienstwo'] = df['score'].mul(5)

    # czyszczenie
    df_clean = df.groupby(['sentence1', 'sentence2'], as_index=False).agg({'podobienstwo': 'mean'})
    return df_clean


def train_valid_test_split(df_clean, seed=2026):
    df_clean_copy = df_clean.copy()
    df_clean_copy['pod_cut'] = pd.cut(df_clean_copy['podobienstwo'], bins=[0, 1, 2, 3, 4, 5], include_lowest=True, labels=False)
    df_train, df_reszta = train_test_split(df_clean_copy, test_size=0.2, random_state=seed, stratify=df_clean_copy['pod_cut'])
    df_walidacja, df_test = train_test_split(df_reszta, test_size=0.5, random_state=seed, stratify=df_reszta['pod_cut'])

    return df_train, df_walidacja, df_test