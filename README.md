# Temat 35: Podobieństwo semantyczne zdań

**Zespół:**
- Kacper Kaszuba, nr albumu: 64866, e-mail: dsw64866@student.ideis.pl
- Maria Duda, nr albumu: 64858, e-mail: dsw64858@student.ideis.pl

**Uruchamianie**
1.  `python -m venv .venv` + aktywacja
2. `pip install -r requirements.txt`
3. Jupiter `notebooks/etap1.ipynb` z kernelem `sts-projekt`
4. Uwaga: Na razie jest wersja CPU, przy zmianie na GPU należy: `torch==2.15.0+cpu` i usunąc linie `--extra-index-url`


**Stan prac:**
- środowisko
- wczytanie STS-B (8628 par)
- skalowanie etykiet do 0-5
- deduplikacja: uśrednienie ocen powtórzonych par 8567 par po czyszczeniu
- EDA: historgram etykiet, długość zdań, proporcje koszyków, przykładowe pary
- funkcje metryk: Pearson, Spearman, MSE, rozpiętość predykcji
baseline MiniLM + crosline z kalibracją regresją liniową na walidacji
wariant TF-IDF + cosine
- tabela wyników i scatter predykcja vs etykieta
- wstepna analiza błędów obu modeli

| Wariant | Pearson | Spearman | MSE | min pred | max pred | std pred | std prawdziwe |
|---|---|---|---|---|---|---|---|
| Sam MiniLM | 0.847 | 0.830 | 5.584 | -0.157 | 1.000 | 0.258 | 1.484 |
| MiniLM regresja | 0.847 | 0.830 | 0.624 | -1.151 | 4.435 | 1.247 | 1.484 |
| MiniLM regresja clip | 0.850 | 0.830 | 0.614 | 0.000 | 4.435 | 1.212 | 1.484 |
| Tf-IDF regresja | 0.701 | 0.689 | 1.126 | 0.714 | 4.819 | 1.080 | 1.484 |
| Tf-IDF regresja clip | 0.701 | 0.689 | 1.126 | 0.714 | 4.819 | 1.080 | 1.484 |

**Kolejne kroki:**
- fine-tuning
- pooling IDF
- LLM
- wandb
- testy na kilku seedach

**Link do wandb**
[MiniLM](https://forge.coreweave.com/wandb/kacperkaszuba03-kacper-kaszuba/sts-benchmark/runs/jm6wicdm)

[TF-IDF](https://forge.coreweave.com/wandb/kacperkaszuba03-kacper-kaszuba/sts-benchmark/runs/p74elvqg)

[Cały](https://forge.coreweave.com/wandb/kacperkaszuba03-kacper-kaszuba/sts-benchmark?nw=nwuserkacperkaszuba03)