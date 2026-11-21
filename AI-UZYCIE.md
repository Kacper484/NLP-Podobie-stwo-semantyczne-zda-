Model: Claude (Opus 5.5)
Wpis 1: Konfiguracja środowiska:

Prompt 1 :
Przygotuj środowisko pod projekt Python w folderze "sts-projekt" (H:\STUDIA_2_STOPIE\Semestr2\NLP\Projekt).
Jest to folder do projektu z podanego w pdf temat_35_sts-benchmark projektu

Nie pisz żadnego kodu analizy ani modeli - żadnych plików .py ani .ipynb z treścią.

1. Utwórz wirtualne środowisko: python -m venv .venv (Python 3.11 jeśli dostępny).
2. Utwórz requirements.txt z pakietami (bez przypinania wersji):
   datasets, pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, torch,
   transformers, sentence-transformers, gensim, wandb, jupyter, ipykernel
3. Zainstaluj je w .venv (torch w wersji CPU).
4. Utwórz strukturę folderów (puste, z plikiem .gitkeep):
   data/  notebooks/  src/  results/plots/  results/metrics/
5. Utwórz .gitignore ignorujący: .venv/, data/, __pycache__/, *.pt, *.pth,
   *.safetensors, wandb/, .ipynb_checkpoints/
6. Utwórz puste pliki: README.md (tylko nagłówek "Temat 35: Podobieństwo
   semantyczne zdań") oraz AI-UZYCIE.md (pusty).
7. Zarejestruj kernel Jupyter o nazwie "sts-projekt".
8. Na koniec wypisz zainstalowane wersje pakietów i drzewo katalogów.

Prompt 2:

Popraw środowisko w folderze "sts-projekt". Nie twórz żadnych plików z kodem (.py, .ipynb).

1. Zainstaluj najnowszy Python 3.12.x (np. winget install Python.Python.3.12
   albo instalator z python.org). Starego 3.12.0 nie usuwaj, jeśli coś od niego zależy.
2. Usuń .venv i utwórz go od nowa na nowym 3.12.x.
3. Zainstaluj pakiety z requirements.txt (torch w wersji CPU).
4. Nadpisz requirements.txt wersjami przypiętymi (==) dla 14 pakietów z listy
   (bez zależności pośrednich), zgodnie z faktycznie zainstalowanymi wersjami.
5. W .gitignore zamień linię "data/" na:
   data/*
   !data/.gitkeep
6. Zarejestruj ponownie kernel Jupyter "sts-projekt" (nowy .venv).
7. Sprawdź: uruchom python -c "import datasets, gensim, sentence_transformers, torch; print('ok')"
   i potwierdź, że przy zamykaniu nie ma już błędu _recursion_count.
8. Wypisz wersję Pythona, wersje pakietów i wynik testu z punktu 7.


Prompt 3:
Dobra srpawć czy gitignore jest w dobrych miejscach itd itp i przygotuj mi komendy do dodania do repo na github

https://github.com/Kacper484/NLP-Podobie-stwo-semantyczne-zda-
to link do niego daj mi komende ja kcomita

Dodaj też do gitignore:
checkpoint-*/
*.bin
*.ckpt
.env
.vscode/