# 🤖 KI und Maschinelles Lernen (KIML)

**Information Engineering (Bachelor) · 6. Semester · HAW Hamburg · Wahlpflichtmodul**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

## 📖 Über das Modul

Dieses Repository dokumentiert meine praktischen Übungen im Wahlpflichtmodul **KI und Maschinelles Lernen** meines Bachelorstudiums Information Engineering. Im Mittelpunkt stehen die Anwendung, Konfiguration und Optimierung von Machine-Learning-Modellen anhand praxisnaher Datensätze aus dem Handel, der Musikbranche, der Agrartechnologie und der Forstwirtschaft.

Die Übungen verbinden theoretische Grundlagen mit Modelltraining, Datenvorverarbeitung, Hyperparameter-Tuning und der Auswahl geeigneter Bewertungsmetriken. Die bereitgestellten Skriptvorlagen bilden die Grundlage; mein eigener Beitrag liegt insbesondere in der Auswahl und Anpassung der Modellarchitekturen und Hyperparameter.

## 🧠 Lerninhalte und Kompetenzen

| Bereich | Kenntnisse und Lernziele |
| --- | --- |
| 🧠 Deep Learning | Feedforward-Netze, Dense-Schichten, ReLU, lineare Ausgaben, Adam, MSE und MAE |
| 🎯 Supervised Learning | Regression, binäre Klassifikation und Mehrklassenklassifikation |
| 🧩 Unsupervised Learning | K-Means, Clusterzentren, Elbow-Methode und WCSS (geplant) |
| 🌳 Entscheidungsbäume | Gini-Unreinheit, Entropie, Informationsgewinn und Begrenzung der Baumkomplexität (geplant) |
| 🧹 Data Preprocessing | Ordinal Encoding, Standardisierung, Min-Max-Skalierung und Merkmalsgewichtung |
| ⚙️ Model Optimization | Hyperparameter-Tuning, Lernrate, Epochen, Kernel, Regularisierung und Generalisierung |
| 📊 Model Evaluation | R², MCC, ARI, Macro-F1 und Lernkurven; Umgang mit ungleichen Klassenhäufigkeiten |
| 🐍 Python & Data Science | NumPy, pandas, Matplotlib, TensorFlow/Keras, scikit-learn und CSV-Export |

## 🗂️ Aufgabenübersicht

| Aufgabe | Algorithmus | Problemtyp | Mindestscore | Status |
| --- | --- | --- | --- | --- |
| 01 · Diamantenpreise | Neuronales Netzwerk | Regression | R² ≥ 0,85 | ✅ Bearbeitet |
| 02 · Musikklassifikation | Support Vector Machine | Binäre Klassifikation | MCC ≥ 0,70 | ✅ Bearbeitet |
| 03 · Bohnensorten | K-Means | Clustering | ARI ≥ 0,65 | 📌 Geplant |
| 04 · Waldbedeckung | Entscheidungsbaum | Mehrklassenklassifikation | Macro-F1 ≥ 0,65 | 📌 Geplant |

Die Mindestwerte sind Vorgaben des Moduls, keine gemessenen Ergebnisse. Die tatsächlichen Scores des Bewertungsservers liegen hier noch nicht vor.

## 💎 Aufgabe 1 – Neuronale Netzwerke

**Ziel:** Automatische Vorhersage des Diamantenpreises in US-Dollar anhand von Karatgewicht, Schliff, Farbe und Reinheit.

Die bereitgestellte Datenpipeline kodiert die geordneten Kategorien mit `OrdinalEncoder` und standardisiert die Eingaben mit `StandardScaler`. Das trainierte Feedforward-Netz gibt einen kontinuierlichen Preis aus. Trainings- und Validierungsverlust werden zur Beurteilung des Lernverlaufs visualisiert.

### Meine Modellkonfiguration

```text
4 Eingabemerkmale → Dense(256, ReLU) → Dense(256, ReLU)
                 → Dense(256, ReLU) → Dense(256, ReLU)
                 → Dense(1, linear) → Preis (USD)
```

| Parameter | Wert |
| --- | --- |
| Lernrate | `0.0001` |
| Epochen | `350` |
| Kostenfunktion | `mse` |
| Optimierer | Adam |
| Batch Size (Vorlage) | `128` |
| Validierungsanteil (Vorlage) | `10 %` |

**Bewertung:** [R²-Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html), Mindestwert 0,85. R² beschreibt die Modellgüte relativ zur Vorhersage des Mittelwerts.

**Dateien:** [Python-Skript](neuronale_netzwerke.py) · [Vorhersagen](nnResultData.csv) (10.000 Preise)

**Datensatz:** [Diamonds – Kaggle](https://www.kaggle.com/datasets/shivam2503/diamonds/data)

## 🎵 Aufgabe 2 – Support Vector Machines

**Ziel:** Automatische Einordnung von Musiktracks in `-1` (Acoustic/Chill) oder `1` (High-Energy Party) anhand mathematischer Audioeigenschaften: Danceability, Energy, Speechiness, Liveness, Valence und Tempo.

Die bereitgestellte Pipeline standardisiert die Merkmale und trainiert einen `SVC`. Meine Konfiguration verwendet einen RBF-Kernel für nichtlineare Entscheidungsgrenzen sowie eine automatische Klassengewichtung.

### Meine Modellkonfiguration

| Parameter | Wert |
| --- | --- |
| Kernel | `rbf` |
| C | `0.8` |
| Gamma | `0.22` |
| Class Weight | `balanced` |
| Skalierung (Vorlage) | `StandardScaler` |

**Bewertung:** [Matthews Correlation Coefficient (MCC)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.matthews_corrcoef.html), Mindestwert 0,70. Der MCC berücksichtigt alle vier Felder der binären Konfusionsmatrix und eignet sich auch für ungleich verteilte Klassen.

**Dateien:** [Python-Skript](support_vector_machines.py) · [Vorhersagen](svmResultData.csv) (5.000 Labels)

**Datensatz:** [Spotify Tracks – Kaggle](https://www.kaggle.com/datasets/darrylljk/spotify-tracks)

## 🫘 Aufgabe 3 – K-Means Clustering

> Geplant – Implementierung und Ergebnisse folgen.

**Ziel:** Automatische Gruppierung von Bohnen in natürliche Sorten anhand von zwölf numerischen geometrischen Merkmalen, ohne bekannte Klassenlabels beim Training. Dazu gehören Fläche, Umfang, Achsenlängen, Exzentrizität, Rundheit und Kompaktheit.

**Geplante Experimente:**

- Bestimmung der Clusteranzahl `K` mit Elbow-Methode und WCSS.
- Vergleich von keiner Skalierung, Min-Max-Skalierung und Standardisierung.
- Vergleich von `random` und `k-means++` zur Initialisierung der Clusterzentren.
- Anpassung der Anzahl der Neustarts (`N_ATTEMPTS`) und der Merkmalsgewichte (`FEATURE_WEIGHTS`).

**Bewertung:** [Adjusted Rand Index (ARI)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html), Mindestwert 0,65. Der ARI misst die Übereinstimmung mit den tatsächlichen Sorten unabhängig von der Nummerierung der Cluster und korrigiert für zufällige Übereinstimmung.

## 🌲 Aufgabe 4 – Entscheidungsbäume

> Geplant – Implementierung und Ergebnisse folgen.

**Ziel:** Vorhersage einer von sieben Waldbedeckungsklassen anhand von 54 geografischen und ökologischen Merkmalen pro 30 × 30 m großer Waldparzelle. Die Eingaben umfassen unter anderem Höhe, Hangneigung, Entfernungen, Schattierungswerte sowie One-Hot-kodierte Wildnisgebiete und Bodentypen.

**Geplante Experimente:**

- `MAX_DEPTH`: maximale Baumtiefe.
- `CRITERION`: Vergleich von `gini` und `entropy`.
- `MIN_SAMPLES_LEAF` und `MIN_SAMPLES_SPLIT`: Begrenzung kleiner Blätter und Verzweigungen.
- `MAX_FEATURES`: Anzahl der pro Aufteilung betrachteten Merkmale.
- Untersuchung von Overfitting und der Erkennung seltener Klassen.

**Bewertung:** [Macro-F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), Mindestwert 0,65. Alle sieben Klassen gehen gleichgewichtet in den Score ein.

**Datensatz:** [Forest Covertype – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/31/covertype)

## 🚀 Ausführung

Die vorhandenen Python-Skripte sind Exporte aus Google Colab und nutzen `google.colab.files` für den Download. Sie sind für die Ausführung in Google Colab vorgesehen. Für eine lokale Ausführung müssten insbesondere der Colab-Import und die Download-Aufrufe angepasst werden.

1. Das gewünschte Python-Skript in Google Colab öffnen bzw. in ein Notebook übernehmen.
2. Die benötigten Bibliotheken importieren und die Trainings- und Testdaten laden. Die Skripte beziehen diese aus dem [öffentlichen Kurs-Datensatzrepository](https://github.com/TNemes-3141/kiml-gn-public-datasets).
3. Das Modell konfigurieren, trainieren und Vorhersagen erzeugen.
4. Die erzeugte `result.csv` herunterladen. Die gespeicherten Abgabedateien sind hier zur Unterscheidung als `nnResultData.csv` bzw. `svmResultData.csv` benannt.

## 📁 Repository-Struktur

```text
KI-und-Maschinelles-Lernen/
├── README.md
├── neuronale_netzwerke.py
├── nnResultData.csv
├── support_vector_machines.py
└── svmResultData.csv
```

Weitere Aufgaben werden nach ihrer Bearbeitung ergänzt. Originalarchive mit Kursvorlagen und Datensätzen werden nur bei entsprechender Freigabe zur Weiterveröffentlichung aufgenommen.

## 🎓 Akademischer Kontext

Dieses Repository dient der Dokumentation meines Lernfortschritts. Die Aufgabenstellungen, Ausgangsskripte und aufbereiteten Kursdaten stammen aus dem Lehrmodul; die ursprünglichen Datensatzquellen sind oben verlinkt. Es handelt sich um akademische Übungen, nicht um kommerzielle Projekte für die in den Aufgaben beschriebenen Unternehmen.

**GitHub:** [Raghad-Altahan](https://github.com/Raghad-Altahan)
