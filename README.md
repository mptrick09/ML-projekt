# Versicherungskosten vorhersagen – Machine-Learning-Übungsprojekt

Übungsprojekt zur Auffrischung meines Machine-Learning-Workflows: Vorhersage der jährlichen
Krankenversicherungskosten (`charges`) einer Person aus Alter, Geschlecht, BMI, Anzahl der Kinder,
Raucherstatus und Region.

**Notebook:** [Versicherungskosten_vorhersagen_ML.ipynb](Versicherungskosten_vorhersagen_ML.ipynb)

## Ergebnis auf einen Blick

- Bestes Modell: **lineare Regression mit zwei zusätzlichen Merkmalen**, **R² = 0,91** auf den Testdaten
- Mittlerer Fehler ≈ **2.400 USD** (Baseline-Modell: ≈ 9.900 USD)
- Wichtigste Erkenntnis: **Raucher mit einem BMI ab 30** haben deutlich höhere Kosten. Dieses
  Interaktionsmerkmal hebt das R² der linearen Regression von 0,81 auf 0,91.

## Daten

- Öffentlicher Datensatz `insurance.csv` aus dem Buch *Machine Learning with R*
  ([Quelle](https://github.com/stedy/Machine-Learning-with-R-datasets)), lokal gespeichert in
  [`data/insurance.csv`](data/insurance.csv)
- 1.338 Personen, 7 Spalten, keine fehlenden Werte
- 1 doppelte Zeile entfernt → 1.337 Datensätze

| Spalte | Bedeutung |
|---|---|
| `age` | Alter (18–64) |
| `sex` | Geschlecht |
| `bmi` | Body-Mass-Index |
| `children` | Anzahl der mitversicherten Kinder |
| `smoker` | Raucher (ja/nein) |
| `region` | Wohnregion in den USA |
| `charges` | Versicherungskosten pro Jahr in USD (Zielvariable) |

## Vorgehen

1. **Daten laden und prüfen:** Datentypen, fehlende Werte, deskriptive Statistik
2. **Datenbereinigung:** Duplikate entfernen, Kategorien prüfen
3. **Explorative Analyse:** Gruppenvergleiche (Raucher, Geschlecht, Region, Kinder),
   Korrelationen nach One-Hot-Encoding, Diagramme
4. **Feature Engineering:** `obese` (BMI ≥ 30) und `smoker_obese` (Raucher **und** BMI ≥ 30)
5. **Modellierung:** 80/20-Aufteilung in Trainings- und Testdaten, 5-fache Kreuzvalidierung,
   Vergleich von 5 Modellen
6. **Auswertung:** MAE, RMSE und R² auf den Testdaten, Analyse des besten Modells

## Explorative Analyse

![Verteilung der Kosten und Zusammenhang mit Alter und BMI](images/explorative_analyse.png)

- Die Kosten sind stark rechtsschief: Mittelwert ≈ 13.270 USD, Median ≈ 9.380 USD.
- Raucher zahlen im Schnitt ≈ 32.000 USD, Nichtraucher ≈ 8.400 USD (Korrelation 0,79).
- Das Alter erhöht die Kosten bei allen gleichmäßig.
- Der BMI allein spielt kaum eine Rolle – **bei Rauchern** springen die Kosten aber ab einem BMI von 30
  deutlich nach oben (rote Punkte rechts der gestrichelten Linie).

## Modellvergleich (Testdaten, 268 Personen)

| Modell | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|
| **Lineare Regression + Feature Engineering** | **2.369** | **4.142** | **0,907** |
| Gradient Boosting | 2.516 | 4.260 | 0,901 |
| Random Forest | 2.452 | 4.330 | 0,898 |
| Lineare Regression | 4.177 | 5.956 | 0,807 |
| Baseline (immer der Mittelwert) | 9.862 | 13.612 | −0,008 |

- **MAE:** durchschnittlicher Fehler in Dollar
- **RMSE:** wie MAE, bestraft große Fehler stärker
- **R²:** Anteil der Schwankung der Kosten, den das Modell erklärt (1,0 = perfekt)

Die Kreuzvalidierung auf den Trainingsdaten ergibt ähnliche Werte (R² ≈ 0,83–0,84). Das Ergebnis ist
also kein Zufall der Testaufteilung.

![Vorhersage gegen tatsächliche Kosten und Einfluss der Merkmale](images/bestes_modell.png)

## Erkenntnisse

- Mit dem richtigen Merkmal ist ein **einfaches, erklärbares Modell** genauso gut wie Random Forest
  und Gradient Boosting.
- **Grenze:** Bei einer Gruppe von Personen liegen die tatsächlichen Kosten weit über der Vorhersage.
  Keine der 6 Variablen erklärt diese Kosten (vermutlich Erkrankungen, die nicht im Datensatz stehen).

## Nächste Schritte

- Gradient Boosting mit `GridSearchCV` optimieren
- `log(charges)` als Zielvariable testen

## Ausführen

```bash
pip install -r requirements.txt
jupyter notebook Versicherungskosten_vorhersagen_ML.ipynb
```

Oder in VS Code mit der Jupyter-Erweiterung öffnen.

## Verwendete Werkzeuge

Python · pandas · NumPy · scikit-learn · matplotlib · Jupyter · Git/GitHub
