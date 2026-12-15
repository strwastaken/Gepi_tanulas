# 🥕 Zöldségfelismerés CNN-nel – Gépi tanulás beadandó

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/strwastaken/Gepi_tanulas/blob/main/Er%C5%91s_Levente_Beadando_G%C3%A9piTanul%C3%A1s.ipynb)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Accuracy](https://img.shields.io/badge/Teszt%20pontosság-97%25-brightgreen)

**Szerző:** Erős Levente
**Tárgy:** Gépi tanulás – beadandó feladat

Ez a projekt egy **konvolúciós neurális hálót (CNN)** valósít meg, amely zöldségeket ismer fel képek alapján. A modell 15 különböző zöldségfajtát osztályoz, és a teszthalmazon **97%-os pontosságot** ér el.

---

## 📋 Tartalomjegyzék

- [Adathalmaz](#-adathalmaz)
- [Modell felépítése](#-modell-felépítése)
- [Tanítás](#-tanítás)
- [Eredmények](#-eredmények)
- [Futtatás](#-futtatás)
- [Függőségek](#-függőségek)
- [Fájlstruktúra](#-fájlstruktúra)
- [Továbbfejlesztési lehetőségek](#-továbbfejlesztési-lehetőségek)

---

## 📦 Adathalmaz

A projekt a Kaggle-n elérhető [**Vegetable Image Dataset**](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) adatbázist használja (szerző: *misrakahmed*), amelyet a `kagglehub` csomaggal tölt le a notebook.

| Halmaz      | Képek száma | Képenként osztályonként |
|-------------|------------:|------------------------:|
| Train       |      15 000 |                   1 000 |
| Validation  |       3 000 |                     200 |
| Test        |       3 000 |                     200 |

Az adathalmaz **tökéletesen kiegyensúlyozott**, így nem volt szükség osztálysúlyozásra vagy újramintavételezésre.

**A 15 osztály:**
`Bean` (bab), `Bitter_Gourd` (keserű tök), `Bottle_Gourd` (lopótök), `Brinjal` (padlizsán), `Broccoli` (brokkoli), `Cabbage` (káposzta), `Capsicum` (paprika), `Carrot` (sárgarépa), `Cauliflower` (karfiol), `Cucumber` (uborka), `Papaya` (papaya), `Potato` (burgonya), `Pumpkin` (sütőtök), `Radish` (retek), `Tomato` (paradicsom).

### Előfeldolgozás

- A képek átméretezése **64×64** pixelre
- Pixelértékek normalizálása `[0, 1]` tartományba (`rescale = 1/255`)
- Batch méret: **64**
- Címkék formátuma: `sparse` (egész számok)
- A teszthalmaz `shuffle=False` módban van, hogy a predikciók és a valós címkék sorrendje egyezzen

---

## 🧠 Modell felépítése

Szekvenciális Keras CNN, **693 327 paraméterrel** (~2,64 MB):

```
Input (64×64×3)
│
├─ Conv2D(32, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
├─ Conv2D(64, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
├─ Conv2D(128, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
│
├─ Flatten
├─ Dense(128, ReLU) → Dropout(0.5)
├─ Dense(64, ReLU)
└─ Dense(15, Softmax)
```

| Paraméter típus   |   Darab |
|-------------------|--------:|
| Összes            | 693 327 |
| Tanítható         | 692 879 |
| Nem tanítható     |     448 |

**Tervezési döntések:**
- **BatchNormalization** – stabilabb és gyorsabb tanulás
- **Dropout (0.5)** – overfitting csökkentése a teljesen összekötött rétegnél
- **Softmax kimenet** – valószínűségi eloszlás a 15 osztályra

---

## 🏋️ Tanítás

| Hiperparaméter  | Érték                              |
|-----------------|------------------------------------|
| Optimalizáló    | Adam                               |
| Veszteségfüggvény | Sparse Categorical Crossentropy  |
| Metrika         | Accuracy                           |
| Max. epochok    | 15                                 |
| Batch méret     | 64                                 |
| Early Stopping  | `val_loss`, `patience=3`, `restore_best_weights=True` |

Az **Early Stopping** a 9. epochban leállította a tanítást, és visszaállította a legjobb validációs veszteséget adó súlyokat (a 6. epochból).

| Epoch | Train acc | Val acc | Val loss |
|------:|----------:|--------:|---------:|
|     1 |    0.5527 |  0.1900 |   6.1502 |
|     3 |    0.8457 |  0.8903 |   0.3451 |
|     6 |    0.9277 |**0.9700** | **0.1202** |
|     9 |    0.9527 |  0.9017 |   0.3994 |

---

## 📊 Eredmények

| Halmaz     | Pontosság |
|------------|----------:|
| Validation |     97,0% |
| **Test**   | **97,0%** |

### Osztályonkénti teljesítmény (teszthalmaz)

| Osztály       | Precision | Recall | F1-score |
|---------------|----------:|-------:|---------:|
| Bean          |      0.97 |   0.98 |     0.97 |
| Bitter_Gourd  |      0.98 |   0.99 |     0.99 |
| Bottle_Gourd  |      0.98 |   0.99 |     0.99 |
| Brinjal       |      0.97 |   0.92 |     0.95 |
| Broccoli      |      0.97 |   0.97 |     0.97 |
| Cabbage       |      0.94 |   0.96 |     0.95 |
| Capsicum      |      0.98 |   0.97 |     0.98 |
| Carrot        |      0.99 |   1.00 |     0.99 |
| Cauliflower   |      0.94 |   0.98 |     0.96 |
| Cucumber      |      0.99 |   0.94 |     0.96 |
| Papaya        |      0.93 |   0.97 |     0.95 |
| Potato        |      0.99 |   0.98 |     0.98 |
| Pumpkin       |      0.96 |   0.96 |     0.96 |
| Radish        |      0.98 |   0.98 |     0.98 |
| Tomato        |      0.98 |   0.93 |     0.96 |
| **Macro avg** |  **0.97** | **0.97** | **0.97** |

**Megfigyelések:**
- A legjobban felismert osztály a **sárgarépa** (F1 = 0.99, recall = 1.00) és a **keserű tök / lopótök** (F1 = 0.99).
- A leggyengébb recall a **padlizsánnál** (0.92) és a **paradicsomnál** (0.93) látható.
- A **káposzta**, **karfiol** és **papaya** precisionje valamivel alacsonyabb (0.93–0.94), ami a hasonló alakú/színű osztályok közti keveredésre utal (lásd a notebookban a konfúziós mátrixot).

> ⚠️ **Megjegyzés a tanulási görbékről:** a validációs veszteség epochról epochra erősen ingadozik (pl. 0.12 → 0.49 → 0.41), míg a tanítási veszteség folyamatosan csökken. Ez instabil validációs viselkedésre utal, ezért a végső modell a legjobb validációs epoch (6.) súlyait használja.

---

## 🚀 Futtatás

### Google Colab (ajánlott)

1. Kattints a fenti **Open In Colab** gombra
2. Válaszd a **Runtime → Change runtime type → GPU** opciót (gyorsabb tanításhoz)
3. Futtasd le sorban az összes cellát (**Runtime → Run all**)

### Lokálisan

```bash
# 1. Repó klónozása
git clone https://github.com/strwastaken/Gepi_tanulas.git
cd Gepi_tanulas

# 2. Függőségek telepítése
pip install tensorflow numpy matplotlib scikit-learn kagglehub jupyter

# 3. Notebook indítása
jupyter notebook Erős_Levente_Beadando_GépiTanulás.ipynb
```

> 🔑 Az adathalmaz letöltéséhez a `kagglehub` használatakor szükség lehet Kaggle API hitelesítésre (`~/.kaggle/kaggle.json`).

---

## 📚 Függőségek

| Csomag         | Felhasználás                                   |
|----------------|------------------------------------------------|
| `tensorflow` / `keras` | Modell építése, tanítása, kiértékelése |
| `numpy`        | Numerikus műveletek                            |
| `matplotlib`   | Vizualizáció (eloszlás, görbék, mátrix)        |
| `scikit-learn` | Classification report, konfúziós mátrix        |
| `kagglehub`    | Adathalmaz letöltése a Kaggle-ről              |

---

## 📁 Fájlstruktúra

```
Gepi_tanulas/
├── Erős_Levente_Beadando_GépiTanulás.ipynb   # Fő notebook (adatbetöltés → tanítás → kiértékelés)
└── README.md                                  # Ez a fájl
```

**A notebook felépítése:**

1. Adathalmaz letöltése (`kagglehub`)
2. Mappastruktúra beazonosítása (train / validation / test)
3. Könyvtárak importálása
4. Adatbetöltők létrehozása (`ImageDataGenerator`)
5. Feltáró elemzés – osztályeloszlás és mintaképek
6. Modell definiálása
7. Fordítás és összegzés
8. Tanítás Early Stoppinggal
9. Tanulási görbék (loss és accuracy)
10. Validációs és teszt kiértékelés
11. Classification report és konfúziós mátrix

---

## 🔧 Továbbfejlesztési lehetőségek

- **Adatbővítés (data augmentation):** forgatás, tükrözés, zoom a robusztusabb általánosításért
- **Nagyobb bemeneti felbontás** (pl. 128×128) a finomabb részletek megőrzéséhez
- **Transfer learning:** előtanított hálók (MobileNetV2, EfficientNet, ResNet) finomhangolása
- **Tanulási ráta ütemezés** (`ReduceLROnPlateau`) a validációs veszteség ingadozásának csökkentésére
- **Hiperparaméter-optimalizálás** (Keras Tuner)
- A kód modernizálása: `Input(shape=...)` réteg használata az `input_shape` argumentum helyett (a notebook figyelmeztetést ad erre)

---

## 📄 Licenc és hivatkozás

Az adathalmaz a Kaggle-n, a szerzője által megadott licenc alatt érhető el. A projekt oktatási célú beadandó feladat.
