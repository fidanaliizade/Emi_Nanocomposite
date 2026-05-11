# Proqramı Necə İşlətmək Olar — Tam Bələdçi

> Salam! Bu bələdçi proqramı işlətməyi sənə addım-addım öyrədəcək.
> Heç bir proqramlaşdırma biliyin olmasa belə, bu təlimata baxaraq hər şeyi edə bilərsən!

---

## Bu proqram nədir?

Bu proqram **elektromaqnit şüalanmadan qorunma** üçün nanokompozit materialların
modelləşdirilməsi ilə məşğuldur. Yəni — müxtəlif materialların elektromaqnit dalğaları
nə qədər yaxşı blokladığını hesablayır, maşın öyrənməsi istifadə edir və ən yaxşı
material dizaynını tapır.

Proqram iki üsulla işlədilə bilər:

- **Terminal (əmr xətti)** — hamı üçün əsas üsul
- **Veb sayt (brauzer)** — daha gözəl, interaktiv üsul

---

## ADDIM 1 — Proqramı yüklə (lazımlı kitabxanalar)

> Bunu yalnız BİR DƏFƏ etmək lazımdır!

Terminal aç (Linux-da `Ctrl + Alt + T` düymələrinə bas) və aşağıdakı əmri kopyala-yapışdır:

```bash
cd emi_nanocomposite_project
```

> Bu əmr sözün düzü "proqramın qovluğuna get" deməkdir.

İndi bu əmri yazıb Enter bas:

```bash
pip3 install -r requirements.txt --break-system-packages
```

> Bu əmr proqramın işləmək üçün lazım olan bütün alətləri avtomatik yükləyir.
> Bir az gözlə — internet sürətindən asılı olaraq 1-5 dəqiqə çəkə bilər.

Bitdikdən sonra belə bir şey görəcəksən (uğurlu olduğunun işarəsi):

```
Successfully installed numpy scipy matplotlib scikit-learn pandas streamlit
```

---

## ADDIM 2 — Proqramı işlət (Terminal versiyası) - WEB VERSIYA DAHA RAHATDIR! -> ADDIM 3e bax

Terminaldə bu əmri yaz:

```bash
python3 main.py
```

Enter bas və... proqram işləyir! 🎉

Ekranda belə şeylər görəcəksən:

```
************************************************************
  EMI NANOCOMPOSITE SHIELDING — FULL SIMULATION
************************************************************

============================================================
  MODULE 1 — SHIELDING THEORY
============================================================
...
```

> Bu o deməkdir ki, proqram 6 modul üzrə sıra ilə hesablamalar aparır.
> Hər şey bitənə qədər gözlə (təxminən 1-2 dəqiqə).

Bitdikdən sonra:

- **8 ədəd qrafik** `outputs/figures/` qovluğuna qeyd ediləcək
- **Excel-ə bənzər cədvəl** (CSV faylı) `data/literature_dataset.csv` faylına yazılacaq
- Terminaldə nəticə cədvəli görəcəksən

---

## ADDIM 3 — Veb Sayt versiyasını aç (Streamlit)

> Bu daha gözəl, rəngli bir interfeysdə proqramı işlətməyə imkan verir!

Terminaldə bu əmri yaz:

```bash
streamlit run app.py
```

Sonra brauzerini aç (Chrome, Firefox — fərq etməz) və ünvan çubuğuna bu yazdıqları yaz:

```
http://localhost:8501
```

Enter bas — veb sayt açılacaq!

---

## Veb Saytda Nə Var?

Veb sayt **7 nişandan (tab)** ibarətdir. Hər nişan proqramın bir hissəsini göstərir:

| Nişan                    | Nə edir?                                             |
| ------------------------ | ---------------------------------------------------- |
| **1 · Shielding Theory** | Material seç, qalınlıq seç — SE dəyərini görürsən    |
| **2 · Effective Medium** | Material qarışığının keçiriciliyini hesablayır       |
| **3 · Percolation**      | Hansı materialın nə zaman keçirici olduğunu göstərir |
| **4 · Multilayer TMM**   | Çoxqatlı qalxan dizaynını analiz edir                |
| **5 · ML Predictor**     | Maşın öyrənməsi modeli ilə SE-ni proqnozlaşdırır     |
| **6 · Optimizer**        | Ən yüngül + ən effektiv material dizaynını tapır     |
| **7 · About**            | Layihə haqqında məlumat və elmi mənbələr             |

> Hər nişanda sürüşdürücülər (slider) var — onları sürüşdürərək nəticənin
> necə dəyişdiyini real vaxtda görə bilərsən!

---

## Nəticələri Harada Tapmaq Olar?

Proqram işləyib bitdikdən sonra bütün çıxış faylları bu yerlərdədir:

### Qrafiklər — `outputs/figures/` qovluğu

| Fayl adı                     | Nə göstərir?                                    |
| ---------------------------- | ----------------------------------------------- |
| `se_vs_frequency.png`        | Hər material üçün SE-nin tezliyə görə dəyişməsi |
| `se_heatmap.png`             | SE-nin qalınlıq × tezlik istilik xəritəsi       |
| `percolation_curves.png`     | Keçiriciliyin doldurucu miqdarına görə əyrisi   |
| `multilayer_comparison.png`  | Hərbi vs mülki çoxqatlı qalxanların müqayisəsi  |
| `radar_chart.png`            | 6 materialın 5 ölçütə görə radar diaqramı       |
| `ml_predicted_vs_actual.png` | ML modelinin proqnozu vs həqiqi dəyər           |
| `feature_importance.png`     | Hansı xüsusiyyət SE-yə ən çox təsir edir        |
| `pareto_front.png`           | Çəki vs qoruyuculuq kompromisi (Pareto cəbhəsi) |

### Verilənlər cədvəli — `data/literature_dataset.csv`

Bu fayl 500 sətirlik sintetik datasetdir. Excel-də aça bilərsən!

---

## Tez-tez Soruşulan Suallar

**S: "ModuleNotFoundError" xətası görürəm, nə edim?**

C: ADDIM 1-i yenidən et:

```bash
pip3 install -r requirements.txt --break-system-packages
```

---

**S: "python3: command not found" xətası var**

C: Python qurulmayıb. Bu əmri yaz:

```bash
sudo apt install python3 python3-pip -y
```

Sonra yenidən cəhd et.

---

**S: Streamlit açılmır, brauzer boş görünür**

C: Brauzer ünvan çubuğuna dəqiq bu ünvanı yaz:

```
http://localhost:8501
```

Və ya `http://127.0.0.1:8501` cəhd et.

---

**S: Proqram çox uzun çəkir, normal-dır?**

C: Bəli, tamamilə normaldır:

- `python3 main.py` — 1-2 dəqiqə çəkir (6 modul ardıcıl işləyir)
- Streamlit ilk dəfə açılarkən — 30-60 saniyə çəkə bilər

---

**S: Hər dəfə işlətməkdə nəyi yeniləmək lazımdır?**

C: Heç nəyi. Hər dəfə yalnız bu qədər:

```bash
python3 main.py
```

və ya

```bash
streamlit run app.py
```

---

## Layihənin Strukturu (Sadə İzah)

```
emi_nanocomposite_project/
│
├── main.py           ← Hər şeyi başladan əsas fayl
├── app.py            ← Veb sayt (Streamlit)
├── config.py         ← Material məlumat bazası
├── requirements.txt  ← Lazımlı kitabxanalar siyahısı
│
├── modules/          ← Hesablama modulları
│   ├── shielding_theory.py   (Modul 1)
│   ├── effective_medium.py   (Modul 2)
│   ├── percolation.py        (Modul 3)
│   ├── multilayer_tmm.py     (Modul 4)
│   ├── ml_predictor.py       (Modul 5)
│   ├── optimizer.py          (Modul 6)
│   └── visualizer.py         (Qrafiklər)
│
├── data/             ← Verilənlər cədvəli buraya yazılır
└── outputs/figures/  ← Bütün qrafiklər buraya yazılır
```

> Sən yalnız `main.py` və `app.py` faylları ilə işləyəcəksən.
> Digər faylları dəyişdirməyə ehtiyac yoxdur!

---

## Qısa Xülasə — 3 Əmr Bilmək Kifayətdir

```bash
# 1. Proqramın qovluğuna keç (bunu yalnız bir dəfə)
cd emi_nanocomposite_project

# 2. Kitabxanaları yüklə (bunu yalnız bir dəfə)
pip3 install -r requirements.txt --break-system-packages

# 3a. Terminal versiyasını işlət
python3 main.py

# 3b. Veb versiyasını işlət
streamlit run app.py
```

---

_Bu layihə "Elektromaqnit Şüalanmadan Hərbi və Mülki Avadanlıqların Qorunması üçün Nanokompozit Materialların Modelləşdirilməsi və Dizaynı" mövzusunda universitет tədqiqat layihəsidir._
