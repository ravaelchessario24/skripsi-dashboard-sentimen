<div align="center">

<!-- HERO BANNER -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:042f2e,45:077839,100:09A750&height=210&section=header&text=Mobile%20JKN%20Sentiment%20Intelligence&fontSize=36&fontColor=ffffff&fontAlignY=38&desc=Google%20Play%20Store%20Sentiment%20Analysis%20%7C%20Hybrid%20Labeling%2C%20TF-IDF%20Bigram%20%26amp%3B%20Multinomial%20Naive%20Bayes&descAlignY=58&descSize=14" width="100%" alt="Mobile JKN Sentiment Intelligence Banner" />

<br />

<!-- LANGUAGE SWITCHER -->
<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.id.md">Bahasa Indonesia</a>
</p>

<!-- PRIMARY CTA & KEY METRICS -->
<p>
  <a href="https://dashboard-mobilejkn.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/LIVE_DASHBOARD-OPEN_APP-09A750?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Dashboard" />
  </a>
  <a href="#model-evaluation-and-results">
    <img src="https://img.shields.io/badge/TEST_ACCURACY-94.38%25-0F172A?style=for-the-badge&logo=scikitlearn&logoColor=09A750" alt="Test Accuracy 94.38%" />
  </a>
  <a href="#model-evaluation-and-results">
    <img src="https://img.shields.io/badge/ROC--AUC-0.965-0F172A?style=for-the-badge&logo=plotly&logoColor=10B981" alt="ROC-AUC 0.965" />
  </a>
  <a href="#dataset-summary">
    <img src="https://img.shields.io/badge/CORPUS-59%2C980_REVIEWS-0F172A?style=for-the-badge&logo=googleplay&logoColor=white" alt="59,980 Labeled Reviews" />
  </a>
</p>

<!-- SECONDARY STACK & ACADEMIC PILLS -->
<p>
  <img src="https://img.shields.io/badge/Python-3.13-1E293B?style=flat-square&logo=python&logoColor=3776AB" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-1E293B?style=flat-square&logo=streamlit&logoColor=FF4B4B" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Classifier-MultinomialNB-1E293B?style=flat-square&logo=scikitlearn&logoColor=F7931E" alt="MultinomialNB" />
  <img src="https://img.shields.io/badge/Vectorization-TF--IDF_Bigram-1E293B?style=flat-square&logo=numpy&logoColor=4DABCF" alt="TF-IDF Bigram" />
  <img src="https://img.shields.io/badge/Thesis-ITB_Ahmad_Dahlan_2026-1E293B?style=flat-square&logo=academia&logoColor=white" alt="ITB Ahmad Dahlan 2026" />
</p>

<br />

<!-- NAVIGATION -->
<p>
  <a href="#about-the-project"><strong>About</strong></a> &nbsp;/&nbsp;
  <a href="#kdd-architecture-and-methodology"><strong>KDD Methodology</strong></a> &nbsp;/&nbsp;
  <a href="#dataset-summary"><strong>Dataset</strong></a> &nbsp;/&nbsp;
  <a href="#model-evaluation-and-results"><strong>Evaluation</strong></a> &nbsp;/&nbsp;
  <a href="#interactive-dashboard-features"><strong>Dashboard</strong></a> &nbsp;/&nbsp;
  <a href="#installation-and-usage"><strong>Installation</strong></a> &nbsp;/&nbsp;
  <a href="#academic-information-and-citation"><strong>Citation</strong></a>
</p>

</div>

---

## About the Project

**Sentiment Analysis of Mobile JKN (BPJS Kesehatan) User Reviews on Google Play Store Using the Naive Bayes Classifier Algorithm in Python** is an undergraduate thesis project (B.Sc. in Information Technology, Institut Teknologi dan Bisnis Ahmad Dahlan Jakarta) implemented end-to-end as an **Interactive Sentiment Intelligence Dashboard built with Streamlit**.

As the official digital service channel of Indonesia's national health insurance provider (BPJS Kesehatan), serving over **284.69 million participants** with more than **50 million downloads** on Google Play Store, **Mobile JKN** receives tens of thousands of user reviews every year. This high volume makes manual monitoring of technical complaints (such as login failures, OTP delivery issues, and face verification errors) impractical.

> [!IMPORTANT]
> **Key Research Contributions**
> Conventional sentiment analysis pipelines often rely solely on **star ratings** (even though 4-5 star reviews frequently contain explicit complaints) and **Unigram** weighting (single words that break complaint phrase context). This project addresses both gaps through:
> 1. **Hybrid Labeling Scheme:** Combines star ratings with a domain-adjusted **InSet Lexicon** tailored for healthcare services, supported by **negation/contrast handling** and **fixed negative phrase rules**.
> 2. **TF-IDF Bigram Vectorization:** Captures consecutive two-word phrases (`"tidak bisa"`, `"kode otp"`, `"verifikasi wajah"`, `"sangat membantu"`) to preserve the context of both complaints and praise.
> 3. **End-to-End Implementation:** Deploys a lightweight, GPU-free classifier (`MultinomialNB`) directly into an interactive web app featuring **batch prediction** (`.xlsx`) and automated report generation (`.pdf` & `.xlsx`).

<br />

<div align="center">

| Raw Reviews Scraped | Clean Labeled Dataset | TF-IDF Feature Space | Test Accuracy | Recall / F1-Score | ROC-AUC Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`63,766`** | **`59,980`** | **`15,000`** | **`94.38%`** | **`98.89%` / `94.86%`** | **`0.965`** |
| <sub>Jan 2025 - Jan 2026</sub> | <sub>52.47% Positive · 47.53% Negative</sub> | <sub>Bigram · L2 Norm</sub> | <sub>Train-Test Gap 0.73%</sub> | <sub>11,996 Test Samples</sub> | <sub>Jun 2026 Validation: 93.74%</sub> |

</div>

---

## KDD Architecture and Methodology

The entire workflow follows the ***Knowledge Discovery in Database* (KDD)** framework, from raw Google Play Store data acquisition to interactive dashboard deployment:

```mermaid
flowchart TD
    A["Google Play Store Scraping<br/>63,766 Reviews (Jan 2025 - Jan 2026)"] --> B["EDA and Language Filtering (langdetect)<br/>63,463 Indonesian Reviews"]
    B --> C["Text Pre-processing (6 Stages)<br/>Case Folding, Cleansing, Normalization, Tokenizing, Stopwords, Selective Stemming<br/>62,878 Clean Reviews"]
    C --> D{"Hybrid Labeling Scheme"}
    D -->|Rating 1 - 2| E["Negative Label"]
    D -->|Rating 3 - 5| F["InSet Lexicon Verification<br/>Domain Score Adjustment + Negation max 2 Words"]
    F -->|Positive Score| G["Positive Label"]
    F -->|Negative Score| E
    F -->|Score 0| H["Removed (2,898 Noise / Neutral)"]
    E --> I["Final Labeled Dataset<br/>59,980 Reviews (52.47% Positive, 47.53% Negative)"]
    G --> I
    I --> J["TF-IDF Bigram Feature Extraction<br/>ngram (2, 2), max_features 15,000, L2 norm"]
    J --> K["Stratified Train-Test Split (80 : 20)<br/>47,984 Training, 11,996 Testing"]
    K --> L["Multinomial Naive Bayes<br/>alpha 1.0 (Laplace Smoothing)"]
    L --> M["Model Performance Evaluation<br/>Accuracy 94.38%, F1-Score 94.86%, ROC-AUC 0.965"]
    M --> N["Streamlit Sentiment Intelligence Dashboard<br/>5 Visualization Modules, Batch XLSX Prediction, PDF Reports"]

    style A fill:#0f172a,stroke:#334155,color:#f8fafc
    style I fill:#064e3b,stroke:#10b981,color:#ffffff
    style L fill:#077839,stroke:#34d399,color:#ffffff
    style N fill:#09A750,stroke:#ffffff,color:#ffffff
```

### Technical Pipeline Details

<details>
<summary><strong>01. Six-Stage Indonesian Text Pre-processing (<code>preprocessing.py</code>)</strong></summary>

<br />

| Stage | Technical Implementation | Example Transformation |
| :--- | :--- | :--- |
| **1. Case Folding** | Converts all characters to lowercase (`.lower()`) | `"SCAN MUKA GAGAL MULU"` → `"scan muka gagal mulu"` |
| **2. Cleansing** | Regex removal of URLs, `@mentions`, `#hashtags`, digits, symbols, punctuation, and `3,477` emoji characters | `"bagus banget! ..."` → `"bagus banget"` |
| **3. Normalization** | *Colloquial Indonesian Lexicon* (`kamus_alay.csv`) + domain slang dictionary (`satset` → `cepat`, `apk` → `aplikasi`, `gk/ga/ngga` → `tidak`) + compound phrases (`log out` → `logout`) | `"knp gak bs login apk nya"` → `"kenapa tidak bisa login aplikasi nya"` |
| **4. Tokenizing** | Splits sentences into word tokens using `NLTK word_tokenize` (`punkt`) | `["kenapa", "tidak", "bisa", "login", "aplikasi", "nya"]` |
| **5. Stopword Removal** | `PySastrawi` stopwords minus a **Whitelist** of negation, sentiment, and technical terms (`tidak`, `bukan`, `gagal`, `login`, `otp`, `wajah`, `mudah`) + custom fillers (`nya`, `sih`, `deh`, `wkwk`) | `["kenapa", "tidak", "bisa", "login", "aplikasi"]` |
| **6. Selective Stemming** | `PySastrawi` with `@lru_cache` and a protected-word list **`kata_lindungi`** (`mempersulit`, `bermasalah`, `mempermudah`, `bermanfaat`, `perbaikan`, `gangguan`) to preserve sentiment polarity | `"nonaktifkan"` → `"nonaktif"`, while `"bermasalah"` stays intact |

</details>

<details>
<summary><strong>02. Hybrid Labeling Scheme & Healthcare Domain Score Calibration</strong></summary>

<br />

Because **InSet Lexicon** was built from microblog (Twitter) data, several words carry mismatched polarity when applied to healthcare app reviews. Based on word-distribution audits comparing Rating 1-2 against Rating 5 reviews, the following score adjustments were applied:

| Category | Example Words | Initial InSet Score | Calibrated Score | Domain Justification |
| :--- | :--- | :---: | :---: | :--- |
| **Positive Calibration** | `membantu`, `bagus`, `sangat`, `mudah`, `mantap` | `-4` to `-1` / *(missing)* | **`+2` to `+5`** | Dominant in 5-star reviews (`membantu`: 20.9% in Rating 5 vs 1.4% in Rating 1-2) |
| **Negative Calibration** | `lambat`, `kecewa`, `payah`, `dipersulit`, `gangguan` | `+1` / *(missing)* | **`-1` to `-4`** | Complaint expressions concentrated in Rating 1-2 reviews |
| **Neutralized Terms** | `aplikasi`, `login`, `logout`, `masuk`, `periksa` | `-5` to `+2` | **`0`** | Neutral topic words or system terms with no inherent sentiment |
| **Fixed Negative Phrases** | `tidak bisa`, `tidak dapat`, `belum bisa`, `tidak ada` | `0` *(when split)* | **`-3` / `-2`** | Scored as a single phrase unit so complaint signals are preserved |
| **Negation Handling** | `tidak`, `bukan`, `belum`, `tanpa`, `kurang`, `jangan`, `malah`, `padahal`, `tapi` | - | **Inversion (`× -1`)** | Flips positive word scores within a window of **≤ 2 preceding words** (e.g., `"bukan mudah"` → `-3`) |

</details>

<details>
<summary><strong>03. TF-IDF Bigram & Multinomial Naive Bayes Configuration</strong></summary>

<br />

```python
# TF-IDF Bigram Feature Extraction
vectorizer = TfidfVectorizer(
    ngram_range=(2, 2),
    min_df=2,
    max_df=0.95,
    max_features=15000,
    sublinear_tf=False,
    use_idf=True,
    smooth_idf=True,
    norm="l2",
)

# Multinomial Naive Bayes Model Training
model = MultinomialNB(alpha=1.0)
```

</details>

---

## Dataset Summary

Reviews were collected automatically via `google-play-scraper` from the official **`app.bpjs.mobile`** package on Google Play Store covering **January 2025 - January 2026** (13 months). Starting from **63,766** raw reviews, non-Indonesian reviews (`-303`), empty post-preprocessing rows (`-585`), and zero-score neutral entries (`-2,898`) were filtered out, resulting in **59,980 labeled reviews**.

### Final *Hybrid Labeling* Distribution by Star Rating

| Star Rating | Negative | Positive | Total Reviews | Share | Distribution Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1 Star** | `20,335` (100%) | `0` (0%) | **20,335** | 34% | Directly assigned as Negative |
| **2 Stars** | `2,550` (100%) | `0` (0%) | **2,550** | 4% | Directly assigned as Negative |
| **3 Stars** | `1,800` (89%) | `213` (11%) | **2,013** | 3% | Majority of mid-tier ratings express complaints |
| **4 Stars** | `1,139` (41%) | `1,633` (59%) | **2,772** | 5% | Balanced mix of constructive criticism and praise |
| **5 Stars** | `2,686` (8%) | `29,624` (92%) | **32,310** | 54% | **2,686 five-star reviews detected as complaints** |
| **Total** | **`28,510` (47.53%)** | **`31,470` (52.47%)** | **`59,980`** | **100%** | Well-balanced final binary class distribution |

> [!NOTE]
> Discovering that **8% of 5-star reviews** and **89% of 3-star reviews** carry negative sentiment demonstrates that *Hybrid Labeling* effectively corrects mismatches between numeric ratings and actual review text.

---

## Model Evaluation and Results

### 1. Performance Metrics Comparison

| Evaluation Metric | Training Set (`47,984`) | Test Set (`11,996`) | Gap (Train - Test) | Out-of-Time Validation Jun 2026 (`3,417` labeled) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `95.11%` | **`94.38%`** | `0.73%` | `93.74%` |
| **Precision** | `91.99%` | **`91.15%`** | `0.84%` | `90.80%` |
| **Recall** | `99.32%` | **`98.89%`** | `0.43%` | `96.37%` |
| **F1-Score** | `95.52%` | **`94.86%`** | `0.66%` | `93.50%` |
| **ROC-AUC** | - | **`0.965`** | - | - |

> [!TIP]
> The train-test gap across every metric stays **below 1 percentage point** (`0.43%` - `0.84%`), confirming strong generalization without overfitting, further validated on unseen June 2026 review data.

### 2. Confusion Matrix (Test Set: `11,996` Reviews)

| | Predicted Negative | Predicted Positive |
| :--- | :---: | :---: |
| **Actual Negative** | **TN = `5,098`** | FP = `604` |
| **Actual Positive** | FN = `70` | **TP = `6,224`** |

### 3. Top Dominant Bigrams (Mean TF-IDF Weight)

| Rank | Top Positive Bigrams | TF-IDF Weight | Top Negative Bigrams | TF-IDF Weight |
| :---: | :--- | :---: | :--- | :---: |
| **1** | `sangat membantu` *(very helpful)* | `0.129227` | `tidak bisa` *(cannot)* | `0.047393` |
| **2** | `sangat bagus` *(very good)* | `0.016666` | `aplikasi tidak` *(app does not)* | `0.017573` |
| **3** | `aplikasi sangat` *(app very)* | `0.016233` | `kode otp` *(OTP code)* | `0.014657` |
| **4** | `sangat mudah` *(very easy)* | `0.012335` | `verifikasi wajah` *(face verification)* | `0.012732` |
| **5** | `sangat baik` *(very well)* | `0.012209` | `otp tidak` *(OTP not)* | `0.011032` |
| **6** | `sangat bermanfaat` *(very useful)* | `0.011647` | `tolong perbaiki` *(please fix)* | `0.010207` |
| **7** | `bagus sangat` *(really great)* | `0.007460` | `gagal terus` *(keeps failing)* | `0.010172` |

Based on the TF-IDF Bigram weights above, Mobile JKN user complaints are concentrated around access and authentication friction, especially **OTP code delivery**, **face verification**, **login failures / forced logouts**, and **online healthcare queue registration**.

---

## Interactive Dashboard Features

The web application is built with **Streamlit**, featuring a *dark-adaptive glassmorphism* interface, *Plus Jakarta Sans* & *Space Grotesk* typography, responsive layout (*desktop* & *mobile* with an *auto-close sidebar drawer*), and a **Global Date Range Filter** (`Jan 25` - `Jan 26`) that dynamically updates all visualizations.

**Live App:** [dashboard-mobilejkn.streamlit.app](https://dashboard-mobilejkn.streamlit.app/)

| No | Module | Features & Visualizations |
| :---: | :--- | :--- |
| **01** | **Executive Overview** *(Halaman Utama)* | KPI cards (Total, Positive, Negative Reviews), **13-Month Sentiment Trend** chart, **Sentiment Composition Donut Chart**, and test-set model metrics. |
| **02** | **Dataset Analytics** *(Visualisasi Dataset)* | Sentiment proportion *Pie Chart*, label volume *Bar Chart*, **User Rating Distribution (1-5 Stars)**, and *Training (80%)* vs *Testing (20%)* split breakdown. |
| **03** | **TF-IDF Bigram Explorer** *(Visualisasi TF-IDF Bigram)* | **Top 20 Positive & Negative Bigrams** *Horizontal Bar Charts*, class-specific **Word Clouds**, **User Issue Categories** (*Login & Account*, *Errors & Bugs*, *Performance*, *Usability*, *Services & Features*), and an **interactive Bigram keyword search table**. |
| **04** | **Model Evaluation** *(Evaluasi Model)* | **Confusion Matrix Heatmaps** (Training & Testing), **ROC Curve (`AUC = 0.965`)**, **Most Influential Features** chart (*Log-Probability Difference* Positive - Negative), and comparative metric cards. |
| **05** | **Batch Sentiment Prediction** *(Prediksi Sentimen)* | Upload new **`.xlsx`** review files (max 10 MB), run automated *pre-processing* + *Hybrid Labeling* + `MultinomialNB` inference, view evaluation cards, table preview, upload history, Word Cloud, plus **Download PDF Report** and **Download Predictions (`.xlsx`)** buttons. |

---

## Tech Stack

<div align="center">

| Layer | Technologies & Libraries |
| :--- | :--- |
| **Core Language** | ![Python](https://img.shields.io/badge/Python_3.13-0F172A?style=for-the-badge&logo=python&logoColor=3776AB) |
| **Machine Learning & Data** | ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-0F172A?style=for-the-badge&logo=scikitlearn&logoColor=F7931E) ![Pandas](https://img.shields.io/badge/Pandas-0F172A?style=for-the-badge&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-0F172A?style=for-the-badge&logo=numpy&logoColor=4DABCF) ![Joblib](https://img.shields.io/badge/Joblib-0F172A?style=for-the-badge&logo=python&logoColor=10B981) |
| **NLP & Data Acquisition** | ![NLTK](https://img.shields.io/badge/NLTK-0F172A?style=for-the-badge&logo=python&logoColor=38BDF8) ![PySastrawi](https://img.shields.io/badge/PySastrawi-0F172A?style=for-the-badge&logo=leaflet&logoColor=09A750) ![Google Play Scraper](https://img.shields.io/badge/Google--Play--Scraper-0F172A?style=for-the-badge&logo=googleplay&logoColor=34D399) |
| **Visualization & Web App** | ![Streamlit](https://img.shields.io/badge/Streamlit-0F172A?style=for-the-badge&logo=streamlit&logoColor=FF4B4B) ![Matplotlib](https://img.shields.io/badge/Matplotlib-0F172A?style=for-the-badge&logo=plotly&logoColor=60A5FA) ![Seaborn](https://img.shields.io/badge/Seaborn-0F172A?style=for-the-badge&logo=python&logoColor=818CF8) ![WordCloud](https://img.shields.io/badge/WordCloud-0F172A?style=for-the-badge&logo=icloud&logoColor=10B981) |
| **Environment** | ![Google Colab](https://img.shields.io/badge/Google_Colab-0F172A?style=for-the-badge&logo=googlecolab&logoColor=F9AB00) ![VS Code](https://img.shields.io/badge/VS_Code-0F172A?style=for-the-badge&logo=visualstudiocode&logoColor=007ACC) |

</div>

---

## Repository Structure

```text
skripsi-dashboard-sentimen/
├── README.md                # Documentation (English)
├── README.id.md             # Documentation (Bahasa Indonesia)
├── dashboard_streamlit.py   # Main Streamlit app (5 modules, glassmorphism UI, PDF & XLSX export)
├── preprocessing.py         # 6-stage Indonesian text preprocessing pipeline
├── naive_bayes_model.pkl    # Trained Multinomial Naive Bayes model (alpha=1.0)
├── tfidf_vectorizer.pkl     # Fitted TF-IDF Bigram vectorizer (15,000 features, L2 norm)
├── df_labeled.xlsx          # Clean dataset from Hybrid Labeling (59,980 reviews)
├── kamus_alay.csv           # Colloquial Indonesian Lexicon slang dictionary
├── requirements.txt         # Python dependency list
├── logo bpjs.png            # Official BPJS Kesehatan logo
├── logo bpjs putih.png      # White variant of BPJS Kesehatan logo
├── logo jkn.png             # Mobile JKN application logo
└── .devcontainer/           # Dev container configuration for Codespaces / VS Code
```

---

## Installation and Usage

### Prerequisites
- **Python 3.10+** (**Python 3.13** recommended)
- **Git** and **pip**

### Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/ravaelchessario24/skripsi-dashboard-sentimen.git
cd skripsi-dashboard-sentimen

# 2. Create and activate a virtual environment (recommended)
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit dashboard
streamlit run dashboard_streamlit.py
```

The application will be available locally at **`http://localhost:8501`**.

### Upload File Format for Batch Sentiment Prediction (`.xlsx`)

Uploaded Excel files (max **10 MB**) must include `ulasan` and `rating` columns:

| `ulasan` | `rating` |
| :--- | :---: |
| `Aplikasi sangat membantu untuk daftar antrean faskes` | `5` |
| `Kode OTP tidak masuk terus saat mau login, tolong perbaiki` | `1` |
| `Bagus sih tapi sering logout sendiri setelah update` | `4` |

---

## Academic Information and Citation

<table>
  <tr>
    <td><strong>Thesis Title</strong></td>
    <td>Analisis Sentimen Ulasan Pengguna Aplikasi Mobile JKN (BPJS Kesehatan) pada Google Play Store dengan Algoritma Naive Bayes Classifier Menggunakan Python</td>
  </tr>
  <tr>
    <td><strong>Author</strong></td>
    <td><strong>Muhammad Ravael Chessario Ramdoni</strong> (Student ID: <code>2259201010</code>)</td>
  </tr>
  <tr>
    <td><strong>Study Program</strong></td>
    <td>B.Sc. in Information Technology, Faculty of Engineering and Design</td>
  </tr>
  <tr>
    <td><strong>Institution</strong></td>
    <td>Institut Teknologi dan Bisnis Ahmad Dahlan Jakarta (2026)</td>
  </tr>
  <tr>
    <td><strong>Supervisors</strong></td>
    <td>
      1. Diana Yusuf, S.Kom., M.Kom.<br/>
      2. Fahrul Razi, S.Kom., M.Kom.
    </td>
  </tr>
</table>

### Citation (BibTeX)

```bibtex
@thesis{ramdoni2026mobilejkn,
  author  = {Muhammad Ravael Chessario Ramdoni},
  title   = {Analisis Sentimen Ulasan Pengguna Aplikasi Mobile JKN (BPJS Kesehatan) pada Google Play Store dengan Algoritma Naive Bayes Classifier Menggunakan Python},
  school  = {Institut Teknologi dan Bisnis Ahmad Dahlan Jakarta},
  year    = {2026},
  type    = {Undergraduate Thesis, Information Technology},
  url     = {https://github.com/ravaelchessario24/skripsi-dashboard-sentimen}
}
```

---

<div align="center">

<a href="https://github.com/ravaelchessario24">
  <img src="https://img.shields.io/badge/GitHub-ravaelchessario24-0F172A?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Profile" />
</a>
<a href="https://dashboard-mobilejkn.streamlit.app/">
  <img src="https://img.shields.io/badge/Live_App-Mobile_JKN_Dashboard-09A750?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Dashboard" />
</a>

<br /><br />

<!-- FOOTER WAVE -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:042f2e,45:077839,100:09A750&height=105&section=footer" width="100%" alt="Footer Wave" />

</div>
