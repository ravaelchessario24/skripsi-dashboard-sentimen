<div align="center">

<!-- HERO BANNER -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:042f2e,45:077839,100:09A750&height=210&section=header&text=Mobile%20JKN%20Sentiment%20Intelligence&fontSize=36&fontColor=ffffff&fontAlignY=38&desc=Analisis%20Sentimen%20Google%20Play%20Store%20%7C%20Hybrid%20Labeling%2C%20TF-IDF%20Bigram%20%26amp%3B%20Multinomial%20Naive%20Bayes&descAlignY=58&descSize=14" width="100%" alt="Mobile JKN Sentiment Intelligence Banner" />

<br />

<!-- LANGUAGE SWITCHER -->
<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>Bahasa Indonesia</strong>
</p>

<!-- PRIMARY CTA & KEY METRICS -->
<p>
  <a href="https://dashboard-mobilejkn.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/LIVE_DASHBOARD-OPEN_APP-09A750?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Dashboard" />
  </a>
  <a href="#evaluasi-dan-hasil-model">
    <img src="https://img.shields.io/badge/TEST_ACCURACY-94.38%25-0F172A?style=for-the-badge&logo=scikitlearn&logoColor=09A750" alt="Test Accuracy 94.38%" />
  </a>
  <a href="#evaluasi-dan-hasil-model">
    <img src="https://img.shields.io/badge/ROC--AUC-0.965-0F172A?style=for-the-badge&logo=plotly&logoColor=10B981" alt="ROC-AUC 0.965" />
  </a>
  <a href="#ringkasan-dataset">
    <img src="https://img.shields.io/badge/CORPUS-59.980_REVIEWS-0F172A?style=for-the-badge&logo=googleplay&logoColor=white" alt="59.980 Labeled Reviews" />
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
  <a href="#tentang-proyek"><strong>Tentang Proyek</strong></a> &nbsp;/&nbsp;
  <a href="#arsitektur-dan-metodologi-kdd"><strong>Metodologi KDD</strong></a> &nbsp;/&nbsp;
  <a href="#ringkasan-dataset"><strong>Dataset</strong></a> &nbsp;/&nbsp;
  <a href="#evaluasi-dan-hasil-model"><strong>Evaluasi Model</strong></a> &nbsp;/&nbsp;
  <a href="#fitur-dashboard-interaktif"><strong>Fitur Dashboard</strong></a> &nbsp;/&nbsp;
  <a href="#instalasi-dan-cara-menjalankan"><strong>Instalasi</strong></a> &nbsp;/&nbsp;
  <a href="#informasi-akademik-dan-penulis"><strong>Sitasi</strong></a>
</p>

</div>

---

## Tentang Proyek

**Analisis Sentimen Ulasan Pengguna Aplikasi Mobile JKN (BPJS Kesehatan) pada Google Play Store dengan Algoritma Naive Bayes Classifier Menggunakan Python** merupakan proyek penelitian skripsi (S-1 Teknologi Informasi, Institut Teknologi dan Bisnis Ahmad Dahlan Jakarta) yang diimplementasikan secara *end-to-end* menjadi **Dashboard Intelijen Sentimen Interaktif berbasis Streamlit**.

Sebagai kanal digital resmi BPJS Kesehatan yang melayani lebih dari **284,69 juta peserta** dengan lebih dari **50 juta unduhan** di Google Play Store, aplikasi **Mobile JKN** menerima puluhan ribu ulasan pengguna setiap tahunnya. Volume data yang tinggi membuat pemantauan keluhan teknis (seperti kendala *login*, kegagalan pengiriman kode OTP, hingga verifikasi wajah) tidak efektif bila dilakukan secara manual.

> [!IMPORTANT]
> **Kontribusi Utama Penelitian**
> Pendekatan analisis sentimen konvensional umumnya hanya mengandalkan **rating bintang** (padahal ulasan bintang 4-5 kerap tetap memuat keluhan eksplisit) serta pembobotan **Unigram** (kata tunggal) yang memutus konteks frasa keluhan. Proyek ini menyelesaikan kedua celah tersebut melalui:
> 1. **Skema *Hybrid Labeling*:** Memadukan *Rating* bintang dengan verifikasi **InSet Lexicon** yang telah dikoreksi skornya khusus domain layanan kesehatan, dilengkapi penanganan **kata negasi/kontras** dan **frasa negatif tetap**.
> 2. **Pembobotan *TF-IDF Bigram*:** Menangkap pasangan dua kata berurutan (`"tidak bisa"`, `"kode otp"`, `"verifikasi wajah"`, `"sangat membantu"`) untuk mempertahankan konteks keluhan maupun apresiasi.
> 3. **Implementasi *End-to-End*:** Model klasifikasi ringan tanpa ketergantungan GPU (`MultinomialNB`) yang terintegrasi langsung ke aplikasi web interaktif dengan fitur *batch prediction* (`.xlsx`) dan pembuatan laporan otomatis (`.pdf` & `.xlsx`).

<br />

<div align="center">

| Total Ulasan Mentah | Dataset Bersih Berlabel | Dimensi Fitur TF-IDF | Akurasi Data Uji | Recall / F1-Score | Skor ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`63.766`** | **`59.980`** | **`15.000`** | **`94,38%`** | **`98,89%` / `94,86%`** | **`0,965`** |
| <sub>Jan 2025 - Jan 2026</sub> | <sub>52,47% Positif · 47,53% Negatif</sub> | <sub>Bigram · Norm L2</sub> | <sub>Selisih Train-Test 0,73%</sub> | <sub>11.996 Data Uji</sub> | <sub>Validasi Jun 2026: 93,74%</sub> |

</div>

---

## Arsitektur dan Metodologi KDD

Seluruh alur penelitian disusun mengikuti kerangka kerja ***Knowledge Discovery in Database* (KDD)**, mulai dari akuisisi data mentah di Google Play Store hingga *deployment* dashboard prediksi interaktif:

```mermaid
flowchart TD
    A["Scraping Google Play Store<br/>63.766 Ulasan (Jan 2025 - Jan 2026)"] --> B["EDA dan Filter Bahasa (langdetect)<br/>63.463 Ulasan Bahasa Indonesia"]
    B --> C["Text Pre-processing (6 Tahap)<br/>Case Folding, Cleansing, Normalisasi, Tokenizing, Stopword, Selective Stemming<br/>62.878 Ulasan Bersih"]
    C --> D{"Skema Hybrid Labeling"}
    D -->|Rating 1 - 2| E["Label Negatif"]
    D -->|Rating 3 - 5| F["Verifikasi InSet Lexicon<br/>Koreksi Skor Domain + Negasi maks. 2 Kata"]
    F -->|Skor Positif| G["Label Positif"]
    F -->|Skor Negatif| E
    F -->|Skor 0| H["Dibuang (2.898 Noise / Netral)"]
    E --> I["Dataset Berlabel Final<br/>59.980 Ulasan (52,47% Positif, 47,53% Negatif)"]
    G --> I
    I --> J["Ekstraksi Fitur TF-IDF Bigram<br/>ngram (2, 2), max_features 15.000, norm L2"]
    J --> K["Stratified Train-Test Split (80 : 20)<br/>47.984 Data Latih, 11.996 Data Uji"]
    K --> L["Multinomial Naive Bayes<br/>alpha 1.0 (Laplace Smoothing)"]
    L --> M["Evaluasi Kinerja Model<br/>Akurasi 94,38%, F1-Score 94,86%, ROC-AUC 0,965"]
    M --> N["Streamlit Sentiment Intelligence Dashboard<br/>5 Modul Visualisasi, Prediksi Batch XLSX, Laporan PDF"]

    style A fill:#0f172a,stroke:#334155,color:#f8fafc
    style I fill:#064e3b,stroke:#10b981,color:#ffffff
    style L fill:#077839,stroke:#34d399,color:#ffffff
    style N fill:#09A750,stroke:#ffffff,color:#ffffff
```

### Rincian Teknis Pipeline

<details>
<summary><strong>01. Enam Tahap Text Pre-processing (<code>preprocessing.py</code>)</strong></summary>

<br />

| Tahap | Implementasi Teknis | Contoh Transformasi |
| :--- | :--- | :--- |
| **1. Case Folding** | Konversi seluruh karakter teks menjadi huruf kecil (`.lower()`) | `"SCAN MUKA GAGAL MULU"` → `"scan muka gagal mulu"` |
| **2. Cleansing** | Regex untuk menghapus URL, `@mention`, `#hashtag`, angka, simbol, tanda baca, dan `3.477` karakter emoji | `"bagus banget! ..."` → `"bagus banget"` |
| **3. Normalisasi** | Kamus *Colloquial Indonesian Lexicon* (`kamus_alay.csv`) + kamus domain tambahan (`satset` → `cepat`, `apk` → `aplikasi`, `gk/ga/ngga` → `tidak`) + frasa khusus (`log out` → `logout`) | `"knp gak bs login apk nya"` → `"kenapa tidak bisa login aplikasi nya"` |
| **4. Tokenizing** | Pemecahan kalimat menjadi daftar token kata menggunakan `NLTK word_tokenize` (`punkt`) | `["kenapa", "tidak", "bisa", "login", "aplikasi", "nya"]` |
| **5. Stopword Removal** | Stopword `PySastrawi` dikurangi **Whitelist** kata negasi, sentimen, & teknis (`tidak`, `bukan`, `gagal`, `login`, `otp`, `wajah`, `mudah`) + *stopword tambahan* (`nya`, `sih`, `deh`, `wkwk`) | `["kenapa", "tidak", "bisa", "login", "aplikasi"]` |
| **6. Selective Stemming** | `PySastrawi` dengan `@lru_cache` dan daftar **`kata_lindungi`** (`mempersulit`, `bermasalah`, `mempermudah`, `bermanfaat`, `perbaikan`, `gangguan`) agar makna sentimen tidak hilang | `"nonaktifkan"` → `"nonaktif"`, sedangkan `"bermasalah"` tetap utuh |

</details>

<details>
<summary><strong>02. Skema Hybrid Labeling & Koreksi Skor Domain Kesehatan</strong></summary>

<br />

Karena **InSet Lexicon** dibangun dari data *microblog* (Twitter), sejumlah kata memiliki polaritas yang menyimpang ketika diterapkan pada ulasan layanan kesehatan. Melalui audit distribusi kemunculan kata pada kelompok Rating 1-2 dibanding Rating 5, diterapkan koreksi skor berikut:

| Kategori | Contoh Kata | Skor Awal InSet | Skor Koreksi | Justifikasi Domain |
| :--- | :--- | :---: | :---: | :--- |
| **Koreksi Positif** | `membantu`, `bagus`, `sangat`, `mudah`, `mantap` | `-4` s.d. `-1` / *(tidak ada)* | **`+2` s.d. `+5`** | Dominan pada ulasan bintang 5 (`membantu`: 20,9% di Rating 5 vs 1,4% di Rating 1-2) |
| **Koreksi Negatif** | `lambat`, `kecewa`, `payah`, `dipersulit`, `gangguan` | `+1` / *(tidak ada)* | **`-1` s.d. `-4`** | Ekspresi keluhan yang terkonsentrasi pada ulasan Rating 1-2 |
| **Kata Dinetralkan** | `aplikasi`, `login`, `logout`, `masuk`, `periksa` | `-5` s.d. `+2` | **`0`** | Kata topik atau istilah teknis sistem tanpa muatan sentimen langsung |
| **Frasa Negatif Tetap** | `tidak bisa`, `tidak dapat`, `belum bisa`, `tidak ada` | `0` *(jika terpisah)* | **`-3` / `-2`** | Dihitung sebagai satu kesatuan frasa agar sinyal keluhan tidak hilang |
| **Penanganan Negasi** | `tidak`, `bukan`, `belum`, `tanpa`, `kurang`, `jangan`, `malah`, `padahal`, `tapi` | - | **Inversi (`× -1`)** | Membalik skor kata positif dalam jangkauan **≤ 2 kata** sebelumnya (contoh: `"bukan mudah"` → `-3`) |

</details>

<details>
<summary><strong>03. Konfigurasi TF-IDF Bigram & Multinomial Naive Bayes</strong></summary>

<br />

```python
# Ekstraksi Fitur TF-IDF Bigram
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

# Pelatihan Model Multinomial Naive Bayes
model = MultinomialNB(alpha=1.0)
```

</details>

---

## Ringkasan Dataset

Data diperoleh melalui *scraping* otomatis menggunakan `google-play-scraper` pada paket resmi **`app.bpjs.mobile`** di Google Play Store periode **Januari 2025 - Januari 2026** (13 bulan). Dari **63.766** ulasan mentah, dilakukan penyaringan bahasa non-Indonesia (`-303`), penghapusan teks kosong pasca *pre-processing* (`-585`), dan pembuangan ulasan berskor nol pada *Hybrid Labeling* (`-2.898`), menghasilkan **59.980 ulasan berlabel**.

### Distribusi Label Akhir *Hybrid Labeling* per Rating

| Rating | Negatif | Positif | Total Ulasan | Proporsi | Catatan Distribusi |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Bintang 1** | `20.335` (100%) | `0` (0%) | **20.335** | 34% | Langsung ditetapkan sebagai Negatif |
| **Bintang 2** | `2.550` (100%) | `0` (0%) | **2.550** | 4% | Langsung ditetapkan sebagai Negatif |
| **Bintang 3** | `1.800` (89%) | `213` (11%) | **2.013** | 3% | Mayoritas rating menengah berisi keluhan |
| **Bintang 4** | `1.139` (41%) | `1.633` (59%) | **2.772** | 5% | Proporsi kritik & apresiasi cukup berimbang |
| **Bintang 5** | `2.686` (8%) | `29.624` (92%) | **32.310** | 54% | **2.686 ulasan bintang 5 terdeteksi berisi keluhan** |
| **Total** | **`28.510` (47,53%)** | **`31.470` (52,47%)** | **`59.980`** | **100%** | Distribusi kelas akhir relatif seimbang |

> [!NOTE]
> Temuan bahwa **8% ulasan bintang 5** dan **89% ulasan bintang 3** bermuatan sentimen negatif membuktikan bahwa *Hybrid Labeling* mampu mengoreksi inkonsistensi antara angka rating dan isi teks ulasan aktual.

---

## Evaluasi dan Hasil Model

### 1. Perbandingan Metrik Performa

| Metrik Evaluasi | Data Training (`47.984`) | Data Testing (`11.996`) | Selisih (Train - Test) | Validasi Data Baru Jun 2026 (`3.417` berlabel) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `95,11%` | **`94,38%`** | `0,73%` | `93,74%` |
| **Precision** | `91,99%` | **`91,15%`** | `0,84%` | `90,80%` |
| **Recall** | `99,32%` | **`98,89%`** | `0,43%` | `96,37%` |
| **F1-Score** | `95,52%` | **`94,86%`** | `0,66%` | `93,50%` |
| **ROC-AUC** | - | **`0,965`** | - | - |

> [!TIP]
> Selisih seluruh metrik antara Data Training dan Data Testing berada **di bawah 1 poin persentase** (`0,43%` - `0,84%`), menunjukkan model tidak mengalami *overfitting* dan tetap konsisten saat diuji pada data ulasan baru di luar dataset pelatihan.

### 2. Confusion Matrix (Data Testing: `11.996` Ulasan)

| | Prediksi Negatif | Prediksi Positif |
| :--- | :---: | :---: |
| **Aktual Negatif** | **TN = `5.098`** | FP = `604` |
| **Aktual Positif** | FN = `70` | **TP = `6.224`** |

### 3. Top Bigram Dominan (Bobot Rata-rata TF-IDF)

| Peringkat | Top Bigram Positif | Bobot TF-IDF | Top Bigram Negatif | Bobot TF-IDF |
| :---: | :--- | :---: | :--- | :---: |
| **1** | `sangat membantu` | `0,129227` | `tidak bisa` | `0,047393` |
| **2** | `sangat bagus` | `0,016666` | `aplikasi tidak` | `0,017573` |
| **3** | `aplikasi sangat` | `0,016233` | `kode otp` | `0,014657` |
| **4** | `sangat mudah` | `0,012335` | `verifikasi wajah` | `0,012732` |
| **5** | `sangat baik` | `0,012209` | `otp tidak` | `0,011032` |
| **6** | `sangat bermanfaat` | `0,011647` | `tolong perbaiki` | `0,010207` |
| **7** | `bagus sangat` | `0,007460` | `gagal terus` | `0,010172` |

Berdasarkan distribusi bobot TF-IDF Bigram di atas, keluhan pengguna Mobile JKN terkonsentrasi pada kendala teknis akses dan autentikasi, terutama **pengiriman kode OTP**, **verifikasi wajah**, **kegagalan login / logout otomatis**, dan **kendala pendaftaran antrean daring**.

---

## Fitur Dashboard Interaktif

Aplikasi web dikembangkan dengan **Streamlit** mengusung antarmuka *dark-adaptive glassmorphism*, tipografi *Plus Jakarta Sans* & *Space Grotesk*, tata letak responsif (*desktop* & *mobile* dengan *auto-close sidebar drawer*), serta **Filter Rentang Waktu Global** (`Jan 25` - `Jan 26`) yang memperbarui visualisasi secara dinamis.

**Akses langsung:** [dashboard-mobilejkn.streamlit.app](https://dashboard-mobilejkn.streamlit.app/)

| No | Modul | Fitur & Visualisasi |
| :---: | :--- | :--- |
| **01** | **Halaman Utama** *(Ringkasan Eksekutif)* | Kartu KPI (Total Ulasan, Positif, Negatif), grafik **Tren Bulanan** (13 bulan), **Donut Chart** Komposisi Sentimen, dan metrik performa model pada data uji. |
| **02** | **Visualisasi Dataset** *(Statistik Dataset)* | *Pie Chart* proporsi sentimen, *Bar Chart* volume ulasan per label, **Distribusi Rating Pengguna (1-5 Bintang)**, serta rincian split *Data Training (80%)* dan *Data Testing (20%)*. |
| **03** | **Visualisasi TF-IDF Bigram** *(Pembobotan Kata)* | *Horizontal Bar Chart* **Top 20 Bigram** Positif & Negatif, **Word Cloud** per kelas, klasifikasi **Kategori Masalah Pengguna** (*Login & Akun*, *Error & Bug*, *Performa*, *Sulit Digunakan*, *Layanan & Fitur*), serta **tabel pencarian interaktif kata kunci Bigram**. |
| **04** | **Evaluasi Model** *(Evaluasi & Model)* | *Heatmap* **Confusion Matrix** (Training & Testing), **Kurva ROC (`AUC = 0,965`)**, grafik **Kata Paling Berpengaruh** (*Selisih Log-Probability* Positif - Negatif), serta kartu metrik komparatif. |
| **05** | **Prediksi Sentimen** *(Prediksi & Pelabelan Otomatis)* | Unggah file **`.xlsx`** ulasan baru (maks. 10 MB), eksekusi otomatis *pre-processing* + *Hybrid Labeling* + prediksi `MultinomialNB`, kartu metrik evaluasi, pratinjau tabel & riwayat unggahan, Word Cloud, serta tombol **Unduh Laporan PDF** dan **Unduh Hasil Prediksi (`.xlsx`)**. |

---

## Tech Stack

<div align="center">

| Layer | Teknologi & Pustaka |
| :--- | :--- |
| **Core Language** | ![Python](https://img.shields.io/badge/Python_3.13-0F172A?style=for-the-badge&logo=python&logoColor=3776AB) |
| **Machine Learning & Data** | ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-0F172A?style=for-the-badge&logo=scikitlearn&logoColor=F7931E) ![Pandas](https://img.shields.io/badge/Pandas-0F172A?style=for-the-badge&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-0F172A?style=for-the-badge&logo=numpy&logoColor=4DABCF) ![Joblib](https://img.shields.io/badge/Joblib-0F172A?style=for-the-badge&logo=python&logoColor=10B981) |
| **NLP & Data Acquisition** | ![NLTK](https://img.shields.io/badge/NLTK-0F172A?style=for-the-badge&logo=python&logoColor=38BDF8) ![PySastrawi](https://img.shields.io/badge/PySastrawi-0F172A?style=for-the-badge&logo=leaflet&logoColor=09A750) ![Google Play Scraper](https://img.shields.io/badge/Google--Play--Scraper-0F172A?style=for-the-badge&logo=googleplay&logoColor=34D399) |
| **Visualization & Web App** | ![Streamlit](https://img.shields.io/badge/Streamlit-0F172A?style=for-the-badge&logo=streamlit&logoColor=FF4B4B) ![Matplotlib](https://img.shields.io/badge/Matplotlib-0F172A?style=for-the-badge&logo=plotly&logoColor=60A5FA) ![Seaborn](https://img.shields.io/badge/Seaborn-0F172A?style=for-the-badge&logo=python&logoColor=818CF8) ![WordCloud](https://img.shields.io/badge/WordCloud-0F172A?style=for-the-badge&logo=icloud&logoColor=10B981) |
| **Environment** | ![Google Colab](https://img.shields.io/badge/Google_Colab-0F172A?style=for-the-badge&logo=googlecolab&logoColor=F9AB00) ![VS Code](https://img.shields.io/badge/VS_Code-0F172A?style=for-the-badge&logo=visualstudiocode&logoColor=007ACC) |

</div>

---

## Struktur Repositori

```text
skripsi-dashboard-sentimen/
├── README.md                # Dokumentasi (English)
├── README.id.md             # Dokumentasi (Bahasa Indonesia)
├── dashboard_streamlit.py   # Aplikasi utama Streamlit (5 modul, UI glassmorphism, ekspor PDF & XLSX)
├── preprocessing.py         # Pipeline 6 tahap text preprocessing Bahasa Indonesia
├── naive_bayes_model.pkl    # Model terlatih Multinomial Naive Bayes (alpha=1.0)
├── tfidf_vectorizer.pkl     # Vectorizer TF-IDF Bigram (15.000 fitur, normalisasi L2)
├── df_labeled.xlsx          # Dataset bersih hasil Hybrid Labeling (59.980 ulasan)
├── kamus_alay.csv           # Kamus Colloquial Indonesian Lexicon
├── requirements.txt         # Daftar dependensi library Python
├── logo bpjs.png            # Aset logo resmi BPJS Kesehatan
├── logo bpjs putih.png      # Varian logo BPJS Kesehatan warna putih
├── logo jkn.png             # Aset logo aplikasi Mobile JKN
└── .devcontainer/           # Konfigurasi dev container untuk Codespaces / VS Code
```

---

## Instalasi dan Cara Menjalankan

### Prasyarat
- **Python 3.10+** (direkomendasikan **Python 3.13**)
- **Git** dan **pip**

### Menjalankan Secara Lokal

```bash
# 1. Clone repositori
git clone https://github.com/ravaelchessario24/skripsi-dashboard-sentimen.git
cd skripsi-dashboard-sentimen

# 2. Buat dan aktifkan virtual environment (disarankan)
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 3. Instal dependensi
pip install -r requirements.txt

# 4. Jalankan dashboard Streamlit
streamlit run dashboard_streamlit.py
```

Aplikasi akan berjalan secara lokal pada **`http://localhost:8501`**.

### Format File Unggahan untuk Modul Prediksi Sentimen (`.xlsx`)

File Excel yang diunggah (maksimal **10 MB**) wajib menyertakan kolom `ulasan` dan `rating`:

| `ulasan` | `rating` |
| :--- | :---: |
| `Aplikasi sangat membantu untuk daftar antrean faskes` | `5` |
| `Kode OTP tidak masuk terus saat mau login, tolong perbaiki` | `1` |
| `Bagus sih tapi sering logout sendiri setelah update` | `4` |

---

## Informasi Akademik dan Penulis

<table>
  <tr>
    <td><strong>Judul Skripsi</strong></td>
    <td>Analisis Sentimen Ulasan Pengguna Aplikasi Mobile JKN (BPJS Kesehatan) pada Google Play Store dengan Algoritma Naive Bayes Classifier Menggunakan Python</td>
  </tr>
  <tr>
    <td><strong>Penulis</strong></td>
    <td><strong>Muhammad Ravael Chessario Ramdoni</strong> (NIM: <code>2259201010</code>)</td>
  </tr>
  <tr>
    <td><strong>Program Studi</strong></td>
    <td>S-1 Teknologi Informasi, Fakultas Teknik dan Desain</td>
  </tr>
  <tr>
    <td><strong>Institusi</strong></td>
    <td>Institut Teknologi dan Bisnis Ahmad Dahlan Jakarta (2026)</td>
  </tr>
  <tr>
    <td><strong>Dosen Pembimbing</strong></td>
    <td>
      1. Diana Yusuf, S.Kom., M.Kom.<br/>
      2. Fahrul Razi, S.Kom., M.Kom.
    </td>
  </tr>
</table>

### Sitasi (BibTeX)

```bibtex
@thesis{ramdoni2026mobilejkn,
  author  = {Muhammad Ravael Chessario Ramdoni},
  title   = {Analisis Sentimen Ulasan Pengguna Aplikasi Mobile JKN (BPJS Kesehatan) pada Google Play Store dengan Algoritma Naive Bayes Classifier Menggunakan Python},
  school  = {Institut Teknologi dan Bisnis Ahmad Dahlan Jakarta},
  year    = {2026},
  type    = {Skripsi S-1 Program Studi Teknologi Informasi},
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
