# Grammar Analysis Service (Google Cloud Run Functions)

Layanan analisis tata bahasa (*Grammar Analysis*) berbasis **`answerdotai/ModernBERT-base` + Deep Biaffine Dependency Parser & Native Constituency Decoder (ONNX)** dan Functions Framework yang dioptimalkan untuk komunikasi berkinerja tinggi **Backend-to-Backend** dengan **Zero PyTorch Dependency di Runtime**.

---

## 📁 Struktur Proyek

```text
grammar-analyzer-engine/
├── .github/
│   └── workflows/
│       └── deploy.yml        # CI/CD Pipeline ke Cloud Run Functions (Build-time model baking)
├── src/
│   ├── assets/
│   │   └── best_production/  # Aset model produksi (best_production.onnx, labels, tokenizer)
│   ├── onnx_engine.py        # Zero-PyTorch ONNX Runtime Inference & CKY Decoder Engine
│   ├── core.py               # Hierarchical Grammar Analyzer (Layers 1 - 3)
│   ├── main.py               # Functions Framework HTTP Entrypoint & Model Caching
│   ├── requirements.txt      # Dependensi Runtime Cloud Functions (onnxruntime + tokenizers)
│   └── .gcloudignore         # File filter untuk deployment
├── test/
│   ├── test_core.py          # Unit test untuk analyzer core, CKY decoder, & ONNX engine
│   └── test_main.py          # Unit test untuk HTTP endpoint & health check
├── .gitignore
├── .gcloudignore
├── requirements.txt
└── README.md
```

---

## ⚡ Fitur Model & Peningkatan Arsitektur

Model ini adalah hasil fine-tuning **ModernBERT-base** dengan arsitektur **Joint Universal POS (UPOS) + Deep Biaffine Dependency Parsing + Native Constituency** yang dilatih pada dataset Universal Dependencies v2.14 (**UD-EWT + UD-GUM**):

- **Backbone**: `answerdotai/ModernBERT-base` via **ONNX Runtime** (Zero-PyTorch).
- **Layer 1 (Lexical & Tokens)**: Surface form, character offset, dan lemmatisasi.
- **Layer 2 (Morphology & POS)**: Universal POS (`upos`), Penn Treebank tags (`xpos`), dan fitur morfologi (`token.morph`) dengan penjelasan bahasa Indonesia.
- **Layer 3 (Syntax & Dependencies)**: Universal Dependency Parsing berbasis matriks Biaffine untuk identifikasi relasi S-P-O-K dan hierarki klausa/frasa.

### 📊 Hasil Benchmark Akurasi (Test Set UD-EWT + UD-GUM)

| Metrik Evaluasi | Model Lama (ELECTRA) | Model Baru (DeBERTa Biaffine) | Peningkatan |
| :--- | :--- | :--- | :--- |
| **UPOS Accuracy** | 97.38% | **97.69%** | **+0.31%** (Error turun ~12%) |
| **UAS (Struktur Pohon)** | 89.67% | **93.92%** | **+4.25%** (Error turun ~41%) |
| **LAS (Struktur + Label)** | 86.50% | **91.85%** | **+5.35%** (Error turun ~40%) |

### 🚀 Efisiensi Deployment Google Cloud Run Functions

| Karakteristik | Model Lama (PyTorch) | Model Baru (INT8 ONNX) | Efisiensi |
| :--- | :--- | :--- | :--- |
| **Runtime Dependencies** | `torch` + `spacy-transformers` | `onnxruntime` + `tokenizers` | **Zero PyTorch!** |
| **Alokasi RAM GCP** | 2048 MB | **1024 MB** (Aktif ~380 MB) | **Hemat 50% biaya RAM** |
| **Cold Start Latency** | 4.5 – 6.5 detik | **~1.05 detik** | **4x lebih cepat** |
| **Waktu Inferensi/Kalimat** | ~60 ms | **~28 ms** | **2x lebih responsif** |

---

## 🚀 Persiapan GitHub Actions CI/CD ke Google Cloud

Otomatisasi deployment menggunakan **Google Cloud Run Functions (Gen 2)**:

### 1. Buat Service Account di Google Cloud Console
```bash
export PROJECT_ID="nama-project-gcp-anda"
gcloud config set project $PROJECT_ID

# 1. Aktifkan API yang dibutuhkan
gcloud services enable cloudfunctions.googleapis.com run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# 2. Buat Service Account untuk GitHub Actions
gcloud iam service-accounts create github-deployer --display-name="GitHub Actions Cloud Run Function Deployer"

# 3. Berikan Roles / Izin yang diperlukan
export SA_EMAIL="github-deployer@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud projects add-iam-policy-binding $PROJECT_ID --member="serviceAccount:${SA_EMAIL}" --role="roles/cloudfunctions.developer"
gcloud projects add-iam-policy-binding $PROJECT_ID --member="serviceAccount:${SA_EMAIL}" --role="roles/run.developer"
gcloud projects add-iam-policy-binding $PROJECT_ID --member="serviceAccount:${SA_EMAIL}" --role="roles/iam.serviceAccountUser"
gcloud projects add-iam-policy-binding $PROJECT_ID --member="serviceAccount:${SA_EMAIL}" --role="roles/storage.admin"

# 4. Generate Key JSON
gcloud iam service-accounts keys create sa-key.json --iam-account=${SA_EMAIL}
```

### 2. Tambahkan Secrets di Repository GitHub
Buka repository Anda di GitHub: **Settings** -> **Secrets and variables** -> **Actions** -> **New repository secret**:

| Secret Name | Deskripsi / Contoh Nilai |
| :--- | :--- |
| `GCP_PROJECT_ID` | ID Project GCP Anda |
| `GCP_SA_KEY` | Seluruh isi file `sa-key.json` |
| `GCP_REGION` | *(Opsional)* `asia-southeast2` (Jakarta) |
| `GCP_FUNCTION_NAME` | *(Opsional)* `grammar-analyzer` |

---

## 🧪 Menjalankan Pengujian Lokal

```bash
# Menjalankan seluruh Unit Test (11 tests)
python -m unittest discover -s test

# Menjalankan Local Dev Server di port 8080
python src/main.py
```

### Contoh Request HTTP POST (cURL)
```bash
curl -X POST http://localhost:8080/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "The clever engineer fixes the server in the data center."}'
```
