# Grammar Analysis Service (Google Cloud Run Functions)

Layanan analisis tata bahasa (*Grammar Analysis*) berbasis spaCy & Functions Framework yang dioptimalkan untuk komunikasi **Backend-to-Backend**.

---

## 📁 Struktur Proyek

```text
Grammary Analysis/
├── .github/
│   └── workflows/
│       └── deploy.yml        # CI/CD Pipeline ke Cloud Run Functions
├── src/
│   ├── core.py               # Hierarchical Grammar Analyzer (Layer 1 - 3)
│   ├── main.py               # Functions Framework HTTP Entrypoint
│   ├── requirements.txt      # Dependensi Runtime Cloud Functions
│   └── .gcloudignore         # File filter untuk deployment
├── test/
│   ├── test_core.py          # Unit test untuk analyzer core
│   └── test_main.py          # Unit test untuk HTTP endpoint
├── .gitignore
├── .gcloudignore
├── requirements.txt
└── README.md
```

---

## 🚀 Persiapan GitHub Actions CI/CD ke Google Cloud

Untuk mengaktifkan otomatisasi deployment ke **Google Cloud Run Functions (Gen 2)**, ikuti 3 langkah berikut:

### 1. Buat Service Account di Google Cloud Console
Buka Cloud Shell atau terminal lokal:

```bash
# Set Project ID
export PROJECT_ID="nama-project-gcp-anda"
gcloud config set project $PROJECT_ID

# 1. Aktifkan API yang dibutuhkan
gcloud services enable   cloudfunctions.googleapis.com   run.googleapis.com   cloudbuild.googleapis.com   artifactregistry.googleapis.com

# 2. Buat Service Account untuk GitHub Actions
gcloud iam service-accounts create github-deployer   --display-name="GitHub Actions Cloud Run Function Deployer"

# 3. Berikan Roles / Izin yang diperlukan
export SA_EMAIL="github-deployer@${PROJECT_ID}.iam.gserviceaccount.com"

# Role untuk deploy Cloud Functions
gcloud projects add-iam-policy-binding $PROJECT_ID   --member="serviceAccount:${SA_EMAIL}"   --role="roles/cloudfunctions.developer"

# Role untuk mengelola Cloud Run Service (Gen 2 adalah Cloud Run)
gcloud projects add-iam-policy-binding $PROJECT_ID   --member="serviceAccount:${SA_EMAIL}"   --role="roles/run.developer"

# Role Service Account User
gcloud projects add-iam-policy-binding $PROJECT_ID   --member="serviceAccount:${SA_EMAIL}"   --role="roles/iam.serviceAccountUser"

# Role untuk Build & Storage
gcloud projects add-iam-policy-binding $PROJECT_ID   --member="serviceAccount:${SA_EMAIL}"   --role="roles/storage.admin"

# 4. Generate Key JSON
gcloud iam service-accounts keys create sa-key.json   --iam-account=${SA_EMAIL}
```

### 2. Tambahkan Secrets di Repository GitHub
Buka repository Anda di GitHub: **Settings** -> **Secrets and variables** -> **Actions** -> **New repository secret**:

| Secret Name | Deskripsi / Contoh Nilai |
| :--- | :--- |
| `GCP_PROJECT_ID` | ID Project GCP Anda (misal: `my-nlp-project-123`) |
| `GCP_SA_KEY` | Seluruh isi file `sa-key.json` yang baru di-generate |
| `GCP_REGION` | *(Opsional)* `asia-southeast2` (Jakarta) atau `asia-southeast1` (Singapura) |
| `GCP_FUNCTION_NAME` | *(Opsional)* `grammar-analyzer` |

### 3. Push ke GitHub
Setiap kali Anda melakukan `git push` ke branch `main`, GitHub Actions akan:
1. Menjalankan seluruh Unit Test (**CI**).
2. Jika tes lulus, otomatis mendeploy fungsi ke **Cloud Run Functions Gen 2** (**CD**).

---

## 🧪 Menjalankan Pengujian Lokal

```bash
# Menjalankan seluruh Unit Test
python -m unittest discover -s test

# Menjalankan Local Dev Server
python src/main.py
```
