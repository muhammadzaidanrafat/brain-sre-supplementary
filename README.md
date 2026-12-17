# MySRE Backend Engine

![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![ArcadeDB](https://img.shields.io/badge/ArcadeDB-1a1a2e?style=for-the-badge)
![Supabase](https://img.shields.io/badge/Supabase-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/AI-Agentic_Reasoning-412991?style=for-the-badge&logo=openai&logoColor=white)

The canonical, asynchronous FastAPI backend for the **MySRE** ecosystem. Designed to power an intelligent, multi-tenant Knowledge Graph, this engine autonomously parses, embeds, and networks scientific literature using Agentic AI workflows.

---

## Key Capabilities

### 1. Agentic Knowledge Graph
Automatically reads uploaded literature and extracts data into **5 Scientific Pillars** (Background, Methodology, Gap, Objective, Future Work). It then acts as an autonomous agent, finding semantic relationships and weaving them into an interconnected ArcadeDB graph using LLM-based reasoning (OpenAI/Qwen).

### 2. High-Performance Asynchronous Ingestion
Prevents UI blocking and browser timeouts by utilizing FastAPI's `BackgroundTasks`. Heavy I/O operations—such as PDF parsing (`PyMuPDF`), smart chunking (`Langchain`), embedding generation (`SentenceTransformers`), and database transactions—run concurrently in dedicated thread pools.

### 3. Real-Time SSE Progress Tracking
Employs **Server-Sent Events (SSE)** via authenticated JWT streams. The backend emits highly granular progress updates (e.g., `INITIALIZING`, `PARSING_PDF`, `AI_EXTRACTION`, `GENERATING_EDGES`), allowing the frontend to present seamless floating progress indicators.

### 4. Zero-Leak Multi-Tenant Data Isolation
Implements bulletproof privacy by enforcing `user_id` and `project_id` bindings on all graph read/write operations. Every vector chunk and node utilizes a secure `composite_id` (`md5(user_id + project_id + hash)`) to strictly prevent cross-tenant data bleed.

### 5. Atomic "Double Kill" Deletion
Provides a unified deletion service that guarantees zero orphan data. A single API call orchestrates:
1. Wiping vector chunks in **Supabase Postgres**.
2. Deleting the physical PDF asset in **Supabase Storage**.
3. Safely executing `DETACH DELETE` on the interconnected nodes in **ArcadeDB**.

---

## Tech Stack

- **Framework:** FastAPI (Python 3.12)
- **Graph Database:** ArcadeDB (self-hosted, Docker)
- **Vector & Asset Storage:** Supabase (Postgres `pgvector` & Storage Buckets)
- **AI / Embeddings:** OpenAI (`text-embedding-3-small`), Alibaba DashScope (Qwen), Local `SentenceTransformers` (`multilingual-e5-small` / `all-MiniLM-L6-v2`)
- **Document Processing:** PyMuPDF (`pymupdf4llm`), Langchain Text Splitters

---

## Quick Start

### 1. Prerequisites
Ensure you have Python 3.10+ installed. You must configure the following environment variables in a `.env` file:

```env
# Server
PORT=8000
ENVIRONMENT=development
FRONTEND_URLS=http://localhost:3000

# ArcadeDB Graph DB
ARCADEDB_URI=bolt://localhost:7687
ARCADEDB_USERNAME=root
ARCADEDB_PASSWORD=your_password

# Supabase (Storage & Postgres Vector)
SUPABASE_URL=https://<your-project>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_service_role_key
SUPABASE_BUCKET=uploads
DATABASE_URL=postgresql://postgres:<password>@<host>:5432/postgres

# AI & Embeddings
OPENAI_API_KEY=sk-...
DASHSCOPE_API_KEY=sk-...
```

### 2. Installation
```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start ArcadeDB (Docker)
docker compose up -d

# Initialize Vector Indexes (One-time setup)
python scripts/graphDB-cli.py setup-indexes
```

### 3. ArcadeDB Maintenance CLI

`scripts/graphDB-cli.py` adalah CLI terpusat untuk pemeriksaan dan pemeliharaan graph
ArcadeDB. CLI membaca `ARCADEDB_URI`, `ARCADEDB_USERNAME`, dan `ARCADEDB_PASSWORD` dari
`.env`. Operasi index menggunakan HTTP ArcadeDB pada port `2480`, sedangkan operasi graph
menggunakan koneksi Bolt.

Tampilkan daftar command dan flag yang tersedia:

```bash
PYTHONPATH=. python scripts/graphDB-cli.py --help
PYTHONPATH=. python scripts/graphDB-cli.py <command> --help
```

| Command | Flag | Fungsi |
| :--- | :--- | :--- |
| `setup-indexes` | `--verify` | Membuat lima index vector `LSM_VECTOR` pada properti embedding pilar; jika digunakan, flag ini menjalankan verifikasi index serta probe vector 1536 dimensi. |
| `drop-indexes` | Tidak ada | Menghapus lima index vector pilar. Operasi ini mengubah schema ArcadeDB. |
| `clear-db` | Tidak ada | Menghapus seluruh node dan edge dari database graph. Operasi destruktif. |
| `health-check` | Tidak ada | Memeriksa kredensial, konektivitas Bolt, dan respons query ArcadeDB. |
| `rebuild-edges` | Tidak ada | Menjalankan ulang pembentukan edge `SIMILAR_*` untuk seluruh node `Literature` yang sudah ada. Dapat memerlukan banyak waktu dan panggilan LLM. |
| `reset-similarity-edges` | Tidak ada | Menghapus seluruh edge dengan tipe yang diawali `SIMILAR_`. Operasi destruktif terhadap edge, tetapi tidak menghapus node. |
| `query-similarity` | `--component`, `-c` | Membatasi hasil ke satu pilar: `background`, `methodology`, `gap`, `objective`, atau `futurework`. |
| `query-similarity` | `--min-score`, `-s` | Menampilkan edge dengan `score` minimal nilai yang diberikan. Default: `0.0`. |
| `query-similarity` | `--node`, `-n` | Membatasi node berdasarkan prefix `elementId`, `hash`, atau `article_id`. |
| `query-similarity` | `--stats-only` | Menampilkan daftar node dan statistik graph tanpa menampilkan detail edge. |
| `query-similarity` | `--no-reasoning`, `--no-summary` | Menyembunyikan teks reasoning edge pada output. Kedua flag adalah alias. |
| `update-threshold` | Tidak ada | Menghitung ulang threshold per pilar dari sampel pasangan embedding dan menulis `config/thresholds.json` hanya jika terdapat minimal 100 node baru sejak kalibrasi terakhir. |
| `quality-gate-check` | Tidak ada | Memeriksa reasoning pada seluruh edge `SIMILAR_*` terhadap aturan panjang, istilah spesifik, konektor bukti, dan pola generik. Mengembalikan exit code `2` bila ditemukan kegagalan. |
| `regression-check` | Tidak ada | Memeriksa false positive lintas domain pada corpus perikanan dan AI/vector. |

Contoh penggunaan:

```bash
# Verifikasi koneksi dan index
PYTHONPATH=. python scripts/graphDB-cli.py health-check
PYTHONPATH=. python scripts/graphDB-cli.py setup-indexes --verify

# Statistik seluruh graph
PYTHONPATH=. python scripts/graphDB-cli.py query-similarity --stats-only

# Tampilkan edge gap dengan score minimal 0.48 untuk prefix node tertentu
PYTHONPATH=. python scripts/graphDB-cli.py query-similarity \
  --component gap \
  --min-score 0.48 \
  --node '#14:'

# Audit reasoning dan regression lintas domain
PYTHONPATH=. python scripts/graphDB-cli.py quality-gate-check
PYTHONPATH=. python scripts/graphDB-cli.py regression-check
```

Command `clear-db`, `drop-indexes`, `reset-similarity-edges`, dan `rebuild-edges` dapat
mengubah data atau schema. Jalankan hanya setelah target database dan kebutuhan rollback
diverifikasi.

### 4. Run the Server
```bash
uvicorn app.main:app --reload --port 8000
```

---

## Core API Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/mcp/upload/submit` | `POST` | Accepts a PDF, saves to Storage, and dispatches a background job (Returns `202 Accepted`). |
| `/mcp/upload/stream` | `GET` | SSE endpoint returning real-time ingestion progress (Requires JWT). |
| `/api/graph/context` | `GET` | Fetches the fully isolated Knowledge Graph (`nodes` & `edges`) for visualization. |
| `/api/graph/literature/{id}` | `DELETE` | Executes the atomic "Double Kill" deletion across ArcadeDB and Supabase. |

---

*Created By Muhammad Zaidan Rafat*
