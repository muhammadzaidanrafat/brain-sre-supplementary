# MySRE Evaluation Supplementary

## Tujuan dan aturan penggunaan

Direktori ini menyimpan script, dataset, output model, dan hasil evaluasi untuk eksperimen MySRE. Panduan ini menjelaskan fungsi script, semua argumen CLI, urutan menjalankan pipeline, dan lokasi output default.

Jalankan perintah dari root repo backend-sre/backend-sre dengan environment Python project aktif, misalnya:

~~~bash
source .venv/bin/activate
~~~

Sebelum menjalankan script yang memakai AI, pastikan konfigurasi AI Gateway tersedia di file .env root backend-sre/backend-sre/. Script yang memakai database juga memerlukan konfigurasi ArcadeDB/PostgreSQL yang benar. Harness wajib dijalankan dengan MYSRE_EVALUATION_ENV=test. Tidak perlu menjalankan server FastAPI terpisah untuk harness karena script membuka app lifespan dalam prosesnya sendiri.

Semua script executable menerima --help untuk menampilkan daftar argumen. Modul helper tidak dijalankan langsung.

Semua default output runner diarahkan ke direktori kerja tanpa prefix FINAL-. Direktori FINAL-* menyimpan artefak final. Jangan arahkan opsi output custom ke direktori FINAL-*.

## Peta direktori

| Direktori | Isi / fungsi |
|---|---|
| evaluation-scripts/ | Runner, generator synthetic reference, evaluator, helper, dan report generator. |
| SAMPLE-PDF/ | 60 PDF input default untuk generator synthetic node, baseline, Old MySRE, dan MySRE harness. |
| SYNTHETIC-DATASET/ | Area kerja synthetic reference. Disalin dari dataset final sebagai titik awal; generator menulis ke area ini. |
| EVALUATION-OUTPUT/ | Area kerja cache, hasil evaluasi, matrix edge, dan report/grafik. Disalin dari hasil evaluasi final sebagai titik awal. |
| BASELINE-OUTPUT/ | Output dan cache yang dibuat run_baseline.py. |
| OLD-MYSRE-OUTPUT/ | Output dan cache yang dibuat run_old_mysre.py. |
| MYSRE-OUTPUT/ | Output harness per project ID. |
| MODEL-OUTPUTS/RUNS/ | Arsip export harness dari run terdahulu. Default harness sekarang menulis ke MYSRE-OUTPUT/. |
| FINAL-MODEL-OUTPUTS/ | Artefak final node, edge, dan cache untuk baseline, MySRE, dan Old MySRE. |
| FINAL-SYNTHETIC-DATASET/ | Synthetic node dan edge reference final, workbook anotasi, serta context bundle final. |
| FINAL-EVALUATION-OUTPUT/ | Salinan final hasil evaluasi, matrix, cache, PDF, dan gambar laporan. |

## Daftar script

| Script | Fungsi | Output default |
|---|---|---|
| ablation_report.py | Membuat grafik dan PDF perbandingan dari hasil evaluasi node dan matrix edge yang sudah ada. Tidak menjalankan AI judge. | EVALUATION-OUTPUT/FIGURES/node/ dan EVALUATION-OUTPUT/FIGURES/edge/ |
| backend_sre_harness.py | Ingestion MySRE dari PDF, ekspor node/edge, status run, audit, dan cleanup run-scoped. | MYSRE-OUTPUT/{project_id}/ |
| deepeval_adapter.py | Adapter untuk menghubungkan evaluator node dengan DeepEval dan AI Gateway. | Tidak menulis file sendiri. |
| evaluation_prompts.py | Rubric, schema, dan prompt evaluator. AI judge orchestrator digunakan untuk node. | Tidak menulis file. |
| evaluation_utils.py | Fungsi bantu untuk memuat input, cache, hasil evaluator, matrix, dan report. | EVALUATION-OUTPUT/CACHE/, RESULTS/, REPORT/, serta artefak pendukung. |
| orchestrator_evaluator.py | AI judge untuk node per pillar; mode matrix menghitung TP/FP/FN/TN edge per pillar tanpa LLM. | EVALUATION-OUTPUT/CACHE/, RESULTS/, dan MATRIX/. |
| run_baseline.py | Menghasilkan node dan edge baseline dari PDF dengan parsing + LLM. | BASELINE-OUTPUT/NODE/, EDGE/, dan CACHE/. |
| run_old_mysre.py | Menjalankan flow parsing, ekstraksi node, dan edge Old MySRE. | OLD-MYSRE-OUTPUT/NODE/, EDGE/, dan CACHE/. |
| synthetic_edge_references_generator.py | Menghasilkan synthetic edge reference per pasangan artikel beserta audit dan cache. | SYNTHETIC-DATASET/EDGE/, EDGE/AUDIT/, dan SYNTHETIC-DATASET/CACHE/. |
| synthetic_node_references.py | Nama baru dari synthetic_node_references_v2.py. Membangun anchor index, context bundle, lalu synthetic node reference. | SYNTHETIC-DATASET/NODE/ANCHORS/, CONTEXT-BUNDLES/, OUTPUT/, dan CHUNK-REGISTRY/. |

## Alur reproduce

1. Siapkan synthetic node reference: XLSX → anchor query index → context bundle → synthetic node reference.
2. Siapkan synthetic edge reference per pasangan artikel.
3. Jalankan model baseline, Old MySRE, dan MySRE harness untuk menghasilkan node/edge.
4. Evaluasi node dengan AI judge melalui orchestrator_evaluator.py.
5. Hitung edge dengan confusion matrix TP/FP/FN/TN melalui mode matrix orchestrator; tidak ada AI judge untuk edge.
6. Buat grafik dan PDF dengan ablation_report.py.

### Batasan integrasi path saat ini

- synthetic_node_references.py menulis node reference yang baru dibuat ke SYNTHETIC-DATASET/NODE/OUTPUT/. Untuk mengevaluasinya, berikan path tersebut melalui --synthetic-node-reference-dir. Tanpa opsi itu, orchestrator membaca SYNTHETIC-DATASET/NODE/.
- synthetic_edge_references_generator.py saat ini membaca input node reference dari Evaluation-Testing-IEEE-FORK-5/SYNTHETIC-NODE-REFERENCES/. Generator edge belum memakai node output dari tahap synthetic node di atas.
- orchestrator_evaluator.py mencari output MySRE pada MYSRE-OUTPUT/NODE/ dan MYSRE-OUTPUT/EDGE/. Harness menulis ke MYSRE-OUTPUT/{project_id}/NODE/ dan EDGE/. Karena belum ada opsi input-dir model di orchestrator, output harness belum bisa dipakai langsung oleh mode evaluasi MySRE tanpa penyelarasan path.
- Direktori FINAL-* tidak menjadi default output runner. Gunakan lokasi kerja yang tercantum di bawah.

# Panduan per script

## 1. backend_sre_harness.py

Menjalankan flow backend MySRE untuk PDF yang ada di input directory. Harness memanggil app lifespan secara langsung dalam proses Python; tidak perlu menjalankan server FastAPI terpisah. Dependensi layanan backend dan konfigurasi AI Gateway tetap harus tersedia melalui environment project.

Environment wajib:

~~~bash
MYSRE_EVALUATION_ENV=test
~~~

Harness default mengabaikan uploader chunk PostgreSQL dan memproses seluruh PDF. Setelah semua PDF selesai, harness mengekspor node/edge JSON. Jika validasi artefak lulus, harness kemudian membersihkan data graph dan PostgreSQL untuk scope run. Cleanup terjadi setelah satu sesi batch, bukan setiap PDF. Jika validasi gagal, cleanup otomatis tidak dijalankan.

### Argumen CLI

| Argumen | Default | Fungsi |
|---|---|---|
| --input-dir | Evaluation-Supplementary/SAMPLE-PDF/ | Folder PDF input. |
| --output-root | Evaluation-Supplementary/MYSRE-OUTPUT/ | Root output; output publik normal menjadi {output-root}/{project_id}/. |
| --user-id | Wajib, kecuali --cleanup-run-dir | UUID user untuk scope evaluasi. |
| --project-id | Wajib, kecuali --cleanup-run-dir | UUID project untuk scope evaluasi dan nama folder output. |
| --limit | Semua PDF | Batas jumlah PDF yang diproses. Nilai minimal 1. |
| --concurrency | 3 | Jumlah PDF paralel; rentang valid 1 sampai 3. |
| --force | Mati | Hard-delete data graph/PostgreSQL untuk user/project tersebut dan hapus output run terdahulu sebelum menjalankan ulang. |
| --export-db | Mati | Ekspor data DB yang sudah ada untuk user/project; tanpa ingestion dan tanpa cleanup. |
| --cleanup-run-dir | Tidak ada | Retry cleanup untuk run yang sudah dipublish dan cleanup-nya pending/terhenti. Identitas dibaca dari RUN-STATUS.json dalam folder run. |
| --help | — | Tampilkan bantuan argumen. |

### Jalankan ingestion dan ekspor

Contoh ini membuat UUID user dan project baru, lalu memproses tiga PDF dengan concurrency satu:

~~~bash
USER_ID=$(python3 -c 'import uuid; print(uuid.uuid4())')
PROJECT_ID=$(python3 -c 'import uuid; print(uuid.uuid4())')

MYSRE_EVALUATION_ENV=test python3 Evaluation-Supplementary/evaluation-scripts/backend_sre_harness.py \
  --user-id "$USER_ID" \
  --project-id "$PROJECT_ID" \
  --limit 3 \
  --concurrency 1
~~~

Hilangkan --limit untuk memproses seluruh PDF. Selama proses berjalan, output ditulis ke MYSRE-OUTPUT/{project_id}.staging/ lalu dipublish ke MYSRE-OUTPUT/{project_id}/ setelah validasi lulus. Folder publish berisi RUN-STATUS.json, NODE/, EDGE/, dan AUDIT/.

Jangan gunakan --force kecuali memang ingin me-refresh scope user/project tersebut. Opsi ini menghapus data DB scope tersebut sebelum run dan menghapus direktori output run lama yang cocok.

### Ekspor data DB tanpa ingestion

Gunakan UUID user dan project yang datanya sudah ada di database:

~~~bash
MYSRE_EVALUATION_ENV=test python3 Evaluation-Supplementary/evaluation-scripts/backend_sre_harness.py \
  --user-id "$USER_ID" \
  --project-id "$PROJECT_ID" \
  --export-db
~~~

Mode ini membuat folder export unik MYSRE-OUTPUT/{project_id}.export-{run_id}/. Mode ini tidak menerima --limit, --force, atau --cleanup-run-dir dan tidak menjalankan cleanup DB.

### Retry cleanup run

Jika run sudah dipublish lalu status cleanup menunjukkan CLEANUP_PENDING atau proses terhenti di tahap cleanup, jalankan:

~~~bash
MYSRE_EVALUATION_ENV=test python3 Evaluation-Supplementary/evaluation-scripts/backend_sre_harness.py \
  --cleanup-run-dir "Evaluation-Supplementary/MYSRE-OUTPUT/$PROJECT_ID"
~~~

Jangan sertakan --user-id atau --project-id; identitas dibaca dari status run. Opsi ini tidak bisa digabung dengan --limit, --force, atau --export-db.

## 2. synthetic_node_references.py

Nama file saat ini adalah synthetic_node_references.py; sebelumnya bernama synthetic_node_references_v2.py. Script mempunyai tiga operasi terpisah. Default input PDF adalah Evaluation-Supplementary/SAMPLE-PDF/. Default workbook adalah SYNTHETIC-DATASET/NODE/ANCHORS/pdf-sample-dataset-annotation.xlsx.

### Argumen CLI

| Argumen | Default | Fungsi |
|---|---|---|
| --anchor-builder | Mati | Bangun ANCHORS/annotation_query_index.json dari workbook. Tidak melakukan generation LLM. |
| --context-build | Mati | Bangun context bundle dari anchor index dan PDF; tahap ini tidak memakai LLM. |
| --limit | 0 (semua dokumen) | Batas dokumen yang diproses pada context-build atau generation. |
| --worker | 1 | Jumlah thread worker. |
| --input-dir | Evaluation-Supplementary/SAMPLE-PDF/ | Folder PDF input. |
| --annotation | SYNTHETIC-DATASET/NODE/ANCHORS/pdf-sample-dataset-annotation.xlsx | Workbook XLSX dengan sheet Annotation dan Documents. |
| --anchor-index | SYNTHETIC-DATASET/NODE/ANCHORS/annotation_query_index.json | Output anchor builder dan input untuk context-build/generation. |
| --force | Mati | Lewati cache dan bangun ulang artefak context/generation yang dipilih. |
| --help | — | Tampilkan bantuan argumen. |

### Urutan menjalankan

1. Bangun anchor index dari workbook:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_node_references.py \
  --anchor-builder
~~~

2. Bangun context bundle untuk semua PDF:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_node_references.py \
  --context-build
~~~

3. Generate synthetic node reference dengan LLM:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_node_references.py
~~~

Contoh membatasi context-build dan generation menjadi tiga PDF: tambahkan --limit 3 pada masing-masing perintah. Gunakan --force jika context bundle atau hasil node memang harus dibangun ulang. Hasil node berada di SYNTHETIC-DATASET/NODE/OUTPUT/; anchor, context bundle, cache, dan chunk registry berada di lokasi masing-masing yang tercantum pada tabel script.

## 3. synthetic_edge_references_generator.py

Menghasilkan satu synthetic edge JSON per pasangan artikel. Input node reference default dikunci ke Evaluation-Testing-IEEE-FORK-5/SYNTHETIC-NODE-REFERENCES/; script ini tidak mempunyai argumen --input-dir. Output default berada di SYNTHETIC-DATASET/EDGE/ dengan cache di SYNTHETIC-DATASET/CACHE/.

### Argumen CLI

| Argumen | Default | Fungsi |
|---|---|---|
| --node-limit | Semua dokumen | Batasi jumlah dokumen node sebelum pasangan dibentuk; N dokumen menghasilkan maksimum C(N,2) pasangan. |
| --pair-ids | Semua pasangan | Filter pasangan dengan satu string berisi ID dipisahkan koma, misalnya 001__002,001__003. |
| --force | Mati | Abaikan cache/hash yang cocok dan generate ulang setiap pasangan yang dipilih. |
| --cache-mode | resume | resume memakai cache; regenerate membangun ulang cache dari JSON output yang valid lalu membuat pasangan yang belum ada/tidak valid. |
| --worker | 10 | Thread paralel, rentang valid 1 sampai 10. |
| --output-dir | SYNTHETIC-DATASET/EDGE/ | Direktori output pasangan dan subfolder AUDIT. Cache tetap berada di SYNTHETIC-DATASET/CACHE/ dengan nama sesuai direktori output. |
| --help | — | Tampilkan bantuan argumen. |

### Contoh

Tiga dokumen pertama menghasilkan maksimum tiga pasangan:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_edge_references_generator.py \
  --node-limit 3 \
  --worker 1
~~~

Filter pasangan tertentu:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/synthetic_edge_references_generator.py \
  --pair-ids 001__002,001__003 \
  --worker 1
~~~

Secara default cache mode resume. Gunakan --force untuk mengulang semua pasangan yang dipilih. --cache-mode regenerate hanya menyusun ulang cache dari JSON valid dan menghasilkan pasangan yang hilang/tidak valid.

## 4. run_baseline.py

Membaca PDF dari SAMPLE-PDF/ dan membuat output node serta edge baseline. Script memproses semua PDF secara default. Script ini tidak menyediakan argumen input-dir atau output-dir; lokasi input/output diambil dari konstanta di file.

### Argumen CLI

| Argumen | Default | Fungsi |
|---|---|---|
| --limit | Semua PDF | Batas jumlah PDF. Nilai minimal 1 jika disetel. |
| --force | Mati | Lewati cache dan generate ulang output yang dipilih. |
| --workers | 5 | Jumlah worker paralel untuk node/edge; minimal 1. |
| --help | — | Tampilkan bantuan argumen. |

### Contoh

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_baseline.py
~~~

Proses tiga PDF dengan satu worker:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_baseline.py \
  --limit 3 \
  --workers 1
~~~

Tambahkan --force jika ingin regenerate melampaui cache. Output berada di BASELINE-OUTPUT/NODE/, EDGE/, dan CACHE/.

## 5. run_old_mysre.py

Menjalankan flow Old MySRE untuk semua PDF di SAMPLE-PDF/: ingest/preprocessing lokal, ekstraksi node, lalu pembentukan edge. Tidak ada argumen input-dir atau output-dir.

### Argumen CLI

| Argumen | Default | Fungsi |
|---|---|---|
| --limit | Semua PDF | Batas jumlah PDF. Nilai minimal 1 jika disetel. |
| --force | Mati | Lewati cache dan generate ulang artefak yang dipilih. |
| --workers | 5 | Jumlah worker pembentukan edge; minimal 1. |
| --help | — | Tampilkan bantuan argumen. |

### Contoh

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_old_mysre.py
~~~

Proses tiga PDF dengan satu worker:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/run_old_mysre.py \
  --limit 3 \
  --workers 1
~~~

Output berada di OLD-MYSRE-OUTPUT/NODE/, EDGE/, dan CACHE/, termasuk cache ingest dan ringkasan run.

## 6. orchestrator_evaluator.py

Orchestrator mempunyai dua jenis operasi:
- --mode menjalankan AI judge untuk node saja.
- --mode-matrix menghitung edge confusion matrix tanpa LLM.

Keduanya saling eksklusif: pilih tepat satu. Script tidak memiliki argumen output directory; output ditulis ke EVALUATION-OUTPUT/.

### Mode node dengan AI judge

Nilai --mode yang tersedia:

| Mode | Output model yang dibaca |
|---|---|
| node-baseline | BASELINE-OUTPUT/NODE/ |
| node-mysre | MYSRE-OUTPUT/NODE/ |
| node-mysre-twostep | MYSRE-OUTPUT/NODE/ |
| node-mysre-archetype | MYSRE-OUTPUT/NODE/ |
| node-mysre-rerank | MYSRE-RERANK-OUTPUT/NODE/ |
| node-old-mysre | OLD-MYSRE-OUTPUT/NODE/ |

### Mode edge matrix

Nilai --mode-matrix yang tersedia:

| Mode | Output model yang dibaca |
|---|---|
| edge-baseline | BASELINE-OUTPUT/EDGE/ |
| edge-mysre | MYSRE-OUTPUT/EDGE/ |
| edge-old-mysre | OLD-MYSRE-OUTPUT/EDGE/ |

Mode matrix membandingkan prediksi has_edge output model dengan synthetic edge reference. Setiap pillar masuk ke kategori TP, FP, FN, atau TN. Mode ini tidak memanggil DeepEval atau LLM.

### Argumen CLI

| Argumen | Default | Fungsi / batasan |
|---|---|---|
| --mode | Tidak ada | Salah satu mode node di atas. Wajib dipakai jika --mode-matrix tidak dipakai. |
| --mode-matrix | Tidak ada | Salah satu mode edge matrix di atas. Wajib dipakai jika --mode tidak dipakai. |
| --limit | Tidak ada batas | Batas baris evaluasi node atau pasangan edge matrix. |
| --force | Mati | Paksa evaluasi ulang node meskipun cache valid. Tidak berlaku untuk matrix. |
| --doc-ids | Semua dokumen terpilih | Filter dokumen node; hanya untuk --mode node. Dapat menerima beberapa ID. |
| --synthetic-node-reference-dir | SYNTHETIC-DATASET/NODE/ | Lokasi node reference untuk mode node. |
| --skip-missing-references | Mati | Lewati output runner yang tidak punya synthetic node reference dan catat ID yang dilewati. |
| --pair-ids | Semua pasangan terpilih | Filter pasangan matrix edge; hanya untuk --mode-matrix. Dapat menerima beberapa ID sebagai argumen terpisah. |
| --help | — | Tampilkan bantuan argumen. |

### Contoh evaluasi node

Node references yang sudah ada langsung di SYNTHETIC-DATASET/NODE/:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode node-baseline
~~~

Untuk memakai synthetic node yang baru dihasilkan pada NODE/OUTPUT/:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode node-baseline \
  --synthetic-node-reference-dir Evaluation-Supplementary/SYNTHETIC-DATASET/NODE/OUTPUT/
~~~

Ganti mode menjadi node-old-mysre untuk mengevaluasi Old MySRE. Contoh membatasi dokumen: --doc-ids 001 002. Gunakan --force hanya bila memang ingin menjalankan ulang penilaian yang cache-nya masih valid.

### Contoh edge confusion matrix

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode-matrix edge-baseline
~~~

Mode untuk Old MySRE:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/orchestrator_evaluator.py \
  --mode-matrix edge-old-mysre \
  --pair-ids 001__002 001__003
~~~

Matrix JSON dan Markdown ditulis ke EVALUATION-OUTPUT/MATRIX/.

**Path MySRE belum tersambung langsung.** Harness menulis ke MYSRE-OUTPUT/{project_id}/NODE|EDGE, sedangkan mode node-mysre dan edge-mysre membaca MYSRE-OUTPUT/NODE|EDGE. Saat ini orchestrator tidak menyediakan argumen untuk mengganti direktori output model.

## 7. ablation_report.py

Membuat grafik dan PDF dari file evaluator yang sudah ada. Script ini tidak menjalankan AI judge dan tidak menghitung ulang edge matrix. Argumen --mode dan --systems wajib.

### Argumen CLI

| Argumen | Default | Fungsi |
|---|---|---|
| --mode | Wajib | node, edge, atau all. |
| --systems | Wajib | Daftar model dipisahkan koma: baseline,mysre,old_mysre. Maksimum tiga sistem unik. |
| --results-dir | EVALUATION-OUTPUT/RESULTS/ | Folder file hasil evaluasi node; untuk --edge-source results juga sumber hasil edge. |
| --matrix-dir | EVALUATION-OUTPUT/MATRIX/ | Folder file matrix edge. |
| --edge-source | matrix | matrix atau results. Default matrix sesuai alur edge TP/FP/FN/TN. |
| --output-dir | EVALUATION-OUTPUT/FIGURES/ | Root output grafik dan PDF; script membuat subfolder node/ dan edge/. |
| --help | — | Tampilkan bantuan argumen. |

### Contoh laporan node dan edge

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/ablation_report.py \
  --mode all \
  --systems baseline,mysre,old_mysre
~~~

Mode all membutuhkan tiga file hasil node yang sesuai di RESULTS/ dan tiga file matrix edge di MATRIX/. Output masuk ke EVALUATION-OUTPUT/FIGURES/node/ dan edge/.

Laporan node saja:

~~~bash
python3 Evaluation-Supplementary/evaluation-scripts/ablation_report.py \
  --mode node \
  --systems baseline,mysre,old_mysre
~~~

## 8. deepeval_adapter.py

Tidak mempunyai CLI. Modul ini dipanggil oleh orchestrator_evaluator.py untuk evaluasi node dengan AI judge melalui AI Gateway. Jalankan orchestrator, bukan file adapter secara langsung.

## 9. evaluation_prompts.py

Tidak mempunyai CLI. Modul ini menyimpan rubric/schema/prompt yang diimpor evaluator. Jalankan orchestrator_evaluator.py untuk memakai prompt evaluasi node.

## 10. evaluation_utils.py

Tidak mempunyai CLI. Modul ini menyediakan loader, cache, fungsi normalisasi, agregasi hasil, dan writer untuk komponen evaluator. Output dibuat saat fungsi-fungsinya dipanggil oleh orchestrator, yaitu di EVALUATION-OUTPUT/.

