# بحث Shamela4 — مدونة أهل السنة والسلف المنتقاة

هذا المجلد يحوي كل ما أُنجز في البحث: التقارير، الكتالوج، خطوط المعالجة (pipeline)، قواعد
البيانات، المتجهات، وفهرس Qdrant المحلي. نُقل من مساحة العمل المؤقتة إلى المشروع في
2026-12-29.

> **الوضع الحالي (2026-12-29):** البحث أصبح محرّك Elimam الفعلي. `retrieval/` أُعيد بناؤه
> على هذه المجموعات، وQdrant المحلي وMizan يعملان في `docker-compose.yaml` الجذري،
> وحُذف مسار GATE/reranker/Jev/vectordb القديم، وأُعيدت ميزة الأسانيد على المدونة الجديدة. راجع §7.

## 1. الخلاصة

| العنصر | العدد |
|---|---:|
| المؤلفون المعتمدون | 198 (54 seed + 94 expanded + 50 early) |
| الكتب المعتمدة | 2,438 كتابًا — 1,905,832 صفحة |
| وحدات الاستخراج v2 | 495,511 (حديث 370,556 / أثر 124,955) |
| Chunks (`fc450`) | 1,559,305 |
| متجهات Mizan | 1,559,305 × 768 (fp16) + 6,236 للقرآن |
| مجموعات Qdrant | 6 مجموعات + aliases — كلها `green` |
| إجمالي النقاط | **1,565,541** |
| زمن الإدخال | ~75.5 دقيقة للـ Shamela (344 نقطة/ثانية) + ~7 دقائق للقرآن |

**المجموعات:**

| Collection | Alias | Chunks / Points | كتب |
|---|---|---:|---:|
| `quran` | `approved_quran_v1` | 6,236 | — (Tanzil) |
| `hadith` | `approved_hadith_v1` | 414,247 | 395 |
| `athar` | `approved_athar_v1` | 142,746 | 92 |
| `tafsir` | `approved_tafsir_v1` | 119,821 | 91 |
| `hadith_studies` | `approved_hadith_studies_v1` | 159,410 | 221 |
| `books` | `approved_books_v1` | 723,081 | 1,639 |
| **الإجمالي** | | **1,565,541** | **2,438** |

`quran` ليس مجموعة Shamela؛ نُصدّر نصه من مجموعة Tanzil القديمة إلى
`data/quran_tanzil.jsonl.gz` وأُعيد تضمينه بـ Mizan عبر `scripts/ingest_quran_local.py`.

## 2. خريطة الملفات

```text
research/shamela4/
├── README.md                      هذا الملف
├── shamela4_investigation_report.md   تقرير استكشاف Shamela4_Full_DB
├── shamela4_books_catalogue.csv   كتالوج كتب Shamela4 (2.7MB)
├── shamela4_categories_summary.csv
├── shamela4_report.html
└── shamela_rag/
    ├── requirements-shamela.txt   اعتماديات الـ pipeline (بدون تثبيت صارم)
    ├── scripts/                   التنظيف، الاستخراج، التقطيع، التضمين، الإدخال، التقييم
    ├── artifacts/
    │   ├── embeddings_fc450/      8 ملفات Parquet (2.3GB) + manifests
    │   ├── PILOT_RESULTS*.md      نتائج تجارب pilot
    │   ├── QDRANT_INGESTION_PLAN.md
    │   ├── eval_queries_v3.json   أسئلة التقييم (144)
    │   ├── fc450_final_report.json
    │   ├── phase1_3_summary.json
    │   ├── author_allowlist_*.csv
    │   ├── eval/                  نتائج التقييم
    │   └── *.log                  سجلات مراحل التشغيل
    ├── data/
    │   ├── shamela_pilot.sqlite   القاعدة الرئيسية (~3.5GB): books, approved_books,
    │   │                          author_allowlist, collections, units_v2, ...
    │   ├── fc450_chunks.sqlite    قاعدة النصوص الخفيفة (~4.9GB): 1,559,305 chunk
    │   ├── quran_tanzil.jsonl.gz  نصوص القرآن (6,236 آية) لبناء مجموعة quran
    │   ├── qdrant_storage/        فهرس Qdrant المحلي (bind mount، ~8GB)
    │   ├── pilot/                 عينات/بيانات pilot
    │   └── meta/                  books_index.json وفهارس مساعدة
    └── notebooks/                 (فارغ حاليًا)
```

**ملاحظات على البيانات:**
- `data/` و`artifacts/embeddings*/` مستثناة من git عبر `.gitignore` في جذر المشروع.
- الصفحات الخام الأصلية للكتب المعتمدة (`data/approved_books` ≈ 3.9GB) حُذفت بعد الانتهاء من
  الاستخراج والتقطيع لتوفير مساحة القرص؛ يمكن إعادة تنزيلها عبر
  `scripts/download_approved_books.py` باستخدام توكن HuggingFace.
- ملف مدخلات التضمين `approved_fc450.jsonl.gz` (~708MB) لم يُحتفظ به بعد الرفع إلى Kaggle؛
  ملفات Parquet للمتجهات موجودة في `artifacts/embeddings_fc450/`.

## 3. Qdrant المحلي

الفهرس يعمل الآن محليًا على الجهاز، ببياناته داخل المشروع:

```bash
# من جذر المشروع
docker compose up -d qdrant embedding
curl -s http://127.0.0.1:6333/collections
```

- الحاوية: `shamela_qdrant` (Qdrant **1.21.0**)، منافذ `127.0.0.1:6333` و`127.0.0.1:6334`،
  خدمة `qdrant` في `docker-compose.yaml` الجذري.
- التخزين: bind mount
  `research/shamela4/shamela_rag/data/qdrant_storage` → `/qdrant/storage`، ومُعلَّق read-only
  في backend عند `/data/shamela`.
- الحدود: `mem_limit: 3g`، `cpus: 2`، `restart: unless-stopped`، التعلمية معطلة.
- الإعداد: Dense 768-d مخزّن `float16` على القرص + Binary Quantization في الرام مع rescore افتراضي،
  Sparse BM25 (`Qdrant/bm25`, `language=arabic`, IDF) على القرص، HNSW `m=16/ef_construct=128`
  على القرص، payload على القرص، 13 فهرس payload (+4 لمجموعة quran).
- الذاكرة المرصودة: ~0.3–0.5GiB خمول و~1.5GiB أثناء الإدخال؛ القرص ~8.5GB.
- بعد الربط: تم التحقق من 6 aliases و1,565,541 نقطة وكل المجموعات `green`.

> ملاحظة: 23 chunkًا لا تملك sparse vector (نصها بعد التطبيع بلا terms صالحة)، لكن dense vector
> موجود؛ لذلك `empty_sparse=23` في سجل الإدخال.

## 4. التضمين والاسترجاع

- **نموذج التضمين:** `ALJIACHI/Mizan-Embeddings-0.1B` (768-d).
- **قبل التضمين:** إزالة التشكيل والتطويل وتوحيد الألف (نفس `common.normalize_arabic`).
- **Context prefix:** `عنوان الكتاب > آخر عنصرين من heading_path` بحد أقصى 40 توكن، ثم `\n` ثم
  النص المطبع. أقصى طول embedding = **490** توكن (≤ 512).
- **التقطيع:** `fc450` (بحد أقصى 450 توكن للجسم)؛ وحدات الحديث/الأثر من `units_v2` عند توفرها،
  وإلا تقطيع TOC v2.
- **الاستعلام:** dense (Mizan) + sparse BM25 عربي ثم RRF؛ لا يُستخدم Jev reranker افتراضيًا
  (أظهرت التجربة أنه أضعف النتائج). أمثلة الاستعلام في
  `shamela_rag/artifacts/QDRANT_INGESTION_PLAN.md` §10.
- **النص الكامل ليس في Qdrant:** Qdrant يعيد `chunk_id` وmetadata فقط؛ النص الأصلي في
  `data/fc450_chunks.sqlite` عبر `chunk_id`، وبيانات الكتاب/المؤلف في
  `data/shamela_pilot.sqlite` (`approved_books`, `books`).

## 5. نتائج التجارب

- **Pilot (19 كتابًا، 144 سؤالًا):** أفضل نتيجة على `c450v2` مع context prefix:
  Hit@1 = 0.549، Hit@5 = 0.778، Hit@10 = 0.875، MRR = 0.652 (hybrid). التفاصيل في
  `artifacts/PILOT_RESULTS_V3.md` و`artifacts/eval/summary_all_v3.json`.
- **اختبار كامل الفهرس:** بعد الإدخال الكامل نُفِّذت استعلامات حقيقية على المجموعات الست (بما
  فيها `quran` بفلتر السورة/الآية)؛ الاسترجاع الهجين يعمل وأزمنة الاستعلام ~74–529ms محليًا.
- **داخل تطبيق Elimam:** `POST /search/hybrid_search` عبر nginx يعيد نتائج كاملة من `hadith_studies`،
  و`CitationRenderer` يحوّل وسوم `<hadith>`/`<study>`/`<quran>` إلى بطاقات من SQLite/Qdrant.
- **لم يُنفَّذ بعد:** تقييم كمّي كامل على الـ 144 سؤالًا مقابل فهرس 1.56M chunk (gold الحالي
  مبني على pilot)؛ هذه الخطوة التالية.

## 6. القيود والملاحظات البحثية

- منهجية الاختيار: فقط مؤلفو أهل السنة/السلف المعتمدون (198 مؤلفًا)؛ 4 كتب pilot خارج القائمة
  (`36`, `3016`, `3264`, `5841`).
- الاستخراج v2 إرشادي: 441 كتابًا `ok`، 17 `weak`، 29 `no_numbered_units`؛ الكتب الضعيفة/بدون
  وحدات تعتمد على تقطيع TOC.
- الكتب الخام غير محفوظة (انظر §2). `quran` مبني من نص Tanzil المُصدَّر (6,236 آية).
  `approved_books` يحتوي 2,438 كتابًا.

## 7. العلاقة بمشروع Elimam الحالي (مهم)

تم **ربط التطبيق بالبحث الجديد** واستبدال المسار القديم:

| | القديم (حُذف) | الحالي |
|---|---|---|
| نموذج dense | GATE-AraBert-v1 عبر TEI | **Mizan-Embeddings-0.1B** عبر خدمة `embedding` |
| مجموعات Qdrant | `quran, hadith, tafsir, books, sunnah` على Qdrant Cloud | `approved_*_v1` محليًا (6 مجموعات) |
| المتجهات | `dense`, `sparse` | `dense`, `bm25` |
| الـ reranker | Jev / TEI cross-encoder | **لا يوجد** — RRF فقط |
| النص | داخل payload | SQLite (`fc450_chunks.sqlite`) |
| الأدوات | `get_hadith`/`get_tafsir`/`get_book`/`get_sunnah`/قوائم ثابتة | `search`, `get_chunk`, `get_quran`, `get_isnad`, `find_book`, `find_category` |
| وسوم الاستشهاد | `<quran>/<hadith>/<book>/<athar>/<isnad>` بمعرّفات قديمة | `<quran id="2:255">`, `<hadith id="chunk_id">`, `<study id="chunk_id">`, `<isnad id="...">`... |

- `retrieval/retrieve.py` و`store.py` و`tools.py` و`schemas.py` أُعيدت كتابتها؛ `retrieval/books.py`
  و`vectordb/` و`tests` القديمة حُذفت. **ميزة الأسانيد أُعيدت وأُكملت**: `retrieval/isnad*.py`
  و`isnad.sqlite`/`isnad_links.csv` و`api/isnad.py` و`get_isnad` و`/isnad`؛ تقرأ السلاسل من
  نص أي رواية في المدونة الجديدة (fc450) وتدعم المعرّفات القديمة المخزّنة (hadith-kg).
- `.env` صار يشير إلى Qdrant المحلي وخدمة Mizan المحلية (لا Cloud، لا Jev)؛
  `docker-compose.yaml` فيه `qdrant` و`embedding` ويحوي backend على `/data/shamela` و`EMBEDDING_URL`.
- **Qdrant Cloud القديمة لم تُحذف** (تُركت كنسخة احتياطية غير مستخدمة)؛ يمكن حذفها لاحقًا بإذن منفصل.
- `quran` أُعيد تضمينه بـ Mizan؛ لا يعتمد التطبيق على أي مجموعة قديمة.

## 8. إعادة التشغيل

```bash
# اعتماديات (يفضل داخل بيئة معزولة)
python -m pip install -r research/shamela4/shamela_rag/requirements-shamela.txt

# التحقق من إعداد الإدخال دون كتابة
python research/shamela4/shamela_rag/scripts/ingest_approved_qdrant.py \
  --dry-run --embeddings research/shamela4/shamela_rag/artifacts/embeddings_fc450

# تشغيل Qdrant + Mizan المحليين (من جذر المشروع)
docker compose up -d qdrant embedding

# إعادة بناء مجموعة quran من ملف Tanzil المُصدَّر (اختياري)
python research/shamela4/shamela_rag/scripts/ingest_quran_local.py
```

سكربتات البحث تقرأ مساراتها من موقعها (`scripts/common.py`)، لذا تعمل من أي مجلد بعد النقل.
بعض التقارير والسجلات القديمة تحتوي مسار مساحة العمل المؤقت السابق؛ هذا تاريخي فقط.
