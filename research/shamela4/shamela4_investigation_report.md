# Shamela4_Full_DB — Investigation Report

**Dataset:** [AuthenticIlm/Shamela4_Full_DB](https://huggingface.co/datasets/AuthenticIlm/Shamela4_Full_DB)  
**Snapshot:** `shamela4_full_extraction_pg_2026_04_26` (extracted 2026-04-26, dataset last modified 2026-05-19)  
**Investigation date:** 2026-12-27  
**Scope of this report:** what is in the dataset, what type of content it is, what metadata is usable, what data-quality traps exist, and a concrete plan for curating, chunking, embedding, storing and searching it in Qdrant.

---

## 0. Executive summary

1. **It is a complete dump of al-Maktaba al-Shamela v4**: **8,589 books**, **40 active categories**, **7,611,186 pages**, **4,060,485 TOC entries**, **18.96 GB** of `pages.jsonl`, **0.67 GB** of `toc.jsonl`, and **~185 MB** of cross-cutting metadata. Total corpus is roughly **19–20 GB**.
2. **It is not a purpose-built RAG corpus.** It is a raw library dump: Arabic text with Shamela-specific markup, diacritics, footnotes/commentary in a separate field, volume pages interleaved in the JSONL files, noisy TOCs, duplicate editions, and almost no “genre / creed / orthodoxy” labels.
3. **The largest content family is hadith**: categories 6–10 contain **2,033 books**, **2.23M pages** (29.3% of pages), **4.65 GB** (24.5%) — canonical collections, commentaries, takhrij, `ilal`, and mustalah. The second-largest is fiqh/usul/fatwa: **1,559 books**, **4.55 GB**.
4. **There is no explicit “hadith / athar / textbook” field and no “Ahl al-Sunnah / Salafi” field.** `book_type` only describes publication format (`كتاب`, `رسالة`, `مجلة`, `دروس مفرغة`, `رسالة جامعية`, `مخطوطة`). Genre and creed curation must be added by you as explicit, human-reviewed metadata.
5. **A full-corpus embedding is large**: sample-based estimate is **~2.0–2.7B normalized tokens** after removing diacritics, and **~6–8M chunks** with structure-aware 450-token chunking *before* curation and deduplication. Curate and deduplicate first; then you are likely in the **1–5M chunk** range depending on how much you keep.
6. **Recommended Qdrant design**:
   - **Collections:** one curated main collection (`islamic_library_v1`) with payload filters; optional separate `islamic_reference_v1` for indexes/periodicals/dictionaries; do not create 40 per-category collections.
   - **Chunking:** TOC- and hadith-aware, target **350–500 normalized tokens**, max 512, 10–15% sentence overlap, merge short sections, never split a hadith’s isnad from its matn; parent-child/small-to-big retrieval.
   - **Embeddings/search:** dense `BAAI/bge-m3` (1024-d, Arabic-capable, dense+sparse in one model) or `Qwen3-Embedding-0.6B`; hybrid dense + lexical (bge-m3 sparse or Qdrant BM25) fused with RRF; optional reranker.
   - **Quantization:** binary 1-bit + rescoring for lowest RAM, or newer 4-bit TurboQuant / int8 if recall must be maximized; always benchmark on Arabic queries.
   - **Biggest storage wins:** curate before embedding; deduplicate editions; remove diacritics for the embedded copy (cuts tokens by **~36%** overall in our sample, up to **75%** for fully vocalized books); keep original text outside Qdrant or on disk; use `float16` / quantized vectors and on-disk HNSW.

---

## 1. What the dataset is

### 1.1 Source and extraction

- Extracted from a production PostgreSQL 16 copy of the Shamela v4 database on **2026-04-26** by `shamela-extractor v0.3.0`.
- Global manifest: 8,589 books, 7,611,186 pages, 4,060,485 TOC rows, 35,526 isnad rows, 3,187 authors, 41 category rows (40 real), 1,952,803 root-dictionary rows, 18,989 narrators, 6,236 Quran verses, 84,430 tafsir xrefs, 37,076 hadith xrefs, **0 rejected books**.
- Hugging Face page tags: Arabic (`ar`), classical Arabic, Quran, hadith, fiqh, tafsir, aqeedah, Arabic linguistics, Shamela. Listed license: MIT; the card text says “research and personal use” and asks users to respect publishers/editors of critical editions. **Treat licensing as unresolved until reviewed** (see §5.12).
- Practical note: the Hugging Face datasets-server `/info` endpoint currently fails to resolve configs (`TypeError: struct() takes exactly one positional argument`) because of the `dataset_info` YAML in the card. **Do not depend on `load_dataset` auto-config**; ingest directly from the raw JSONL/Parquet files or git clone. The data itself is intact.

### 1.2 File layout

```
<category_dir>/
  <book_id>__<title-slug>/
    manifest.json       # page_count, toc_count, file sizes, SHA-256, row counts
    book_metadata.json  # bibliographic record
    toc.jsonl           # heading hierarchy + page anchors
    pages.jsonl         # page text: body, footnotes, part, page numbers
_meta/
  book_metadata.parquet (8,589 rows)
  authors.parquet       (3,187 rows)
  categories.parquet    (41 rows = 40 real + placeholder "#")
  narrators.parquet     (18,989 rows)
  quran_verses.parquet  (6,236 rows)
  root_dictionary.parquet (1,952,803 rows)
  hadith_xrefs.parquet  (37,076 rows)
  tafsir_xrefs.parquet  (84,430 rows)
  page_isnads.parquet   (35,526 rows)
  extraction_manifest.json
  *.jsonl               # text-preview equivalents for most tables
```

Category directories are numbered `01__...` to `40__...`; book directories are prefixed with the **`book_id`** (not `shamela_id`).

### 1.3 Per-page and per-TOC schema

`pages.jsonl` keys (confirmed in sample across 29 books / 39,597 pages):

| Field | Type | Notes |
|---|---|---|
| `page_id` | int | Globally unique page ID; **not** in reading order across volumes |
| `book_id` | int | FK to book |
| `shamela_page_id` | int | Within-book original page sequence; 1..N contiguous in all 29 sampled books — **sort by this for reading order** |
| `part` | string/null | Volume/part label (`مقدمة`, `1`, `2`, …); null for single-volume books |
| `page_num` | int/null | Printed page number; repeats per volume, occasionally null |
| `sequence_num` | int | Not unique across parts; do not use alone for ordering |
| `body` | string | Main text, sometimes only the matn, with inline markup |
| `footnotes` | string/null | Footnote/commentary/marginalia field; **often essential content**, not optional |
| `hints` | null | Empty in sample |
| `services_raw` | null | Empty in sample |

`toc.jsonl` keys: `title_id` (global), `book_id`, `page_id` (anchor), `parent_id`, `shamela_title_id`, `title_text`.

---

## 2. What books are there?

### 2.1 Content families

| Family | Categories | Books | Pages | Pages size | Share of corpus |
|---|---|---:|---:|---:|---:|
| Aqeedah & Quran | 1–5 | 1,694 | 1,209,579 | 3.26 GB | 19.7% of books / 17.2% of bytes |
| **Hadith collections & sciences** | 6–10 | **2,033** | **2,228,052** | **4.65 GB** | **23.7% / 24.5%** |
| Fiqh, usul & fatwa | 11–12, 14–22 | 1,559 | 1,531,950 | 4.55 GB | 18.2% / 24.0% |
| Spirituality, sirah, history & biography | 23–28 | 1,746 | 1,415,225 | 3.57 GB | 20.3% / 18.8% |
| Language, logic, literature, medicine & other | 13, 29–35, 38, 40 | 962 | 685,653 | 1.65 GB | 11.2% / 8.7% |
| Compilations, indexes & general | 36, 37, 39 | 595 | 540,727 | 1.28 GB | 6.9% / 6.7% |
| **Total** | **40 categories** | **8,589** | **7,611,186** | **18.95 GB** | 100% |

### 2.2 All 40 categories

| # | Category (Arabic) | English | Books | Pages | TOC entries | Pages size | Median pages/book |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | العقيدة | Aqeedah / Creed | 807 | 267,610 | 97,001 | 0.67 GB | 160 |
| 2 | الفرق والردود | Sects & Refutations | 151 | 50,445 | 18,404 | 0.14 GB | 193 |
| 3 | التفسير | Tafsir / Quran Exegesis | 273 | 671,070 | 416,711 | 1.92 GB | 896 |
| 4 | علوم القرآن وأصول التفسير | Quranic Sciences & Usul al-Tafsir | 311 | 153,640 | 82,942 | 0.37 GB | 246 |
| 5 | التجويد والقراءات | Tajwid & Qira'at | 152 | 66,814 | 42,095 | 0.16 GB | 226 |
| 6 | كتب السنة | Hadith Collections (Kutub al-Sunnah) | 1,241 | 1,196,946 | 338,606 | 2.00 GB | 84 |
| 7 | شروح الحديث | Hadith Commentaries | 265 | 626,990 | 226,581 | 1.85 GB | 994 |
| 8 | التخريج والأطراف | Takhrij & Hadith Atraf | 129 | 266,200 | 76,691 | 0.50 GB | 514 |
| 9 | العلل والسؤلات الحديثية | Hadith Ilal & Questions | 78 | 53,526 | 24,079 | 0.10 GB | 218 |
| 10 | علوم الحديث | Hadith Sciences (Mustalah) | 320 | 84,390 | 29,513 | 0.19 GB | 100 |
| 11 | أصول الفقه | Usul al-Fiqh | 252 | 161,183 | 53,164 | 0.41 GB | 348 |
| 12 | علوم الفقه والقواعد الفقهية | Fiqh Sciences & Legal Maxims | 58 | 37,067 | 27,579 | 0.11 GB | 378 |
| 13 | المنطق | Logic | 11 | 2,149 | 555 | 0.01 GB | 225 |
| 14 | الفقه الحنفي | Hanafi Fiqh | 87 | 121,851 | 34,117 | 0.52 GB | 627 |
| 15 | الفقه المالكي | Maliki Fiqh | 89 | 170,042 | 55,497 | 0.56 GB | 1058 |
| 16 | الفقه الشافعي | Shafi'i Fiqh | 90 | 178,728 | 50,884 | 0.77 GB | 969 |
| 17 | الفقه الحنبلي | Hanbali Fiqh | 153 | 261,871 | 122,264 | 0.66 GB | 824 |
| 18 | الفقه العام | General / Comparative Fiqh | 208 | 247,772 | 169,622 | 0.64 GB | 248 |
| 19 | مسائل فقهية | Fiqh Issues & Monographs | 429 | 71,463 | 35,574 | 0.16 GB | 76 |
| 20 | السياسة الشرعية والقضاء | Sharia Policy & Judiciary | 100 | 34,786 | 13,492 | 0.09 GB | 204 |
| 21 | الفرائض والوصايا | Inheritance & Wills | 28 | 3,464 | 1,189 | 0.01 GB | 61 |
| 22 | الفتاوى | Fatwas | 65 | 243,723 | 195,722 | 0.62 GB | 445 |
| 23 | الرقائق والآداب والأذكار | Riqaq, Adab & Adhkar | 625 | 182,970 | 73,367 | 0.46 GB | 100 |
| 24 | السيرة النبوية | Prophetic Biography (Sirah) | 187 | 120,645 | 55,434 | 0.35 GB | 350 |
| 25 | التاريخ | History | 206 | 299,976 | 168,630 | 0.84 GB | 490 |
| 26 | التراجم والطبقات | Biographies & Tabaqat | 579 | 680,421 | 676,853 | 1.58 GB | 458 |
| 27 | الأنساب | Genealogy | 52 | 57,434 | 58,707 | 0.13 GB | 244 |
| 28 | البلدان والرحلات | Lands & Travel | 97 | 73,779 | 73,237 | 0.20 GB | 291 |
| 29 | كتب اللغة | Language Books | 79 | 21,088 | 11,058 | 0.04 GB | 187 |
| 30 | الغريب والمعاجم | Ghareeb & Dictionaries | 135 | 206,904 | 282,388 | 0.49 GB | 542 |
| 31 | النحو والصرف | Grammar & Morphology (Nahw/Sarf) | 213 | 126,107 | 36,798 | 0.30 GB | 231 |
| 32 | الأدب | Literature / Adab | 406 | 283,831 | 112,242 | 0.69 GB | 242 |
| 33 | العروض والقوافي | Prosody & Rhyme | 9 | 894 | 426 | 0.00 GB | 95 |
| 34 | الشعر ودواوينه | Poetry & Diwans | 25 | 7,907 | 2,096 | 0.01 GB | 134 |
| 35 | البلاغة | Rhetoric (Balagha) | 44 | 21,643 | 6,591 | 0.06 GB | 396 |
| 36 | الجوامع | Compilations / Jawami' | 136 | 294,179 | 137,818 | 0.89 GB | 776 |
| 37 | فهارس الكتب والأدلة | Book Indexes & Catalogues | 102 | 174,434 | 216,964 | 0.21 GB | 204 |
| 38 | الطب | Medicine | 14 | 9,962 | 2,267 | 0.04 GB | 384 |
| 39 | كتب عامة | General Books | 357 | 72,114 | 28,535 | 0.18 GB | 85 |
| 40 | علوم أخرى | Other Sciences | 26 | 5,168 | 4,792 | 0.02 GB | 168 |

Notes:
- Category 4 has 311 books / 153,640 pages / 0.373 GB.
- Category 23 has 625 books / 182,970 pages / 0.464 GB.
- Category 37 is dominated by one enormous manuscript catalogue: **خزانة التراث - فهرس مخطوطات** (book 1913, 124,569 pages, 75 MB). Do not embed this as ordinary text.
- The giant periodicals are also in the corpus: **مجلة الرسالة** (book 6551, 65,431 pages), **مجلة البحوث الإسلامية** (book 2961, 48,258 pages), **مجلة الجامعة الإسلامية** (book 1788, 23,804 pages), **مجلة مجمع الفقه الإسلامي** (book 2973, 22,276 pages), and **فتاوى الشبكة الإسلامية** (book 6485, 90,753 pages).

### 2.3 Canonical works present (examples with book IDs)

These are confirmed in the metadata/catalogue; many exist in multiple editions.

| Field | Works and example IDs |
|---|---|
| **Primary hadith** | Sahih al-Bukhari (706, 1458, 1228, 1167), Sahih Muslim (683, 1481), Sunan Abi Dawud (1480, 630, 8151), Jami' al-Tirmidhi (2859, 1279, 1220), Sunan al-Nasa'i (797, 1197), Sunan Ibn Majah (1095, 8128, 1092), Muwatta Malik (6494, 2864, 1468, 5187), Musnad Ahmad (6193, 23,339 pages; 8129), Musnad al-Tayalisi (1298), Sahih Ibn Hibban (518; al-Ihsan 1482), Sahih Ibn Khuzayma (1290), al-Mustadrak (1631, 1268, 1097), al-Mu'jam al-Kabir (1484), al-Mu'jam al-Awsat (6501) |
| **Hadith commentaries** | Fath al-Bari (1455, 7,996 pages), Umdat al-Qari (1946), Irshad al-Sari (5822, 13,005 pages), Sharh al-Nawawi 'ala Muslim (1473), Tuhfat al-Ahwadi (5801), Nayl al-Awtar (1113, 7,774 pages), Sabil al-Salam (1001, 5756), Jami' al-Ulum wa al-Hikam (3800, 1765, 884) |
| **Hadith sciences** | Muqaddimat Ibn al-Salah (5989, 6178), Nuzhat al-Nazar (1377, 7532, 296), al-Taqyid wa al-Idah (2718), al-Nukat (2044) |
| **Tafsir** | Tafsir al-Tabari (2839, 16,700 pages; 38, 14,577), Tafsir Ibn Kathir (1346, 1344, 2994, 6094), Tafsir al-Qurtubi (5614, 7,453), Tafsir al-Sa'di (37, 2,175), Tafsir al-Baghawi (36, 4543, 7123) |
| **Aqeedah** | al-'Aqida al-Wasitiyya (5479, 5946, plus many commentaries), al-Tahawiyya (3427, 5701, plus commentaries), Kitab al-Tawhid and commentaries (e.g. 2585, 1639, 7486), Fath al-Majid (1639), al-Durar al-Saniyya (1678, 7,841 pages) |
| **Fiqh / usul** | al-Mughni (2437, 7,955 pages; 2992), al-Majmu' Sharh al-Muhadhdhab (1618, 4,869), Rawd al-Murbi' (1456, 8414), Kashshaf al-Qina' (598), al-Sharh al-Mumti' (3883), Bidayat al-Mujtahid (5841), al-Mudawwana-related works (5554, 7912), al-Musawwada (4400), Rawdat al-Nazir (4425), Zad al-Mustaqni' (4122) |
| **Fatwas** | Majmu' al-Fatawa of Ibn Taymiyya (2561, 16,874 pages), Ibn Baz (5710, 16,222), Ibn Uthaymeen (4564, 10,899), al-Lajna al-Da'ima (2986, 20,582; 5857), al-Durar al-Saniyya (1678) |
| **Sirah / history / biography** | al-Rahiq al-Makhtum (3543), Zad al-Ma'ad (188, 5828), Siyar A'lam al-Nubala (3974, 14,211 pages; 5950), al-Bidaya wa al-Nihaya (1785, 13,161), Tarikh al-Islam (4577, 24,229), Tarikh Dimashq (66, 33,219), al-Tabaqat al-Kubra (137, 3350, 1461), Tahdhib al-Tahdhib (1163, 1689, 1172, 1175) |
| **Language** | Lisan al-'Arab (1462, 8,101 pages), Taj al-'Arus (2502, 21,562), al-Qamus al-Muhit (2558), Alfiyyat Ibn Malik (3016, 336), al-Ajurrumiyya (4242 and commentaries) |

### 2.4 Editions and duplicates

- Exact duplicate titles: only 14, but edition duplication is much larger because titles append editor/edition suffixes (`- ط الرسالة`, `- ت البغا`, `- ط العلمية`, …).
- A conservative title-normalization heuristic finds **219 multi-edition groups containing 486 books**:
  - 1,122,596 pages (14.7% of the corpus) and 2.67 GB (14.1%).
  - Keeping one largest edition per group leaves 635,948 pages / 1.42 GB, i.e. saves ~0.49M pages and **~1.25 GB** of raw text and a proportional number of vectors.
- Examples: Sahih al-Bukhari has 4+ editions (38,421 pages across 4), al-Bidaya wa al-Nihaya 4 (31,930 pages), Tahdhib al-Tahdhib 4 (25,150), Tafsir Ibn Kathir 4 (19,990), Tarikh al-Islam 3 (51,570), Irshad al-Sari 3 (26,046), al-Mustadrak 3 (22,856), Sunan Abi Dawud 3 (18,788), Jami' al-Tirmidhi 3 (16,679), Sunan Ibn Majah 3 (9,844).
- The heuristic misses duplicates with slightly different titles and over-groups a few multi-volume sets; treat it as a starting point for a `work_id` / `is_primary_edition` table, not as ground truth.

### 2.5 Authors

- `authors.parquet`: **3,187 authors**; 2,725 (85.5%) have a biography; 3,178 distinct authors appear as main author in `book_metadata`.
- Book-level author data: 8,499 books have one author; 85 have 2, 4 have 3, 1 has 4 (90 multi-author books). 95 books are attributed to “مجموعة من المؤلفين” and 41 have author “-”.
- `main_author_death_hijri` is **99999 for 2,421 books (28.2%)** = unknown. `authors.death_hijri` uses the same sentinel for 1,069 authors (33.5%).
- Valid death years in the book table: 6,161 books; median 751 AH (range spans the 1st century to 15th century AH; 1,039 books are 1400–1500 AH; 7 values are negative for pre-Hijri poets).
- Most-represented authors by book count (includes multi-volume sets, treatises and duplicate editions): عبد الرحمن المعلمي اليماني (131), ابن عثيمين (108), الجلال السيوطي (108), ابن تيمية (100), سعيد بن وهف القحطاني (99), مجموعة من المؤلفين (95), ابن القيم (74), ابن حجر العسقلاني (70), ابن رجب الحنبلي (69), ناصر الدين الألباني (64), ابن الجوزي (62), ابن أبي الدنيا (61), شمس الدين الذهبي (52), ابن باز (46), عبد الكريم الخضير (43), محمد بن عبد الوهاب (41), عبد المحسن العباد (39), ابن عابدين (35), الخطيب البغدادي (32), ضياء الدين المقدسي (32), أبو بكر البيهقي (30).

---

## 3. Type of the book: hadith, athar, or textbooks?

### 3.1 What the dataset actually labels

`book_type` is **format**, not genre:

| `book_type` | Label | Books | Share | Pages | Pages size | Median pages |
|---:|---|---:|---:|---:|---:|---:|
| 1 | كتاب (book) | 7,329 | 85.3% | 6,620,290 | 16.37 GB | 239 |
| 5 | رسالة (treatise/epistle) | 537 | 6.3% | 480,126 | 1.04 GB | 53 |
| 2 | مجلة (journal/periodical) | 321 | 3.7% | 214,999 | 0.68 GB | 39 |
| 6 | دروس مفرغة (transcribed lessons) | 297 | 3.5% | 224,400 | 0.66 GB | 251 |
| 4 | رسالة جامعية (thesis/dissertation) | 98 | 1.1% | 69,382 | 0.19 GB | 465 |
| 3 | مخطوطة (manuscript) | 7 | 0.1% | 1,989 | 0.01 GB | 47 |

Important: `كتاب` includes everything from 30-page primers to 100,000-page compilations, and includes both primary texts and commentaries. `دروس مفرغة` are oral lessons transcribed into text — 280 of the 297 are multi-part series (e.g. book 6170, Sharh Sunan al-Tirmidhi, 36 parts, 1,139 pages).

### 3.2 Hadith vs athar vs textbooks

**Hadith (marfu' collections and hadith sciences):** clearly the largest ecosystem, mapped to categories 6–10:

| Category | Books | Pages | Pages size | What it contains |
|---|---:|---:|---:|---|
| 6 كتب السنة | 1,241 | 1,196,946 | 2.00 GB | Primary collections: Sahihayn, Sunan, Muwatta, Musnad Ahmad, musnads, ma'ajim, mustadraks, juz' hadithiyya, sahih/da'if selections |
| 7 شروح الحديث | 265 | 626,990 | 1.85 GB | Hadith commentaries and transcribed lesson commentaries |
| 8 التخريج والأطراف | 129 | 266,200 | 0.50 GB | Takhrij, atraf, zawa'id |
| 9 العلل والسؤلات الحديثية | 78 | 53,526 | 0.10 GB | `Ilal` works and hadith questions |
| 10 علوم الحديث | 320 | 84,390 | 0.19 GB | Mustalah / hadith terminology and sciences |
| **Total** | **2,033** | **2,228,052** | **4.65 GB** | 23.7% of books, 29.3% of pages, 24.5% of bytes |

**Athar (reports of Companions/Tabi'in):** there is **no `athar` category, tag, or boolean**. Athar-rich material is distributed across:
- `كتب السنة`: e.g. **المصنف - ابن أبي شيبة** (315, 46,371 pages; 3612, 42,755 pages), **المصنف - عبد الرزاق** (4912, 20,977 pages; 79, 5,444 pages), Muwatta, and other musannafat;
- `التفسير`: al-Tabari's tafsir bi'l-ma'thur;
- `التاريخ`, `التراجم والطبقات`, `الرقائق والآداب والأذكار`: akhbar, tabaqat, raqa'iq;
- `الفقه`: athar-based fiqh works (e.g. al-Muhalla, al-Amwāl, etc.).
If `athar` matters to your app, add a manual `content_class = athar_collection` for musannafat, tafsir bi'l-ma'thur, and akhbar/tabaqat works. Do not rely on `hadith_xrefs` or `page_isnads` to detect athar: they cover only a handful of books (see §4.3).

**Textbooks / mutun (matn):** also **no dedicated label**. Short primers and poems sit inside `كتاب`/`رسالة`/`نظم` in the relevant categories: aqeedah primers (Wasitiyya, Tahawiyya, Usul al-Thalatha, Kitab al-Tawhid), fiqh primers (Zad al-Mustaqni', etc.), nahw (Ajurrumiyya, Alfiyya), mustalah (Nukhbat al-Fikr / Nuzhat al-Nazar, al-Bayquniyya), qira'at (al-Jazariyya), fara'id, etc. Title patterns can help (`متن`, `مختصر`, `نظم`, `ألفية`, specific primer names), but a `form = matn / sharh / hashiya / ta'liq / tafsir` tag is best added manually or semi-automatically and reviewed. Examples of matn works confirmed: **زاد المستقنع** (4122), **العقيدة الواسطية** (5479/5946), **متن العقيدة الطحاوية** (3427), **الآجرومية** (4242), **ألفية ابن مالك** (3016), **نزهة النظر** (1377).

### 3.3 Suggested `content_class` taxonomy for Qdrant

Use this as a controlled keyword field; it can be derived partly from category, then manually corrected:

`hadith_collection`, `hadith_commentary`, `hadith_sciences`, `takhrij_atraf`, `hadith_ilal`, `athar_collection`, `aqeedah`, `tafsir`, `quran_sciences`, `tajwid_qiraat`, `fiqh`, `usul_fiqh`, `qawaid_fiqhiyya`, `fatawa`, `riqaq_adab`, `sirah`, `tarikh`, `tarajim_tabaqat`, `nasab`, `buldan_rihlat`, `language_nahw_sarf`, `gharib_maajim`, `adab`, `balagha`, `poetry`, `reference_index`, `periodical`, `thesis`, `transcribed_lessons`, `general`.

Keep `book_type` separate (format) from `content_class` (genre). For example, a `دروس مفرغة` book in category 7 gets `content_class=hadith_commentary` and `book_type=دروس مفرغة`.

### 3.4 On restricting to Ahl al-Sunnah / Salaf

- **The dataset cannot do this for you.** There is no reliable orthodoxy/creed label; category labels are library shelf-marks, not endorsements. For example:
  - `العقيدة` (807 books) and `الفرق والردود` (151) contain works from multiple theological positions, refutations, and descriptions of sects.
  - `الرقائق والآداب والأذكار` (625) mixes Salafi and non-Salafi devotional/ascetic works.
  - `التاريخ` (206), `الأدب` (406), `كتب عامة` (357), `الجوامع` (136), `المنطق` (11), and `علوم أخرى` (26) are mixed or neutral.
  - `الفقه الحنفي/المالكي/الشافعي/الحنبلي` are the four Sunni madhhabs but include works by many authors across time.
- **Do not derive an “innovator” blacklist automatically** from metadata, death dates, or titles; that would be inaccurate and is your editorial/religious judgment. Instead build an explicit curation registry:
  - `author_curation(author_id, decision ENUM('include','exclude','review'), reason, reviewer, updated_at)`
  - `work_curation(book_id, decision, reason, reviewer, updated_at)` for anonymous, “مجموعة من المؤلفين”, multi-author, and borderline works.
  - Default `needs_review` = not embedded. Require **all authors** of a multi-author book to be approved, or approve the specific work.
  - Review at the **work** level where a scholar has both acceptable and problematic works.
  - Keep excluded books out of Qdrant entirely (not merely filtered) to save storage and avoid accidental retrieval.
- For neutral reference categories (language, dictionaries, medicine, indexes, periodicals), decide whether they belong in the main search or a separate `reference` collection.

---

## 4. Metadata and auxiliary tables

### 4.1 `book_metadata.parquet` (8,589 rows)

Fields: `book_id`, `shamela_id`, `title_ar`, `book_type`, `book_type_label`, `category_id`, `category_name_ar`, `main_author_id`, `main_author_name_ar`, `main_author_death_hijri`, `main_author_death_hijri_text`, `authors_text`, `hijri_era`, `printed`, `is_hidden`, `parent_id`, `group_id`, `version_major`, `version_minor`, `betaka_text`, `meta`, `volume_count_observed`, `has_multi_part`, `authors_json`.

- All 8,589 rows have title, author name, category, `betaka_text`, `meta`, `authors_json` (no nulls/empties in those fields).
- `authors_json` is a **JSON string**: 90 multi-author books; roles `author` (8,628) and `coauthor` (57). `authors_text` is numeric IDs, not text.
- **`betaka_text`** is a free-text bibliographic card, average 276 chars: contains `الناشر` (publisher) for 85.4% of books, `الطبعة` (edition) 69.8%, `المحقق` (editor) 27.6%, `عدد الصفحات` 70.1%. It also contains useful warnings and notes, but is unparsed. Parse publisher/edition/editor only if you need them; they are not reliable enough to be primary filters.
- `meta` is a small JSON string with Date/group codes, e.g. `{"date": "19121446"}`, sometimes `{"date": "...", "group": 31}` or `{"shorts": ...}`. Not documented; useful only as source provenance.
- Multi-volume links: `parent_id` non-null for 85 books; `group_id` non-null for 626 books in 266 groups; `has_multi_part=true` for 2,359 books; `volume_count_observed > 0` for 2,588 books (229 flagged `has_multi_part=false` but observed volumes > 0).
- `printed=true` and `is_hidden=false` for **all** 8,589 books. So the `is_hidden` note in the card does not exclude anything in this snapshot.

### 4.2 `categories.parquet`

- 41 rows: 40 real categories (IDs 1–40) plus an unused placeholder `id=42, name_ar="#"`. `name_en` is null for all rows. Use your own English mapping (above).

### 4.3 Cross-cutting tables (`_meta`)

| Table | Rows | What it is | Quality / usefulness |
|---|---:|---|---|
| `authors` | 3,187 | id, shamela_id, name_ar, death_hijri, death_hijri_text, alpha_sort, biography | Biographies are rich Arabic text (2,725 non-null); 1,069 death sentinel 99999. Useful for author facets and optional bios, not for automatic creed labels. |
| `narrators` | 18,989 | id, short_name, long_name, `narrator_type`, `biography_text`, `criticism_text` | `biography_text`/`criticism_text` are **JSON strings**, not plain text; 15,160 have criticism data. `narrator_type` is misnamed — values 2–774 look like death years, 9,799 null. Treat as narrator death-year if used, not a type. |
| `quran_verses` | 6,236 | id, body (imla'i), majma, amiri | No surah/ayah columns; `id=1` is Basmala. Need an external surah:ayah mapping; three orthographies are useful for matching. |
| `root_dictionary` | 1,952,803 | token → roots[] | Useful for optional Arabic root expansion/lexical search; too big to embed; not needed in Qdrant payload. |
| `hadith_xrefs` | 37,076 | id, key_id, book_id, page_id | Only **10 distinct book_ids**, 8 of which join to `book_metadata`; 2 invalid book_ids (28107: 1,628 rows; 13071: 1,151 rows). 9,281 keys, 10,432 pages. Not a global hadith index. |
| `tafsir_xrefs` | 84,430 | id, key_id, book_id, page_id | Only **14 distinct book_ids**, 5 join to `book_metadata`; 9 invalid book_ids (e.g. 115098, 22915, 30042, 22916, 30271, 23619, 30186, 9798, 23600) hold 47,149 rows. Not reliable as global metadata. |
| `page_isnads` | 35,526 | id, book_id, shamela_page_id, hadeeth_key, narrator_ids[] | Only **10 hadith books** (Bukhari, Muslim, Nasa'i, Abu Dawud, Tirmidhi, Musnad al-Tayalisi, Muwatta, Ibn al-Jarud ×2, one `ilal` book). Average chain length 6.2, max 11. Useful only for those books (hadith-level/isnad search), not corpus-wide. |

### 4.4 Inline markup and hidden enrichment

Our 29-book / 39,597-page sample found:
- **Narrator links**: `<a href="inr://man-N">name</a>` — 37,135 anchors in Sahih al-Bukhari and 7,189 in Muwatta. `N` maps to `narrators.id`.
- **Hadith markers in Bukhari/Muwatta**: `<hadeeth-N> ... <hadeeth>` — 7,246 hadith openings in Bukhari and 1,628 in Muwatta (opening tag numbered, closing tag is the same word without slash or number). This is not valid XML/HTML; parse with a custom scanner/regex.
- **Layered apparatus in Muwatta footnotes**: `<s1>` lexical notes, `<s2>` takhrij, `<s3>` variant readings, `<s0>` corrections. These are implicit section starts, not paired tags.
- **Titles in body**: `<span data-type="title" id=toc-N>…</span>`; also older `<span class='title'>…</span>`. Do not confuse with structured TOC rows; strip and use `toc.jsonl` for heading hierarchy.
- **Tables**: `<table>`, `<tr>`, `<th>`, `<td>`, `<br>` (e.g. thesis 2 has tables).
- **Base64 images**: `<img src="data:image/png;base64,...">` (seen in Riyad al-Salih, book 1637 page 194). Strip before embedding; they can be large.
- Rare or absent in sample: `<hr>`; `hints`, `services_raw`.

---

## 5. Data-quality findings and gotchas (read before ingesting)

1. **`footnotes` is not optional and not always “footnotes”.**
   - Across the 29-book sample, body = 31.37M chars, footnotes = 5.23M chars (**14.3%** of all text). 9 of 29 books have footnotes ≥25% of text; 18 of 29 have footnotes on ≥60% of pages.
   - In **book 1009 (Sharh al-'Aqida al-Tahawiyya)**, `body` is only the short matn and `footnotes` is the full commentary: body 706,530 chars vs footnotes 324,768 chars (31.5% of text). Page 12 has a 22-char body and a 2,429-char footnote. Embedding `body` alone loses the actual explanation.
   - In **book 3427 (matn al-Tahawiyya with al-Albani's notes)**, footnotes are 76% of text.
   - In Muwatta 6494, the footnote field contains multi-layer lexical/takhrij/variant apparatus (`<s1>`, `<s2>`, `<s3>`, `<s0>`).
   - **Action:** always concatenate `body` + cleaned `footnotes` for embedding; keep original fields separately for display/citation.

2. **Multi-volume pages are interleaved; `sequence_num` is not a safe reading order.**
   - In books 1220, 1458, 6494, 3870 and others, `pages.jsonl` alternates pages from volume 1, volume 2, etc. (`page_id` and `sequence_num` are not grouped by volume; `sequence_num` overlaps/restarts across volumes and sometimes within a volume).
   - `shamela_page_id` is contiguous `1..page_count` in **all 29 sampled books**, and sorting by it yields clean volume blocks (`part` changes as contiguous blocks).
   - **Action:** sort by `shamela_page_id` (within `book_id`); use `page_id` only as a global row identifier; preserve original file anyway.

3. **Shamela markup is custom, not standard HTML.**
   - `<hadeeth-12> ... <hadeeth>` and `<s1>/<s2>/...` are implicit, unpaired markers. A normal HTML/XML parser will fail or mis-nest. Use regex or a small tokenizer to convert to boundaries/labels, then strip tags.
   - `<a href="inr://man-N">` is meaningful for narrator linking; `<span data-type="title">` for headings; strip before embedding.
   - Normalize `\r` line endings to `\n`.

4. **Stray artifacts.**
   - Base64 `<img>` data and HTML tables must be handled specially (remove image data; linearize tables row-wise with labels).
   - Page-number brackets `⦗...⦘` and footnote markers `(¬N)` appear inline; strip for embedding, keep for display if desired.
   - `page_num` can be null (8 of 2,922 pages in book 3870) and repeats across volumes.

5. **Death-year sentinel and date conventions.**
   - `99999` = unknown, not a real year. Convert to null before sorting/filtering. It appears for 2,421 books (28.2%) and 1,069 authors (33.5%).
   - `main_author_death_hijri_text` can be non-numeric (`بعد 272`, `نحو 600 م`, etc.); keep it as display text.
   - Negative values are **pre-Hijri (BH)** years for pre-Islamic poets (e.g. -61 with text `560 م` = ~560 CE); the card's phrasing “negative values = CE dates” is misleading. They are not Hijri years.
   - `hijri_era` differs from `main_author_death_hijri` in only 126 books and is undocumented (e.g. 2,408 are 99999; 11 books have an era value but 99999 death; some entries look like the era of a different person/edition). Use `main_author_death_hijri` as canonical; treat `hijri_era` as auxiliary/unreliable.

6. **TOC is useful but noisy.**
   - TOC exists for ~8,520 books; 67 books have `toc_count=0`.
   - 4.06M entries; root titles are extremely generic (`فصل` 16,530×, `الإعراب` 4,354×, `ر` 3,345×, `مدخل` 2,861×, `مسألة` 2,451×), and some entries are single letters. There are duplicate anchors and deep parent chains.
   - 38.0% of all TOC sections in our sample exceed 450 tokens and need splitting; 55.5% of root-level sections exceed 450.
   - **Action:** use TOC as section anchors and for heading paths, not as a perfect outline; merge tiny sections, split long sections, ignore headings that are too short/non-informative, and fall back to paragraph chunking when TOC is absent or useless.

7. **Duplicates and editions.** See §2.4: ~486 books in 219 multi-edition groups, 14.7% of pages. Deduplicate before embedding.

8. **Journal/periodical and reference bloat.**
   - `مجلة` 321 books/0.68 GB, `فهارس` 102 books/0.21 GB, `الجوامع` 136 books/0.89 GB, `كتب عامة` 357 books/0.18 GB. Some individual items are enormous (Khizanat al-Turath 124,569 pages; Fatawa al-Shabaka 90,753; Majallat al-Risala 65,431). Exclude or move to a separate reference collection unless you specifically need them.

9. **Auxiliary tables are partial or mislabeled.** `hadith_xrefs`, `tafsir_xrefs`, `page_isnads` cover only 10/14/10 books and include invalid `book_id`s that do not join to `book_metadata`; `narrators.narrator_type` is likely a death year. Do not build global features assuming full coverage.

10. **Arabic diacritics massively inflate token counts.**
    - Measured with the `bge-m3` tokenizer on a 29-book sample: heavily vocalized texts tokenize at **1.26–1.28 chars/token** (e.g. Sahih al-Bukhari, Sunan al-Tirmidhi, Bidayat al-Mujtahid, Muqaddimat Ibn al-Salah), while unvocalized modern texts are **2.3–3.1 chars/token**.
    - Removing tashkeel/tatweel reduced tokens by **~36% overall** in the sample; **18 of 29 books saw >15% reduction**, and fully vocalized books dropped **45–75%** (Bidayat al-Mujtahid −74.5%, Muqaddimat Ibn al-Salah −74.4%, Sahih al-Bukhari −70.4%, Muwatta −44.5%).
    - **Action:** embed a normalized copy (remove tashkeel/tatweel, optionally unify alef/ya); store and display the original vocalized text. For lexical/BM25 indexing, use the same normalized `lexical_text`.

11. **Category table placeholder and empty English names.** `categories` has 41 rows; row 42 is `#`. `name_en` is null. Use IDs 1–40 and your own English labels.

12. **License ambiguity.** HF metadata says MIT; the card text says research/personal use and respect editors/publishers. Critical editions may carry publisher rights. Get legal review before commercial redistribution; the safe assumption is not to redistribute the raw text or full chunks publicly without checking.

13. **HF loader issue.** datasets-server `/info` currently errors on config parsing (`struct()` TypeError). Use direct file access; do not block on `load_dataset`.

14. **Small/odd items exist.** 67 books have zero TOC; books range from 1 page to 124,569 pages; 7 are manuscripts; 14 are medicine; 11 logic. Plan for outliers rather than assuming every book is a normal monograph.

---

## 6. Qdrant plan

### 6.1 Curation gate first (before embedding)

1. Build a **book registry** (`books.parquet` or SQLite) from `book_metadata` + manifests: one row per `book_id` with category, author, book_type, pages, TOC count, bytes, flags, multi-part links, edition group.
2. Build a **curation registry**:
   - `author_curation`: `author_id`, `decision` (`include`/`exclude`/`review`), `reason`, `reviewer`, `updated_at`.
   - `work_curation`: `book_id`, `decision`, `reason`, `reviewer`, `updated_at` — required for anonymous works, “مجموعة من المؤلفين”, multi-author works, and any author-level review.
   - Default `review` = excluded from Qdrant. Approved = embedded. Do not embed rejected books.
3. Add `work_id` (normalized title + author) and `is_primary_edition`; pick one edition per work for embedding; keep other editions in metadata only (or a separate edition table).
4. Add a **content class** (`hadith_collection`, `fiqh`, `tafsir`, …) and **form** (`matn`, `sharh`, `hashiya`, `tafsir`, `transcript`, `journal_article`, `thesis`, `index`, …) as reviewed fields. Category gives a starting point; corrections are cheap compared to re-embedding.
5. Decide reference policy: exclude `فهارس` (indexes), most `مجلة`/periodicals, `كتب عامة`, and non-Islamic sciences from the primary collection unless the product needs them. If kept, place them in a separate collection and do not search it by default.

### 6.2 Collections

**Recommended default: one curated main collection + one optional reference collection.**

| Collection | Contents | Vectors | Why |
|---|---|---|---|
| `islamic_library_v1` (alias `islamic_library_current`) | All approved core texts: aqeedah, Quran/tafsir, hadith (collections, commentaries, sciences), fiqh/usul/fatwa, riqaq, sirah, history/biography, selected language works | `dense` (1024-d, cosine) + `sparse` (bge-m3 lexical or BM25) | Cross-book search works naturally; filtering by category/author/book is cheap with payload indexes; one HNSW graph; simple scoring/fusion. |
| `islamic_reference_v1` (optional) | Dictionaries, book indexes/catalogues (`فهارس`), periodicals, theses, general reference works | same or cheaper model | Keeps the main collection clean; can be excluded from default search; can use different quantization/embedding settings. |

**Optional split only if you build a dedicated hadith product:** `hadith_v1` for hadith-level chunks with `hadith_id`/isnad metadata, while `islamic_library_v1` keeps book-level commentary and other texts. Otherwise keep hadith as `unit_type=hadith` inside the main collection.

**Do not** create 40 category collections. It multiplies HNSW/payload overhead, makes cross-category queries fan out, and complicates global ranking. Use payload filters and, if needed, Qdrant `prefetch` with filters.

Use **aliases** (`islamic_library_current` → versioned collection) so you can rebuild with a new embedding/chunking version and switch atomically.

### 6.3 Chunking

#### Recommended type: structure-aware recursive chunking (TOC + hadith units + paragraph/sentence splitting), with parent-child retrieval

Use this priority order per book:

1. **Hadith-unit chunking** for books with hadith markers (e.g. Bukhari 1458, Muwatta 6494) and, where feasible, other `كتب السنة` / `شروح الحديث`:
   - Use `<hadeeth-N>` / `<hadeeth>` markers as hard boundaries when present. Keep isnad + matn in one unit. Append takhrij/commentary (`<s2>`, `<s3>`, etc.) as labelled blocks, not as unrelated text.
   - For commentaries (`شروح`), chunk by hadith commentary section (hadith header → next hadith header), keeping the quoted hadith and its commentary together; do not create separate chunks for the isolated matn and its explanation.
   - For editions without markers, use hadith-number patterns/TOC; if unreliable, fall back to TOC sections.
   - Target 300–500 tokens for a hadith unit; if a hadith + commentary is longer, split the commentary at paragraph boundaries while keeping the matn/hadith ID in the prefix/heading; do not split mid-isnad.

2. **TOC-aware hierarchical chunking** for normal books (`كتاب`, `رسالة`, `تفسير`, `فقه`, `أصول`, `تاريخ`, `تراجم`, `لغة`, `رسالة جامعية`, `مخطوطة`):
   - Build heading path from `toc.jsonl`: `book title → volume/part → root heading → subheading`. Use `page_id` anchors mapped to reading positions (rank by `shamela_page_id`).
   - Create sections between TOC anchors; merge sections shorter than ~80–100 tokens with the next/previous section within the same parent; split sections longer than 450 tokens at paragraph boundaries (fallback: sentence boundaries) with **10–15% overlap** (~50–70 tokens).
   - Never cross book or top-level chapter boundaries in one chunk. For short surahs/tafsir sections, a whole section per chunk is fine even if under 100 tokens.
   - If TOC is empty/noisy (e.g. root headings like `فصل`, `ر`), treat as unstructured and chunk by paragraphs.

3. **`دروس مفرغة` (transcribed lessons)**:
   - Chunk by lesson/topic/heading, not by page. These are multi-part series (often 30–100+ parts); preserve `part` and sequence.
   - Remove/soften conversational filler and repeated greetings if doing extractive QA; keep Q&A pairs together. Use 400–600 tokens target because spoken style is more verbose and less dense than classical prose.

4. **`مجلة` / periodicals**:
   - Split by article/issue heading (TOC/heading) and store `periodical_title`, `issue`, `article_title`. Prefer a separate reference collection; do not mix article snippets with book chunks if the product is book search.

5. **`فهارس` / catalogues**:
   - Do not embed narrative-style. Exclude, or if needed, embed only structured entries with title/page metadata; Khizanat al-Turath (124k pages) should never be embedded wholesale.

6. **No fixed-size page chunks.** A “page” is a citation anchor, not a semantic unit: pages average ~900 chars of body text, but range from ~20 chars (matn page) to ~19k chars; footnotes can carry most of the meaning. Page-based chunking will fragment hadiths and commentaries. Use page numbers only for citation (`page_start`, `page_end`, `shamela_page_start/end`).

#### Chunk parameter defaults

| Parameter | Default | Notes |
|---|---|---|
| Tokenizer for sizing | actual embedding model tokenizer (e.g. bge-m3) | Do not size by characters; chars/token varies 1.26–3.1 in this corpus |
| Target chunk size | 350–500 normalized tokens | Hard max 512; target mean ~350–400 |
| Long-section split | 450 max, 10–15% overlap (~50–70 tokens) | Overlap by complete sentences; never overlap across hadith units/top-level chapters |
| Short-section merge | <80–100 tokens merge with neighbor | Do not merge across top-level chapters or books |
| Max chunk length | ≤512 tokens for embedding (unless model-specific eval says otherwise) | bge-m3 supports 8k, but long chunks hurt retrieval precision and cost |
| Embedding text prefix | `book title — author — heading path\n` + chunk | Include heading path; cap prefix at ~30–40 tokens. This helps disambiguation; keep it out of BM25/scoring text if it dilutes exact matches. |
| Metadata in chunk | `chunk_index`, `total_chunks`, `parent_id`, `token_count` | Needed for small-to-big retrieval and citations |

#### Sample simulation

Using 29 books / 39,597 pages / 10.3M normalized tokens with a greedy TOC-section chunker (max 450, 15% overlap, merge sections, split long ones): **29,962 chunks (≈2,907 chunks per 1M normalized tokens; ~344 tokens/chunk)**. Fixed-size chunking on the same text yields ~26,945 chunks. TOC-aware chunking costs ~11% more chunks but gives every chunk a section heading and citation path.

Full-corpus estimate: **~2.0–2.7B normalized tokens → ~5.7–7.8M chunks** before dedup/curation. If curation keeps 30–60% of the corpus, expect **~2–5M chunks**. Duplicate-edition removal saves a further ~6–8%.

#### Parent-child / small-to-big

- Store child chunks (350–500 tokens) in Qdrant with `parent_id` pointing to a section ID.
- Store parent sections (full TOC section, hadith + commentary, or page range) in SQLite/Parquet, **not duplicated in Qdrant payload**.
- Retrieve top-k child chunks, expand to parent text for the LLM/citation; optionally use page range for “open book at page”.

### 6.4 Metadata and payload schema

Keep payload **lean and query-oriented**. Store book-level metadata once in a relational/document table; do not copy `betaka_text`, `authors_json`, author biographies, or full TOC into every chunk.

Recommended per-chunk payload:

| Field | Type | Index | Purpose |
|---|---|---|---|
| `chunk_id` | keyword/uuid | primary point ID | Deterministic ID: `book_id:shamela_page_start:shamela_page_end:chunk_index` hashed (UUIDv5/SHA1) |
| `book_id` | integer | yes | Filter by book; join to SQLite/Parquet registry |
| `shamela_id` | integer | optional | Provenance |
| `work_id` | keyword | yes | Edition dedup cluster (canonical work) |
| `is_primary_edition` | bool | yes | Restrict to canonical edition |
| `chunk_index` | integer | no | Ordering within book |
| `parent_id` | keyword | yes (optional) | Small-to-big expansion |
| `token_count` | integer | no | Debug/filter long chunks |
| `category` | keyword | yes | e.g. `hadith_collection`, `fiqh`, `tafsir` (English machine label; also store `category_ar` for display) |
| `content_class` | keyword | yes | Controlled genre taxonomy (see §3.3) |
| `book_type` | keyword | yes | `كتاب`, `رسالة`, `مجلة`, `دروس مفرغة`, `رسالة جامعية`, `مخطوطة` |
| `author_id` | integer | yes | Author facet |
| `author` | keyword | yes | Display/filter (normalized name) |
| `author_death_hijri` | integer (nullable) | yes | Era filter; 99999→null; negative values → null or separate field |
| `author_death_text` | keyword | no | Display |
| `book_title` | keyword + text? | keyword only unless needed | Exact book filter; full-text title search optional |
| `heading` | text/keyword | optional text | Section heading; text index only if heading search needed |
| `heading_path` | keyword (string) | no | Display and embedding prefix |
| `volume` / `part` | keyword | optional | Volume filter/display |
| `page_start` / `page_end` | integer | optional | Citation |
| `shamela_page_start` / `shamela_page_end` | integer | optional | Deterministic order/citation |
| `unit_type` | keyword | yes | `hadith`, `section`, `matn`, `sharh`, `verse_tafsir`, `lesson`, `article` |
| `has_footnotes` | bool | optional | QA/ranking heuristics |
| `has_quran_quote` | bool | optional | Boost/filters |
| `pipeline_version` | keyword | yes | e.g. `norm_v1_char_v1_embed_bge_m3_v1` |
| `text` | string (original) | not indexed (or store outside) | Display and citation; strip base64 images/tags |
| `lexical_text` | string (normalized) | text index (BM25) if using Qdrant BM25 | Optional; omit if using sparse vectors generated offline |

Optional hadith enrichment (only where reliable): `hadith_key` (from `<hadeeth-N>` or `page_isnads.hadeeth_key`), `hadith_number`, `narrator_ids` (int array, from `<a href="inr://man-N">`), `isnad_text` / `matn_text`, `grade` (only if you parse/attach from a trusted source — the dataset itself does not give a grade field).

Optional Quran enrichment: `quran_refs` (keyword array `surah:ayah`) derived from `﴿...﴾`/verse-text matching. `tafsir_xrefs` is not reliable globally (§4.3), so build this yourself using `quran_verses`.

**Payload indexes to create** (start small, measure):
- keyword: `work_id`, `category`, `content_class`, `book_type`, `author`, `unit_type`, `pipeline_version`, `parent_id`
- integer: `book_id`, `author_id`, `author_death_hijri`, `page_start`, `chunk_index`
- boolean: `is_primary_edition` (and `has_quran_quote` if used)
- text: `heading` only if you need heading full-text search; if using BM25, `lexical_text`
- Avoid indexing `text`, `heading_path`, `token_count`, `shamela_id` unless a query needs them; every index has RAM/write cost.

### 6.5 Indexing (Qdrant settings)

- **Vector config:** one named vector `dense` (size 1024, `Cosine`) plus either named `sparse` vector or BM25 text index on `lexical_text`. Start with dense + BM25/sparse hybrid.
- **HNSW:** `m=16` (or 24 if recall needs it), `ef_construct=128`, query `hnsw_ef=64–128`. For large collections, set `hnsw_config.on_disk=true` to trade latency for RAM.
- **Payload:** set collection-level `on_disk_payload=true` (or payload `on_disk`) so chunk text doesn’t sit in RAM. Keep only payload-index structures hot.
- **Segments/optimizer:** while bulk-loading millions of points, use larger segments and defer heavy indexing where your Qdrant version allows; after load, let the optimizer build HNSW. Increase `indexing_threshold` / `memmap_threshold` appropriately for bulk load. Verify settings against your Qdrant version.
- **On-disk vectors:** Qdrant always stores vectors on disk; control the in-memory tier via quantization and `on_disk`/`always_ram`. Use `float16` datatype if not quantizing, or quantization for RAM reduction.
- **Collection aliases:** `islamic_library_current` → `islamic_library_v1`; rebuild to `_v2` and switch alias after evaluation.
- **Bulk upsert:** batches of 256–512 points, parallel workers, `wait=false` for speed then verify counts; deterministic IDs make retries idempotent. Store `pipeline_version` in every point so you can filter/delete an old pipeline.

### 6.6 Searching types

Recommended default: **hybrid retrieval with RRF, then rerank**.

1. **Query normalization:** remove tashkeel/tatweel for matching, unify alef/ya, normalize whitespace; keep the raw query for display. Try both raw and normalized if the model is diacritic-sensitive.
2. **Dense semantic prefetch:** `limit=100–200` with any user filters.
3. **Lexical prefetch:** Qdrant BM25 on normalized `lexical_text` (Qdrant ≥1.20.1, `tokenizer: "multilingual"`; check Arabic handling) **or** bge-m3 sparse vector prefetch; `limit=100–200`.
4. **Fusion:** RRF (`Fusion.RRF`) over dense + lexical prefetches; optionally compare DBSF. Return e.g. top 30–50 candidates.
5. **Rerank:** Arabic/multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`, `Qwen3-Reranker-0.6B`) or LLM over top 30–50; return top 8–10 chunks with citations.
6. **Search modes to expose:**
   - **Hybrid (default):** semantic + lexical, best for natural-language questions and Arabic synonymy.
   - **Semantic only:** exploratory/topic search, when lexical exact terms are absent.
   - **Exact/keyword only:** Quran/hadith quotations, names, book titles, technical terms; use BM25/full-text and/or `quran_verses` matching.
   - **Filtered search:** by `category`, `content_class`, `author`, `author_death_hijri` range, `book_id`, `work_id`, `is_primary_edition=true`, `book_type`, `unit_type=hadith`.
   - **Book-scoped:** filter `book_id` (and optional `volume`/`heading`) for “search inside this book”.
   - **Hadith-scoped (optional):** filter `unit_type=hadith`; use `hadith_key` + `narrator_ids` for “same hadith in other collections” or isnad queries.
   - **More like this:** Qdrant recommendation/`query` by existing point ID to find parallel passages/commentaries.
   - **Small-to-big:** retrieve chunks, expand to parent section/pages via `parent_id`; fetch original text by `chunk_id` from SQLite/Parquet if not stored.
7. **Evaluation:** build a small Arabic test set (100–300 queries) covering: exact Quran/hadith quote, fiqh mas'ala, aqeedah concept, author/book lookup, classical spelling variant, and long-form question. Measure Recall@20 / nDCG@10 / MRR before and after quantization/reranking. Tune chunk size (350 vs 500 vs 700) and fusion weights on this set, not on vibes.
8. **Optional lexical expansion:** use `root_dictionary` for root-based query expansion only in a controlled lexical channel; avoid blindly expanding semantic queries (false positives).

### 6.7 Quantization

At **1024 dimensions**, per 1M vectors:

| Encoding | Bytes/vector | Size per 1M vectors | Compression vs float32 | Notes |
|---|---:|---:|---:|---|
| float32 | 4,096 | 4.10 GB | 1× | Highest quality; not recommended for millions of vectors in RAM |
| float16 | 2,048 | 2.05 GB | 2× | Good disk/RAM default if not quantizing; Qdrant `datatype: float16` |
| int8 scalar | 1,024 | 1.02 GB | 4× | Safe, minimal recall loss; `quantile: 0.99`, quantized vectors in RAM |
| 4-bit TurboQuant (Qdrant ≥1.18) | 512 | 0.51 GB | 8× | 4-bit TurboQuant often near-int8 recall; no rescore by default |
| 2-bit TurboQuant / 2-bit binary | 256 | 0.26 GB | 16× | Rescore by default; good middle ground |
| 1-bit binary | 128 | 0.13 GB | 32× | Lowest RAM; **must rescore with original vectors**; best for ≥1024-d centered embeddings |
| Product quantization | 64 | 0.06 GB | 64× | Only if RAM is the top priority and recall loss is acceptable |

Recommendation:
- **Default for RAM-constrained deployment:** `binary` 1-bit quantization with `rescore: true`, `oversampling: 2.0–3.0`, originals on disk (`float16` if available). Benchmark recall; if Arabic queries lose >2–3% nDCG/Recall@20, switch to 4-bit TurboQuant or int8.
- **Default for quality-first:** scalar int8 (4×) or 4-bit TurboQuant (8×) with rescore; both are safer than 1-bit across model families. Scalar int8 is supported by every modern Qdrant version; TurboQuant needs Qdrant ≥1.18.
- **For 768-d models:** 1-bit binary can be more lossy; test int8/4-bit first.
- **Disk budgeting:** Qdrant keeps original vectors on disk even with binary quantization (needed for rescoring). At 1024-d + float16 originals, budget **~2.05 GB per 1M vectors disk** plus 0.13–1.0 GB RAM for the quantized copy. If original vectors are float32, disk is 4.10 GB/1M. If you need to cut disk too, consider `float16` or `turbo4` datatypes / storing originals outside Qdrant, but verify rescoring and quality trade-offs.
- Always keep `pipeline_version` and a small evaluation set; quantization settings must be validated on this corpus, not assumed from English benchmarks.

### 6.8 Storage strategies (ordered by impact)

1. **Curate before embedding (biggest lever).** Every excluded book saves text, chunks, vectors and indexes. Exclude `فهارس`/catalogues, most periodicals, non-target works, and anything not needed by the product. A 30–60% corpus selection yields ~2–5M chunks instead of 6–8M.
2. **Deduplicate editions.** Keep one `is_primary_edition=true` per `work_id`; link other editions as metadata. The detected 219 groups alone are 14.7% of pages and 2.67 GB; keeping one largest edition saves ~1.25 GB and ~6–8% of vectors.
3. **Embed normalized text, store original once.** Remove tashkeel/tatweel and unify alef/ya for `embed_text`; this cut tokens by ~36% in our sample and up to ~75% for fully vocalized books, reducing embedding cost and allowing more content per 512-token chunk. Store the original vocalized text once (outside Qdrant or as payload) for display/citation; do not duplicate raw + normalized + prefixed copies in multiple places.
4. **Don’t put full text in Qdrant if storage is tight.** Store only `chunk_id` + compact metadata + vectors in Qdrant; keep original chunk/parent text in SQLite/Parquet and join by `chunk_id`. If you want one-round-trip snippets, store `text` in Qdrant payload with `on_disk_payload=true`; it is disk, not RAM, but still adds GBs.
5. **Quantize vectors** (binary/TurboQuant/int8, see §6.7), use Qdrant’s `float16` datatype for originals, and avoid storing both float32 + quantized copies unnecessarily. Put HNSW on disk (`hnsw_config.on_disk=true`) for millions of vectors.
6. **Keep payload lean and few indexes.** Do not copy `betaka_text`, `authors_json`, author biographies, TOC or book metadata into every chunk. Index only fields actually used in filters. Store book-level metadata once in a relational table.
7. **Use a lower-dimensional model or MRL truncation if quality holds.** Test 1024-d vs 768-d/512-d (e.g. bge-m3/Qwen3-Embedding dimension truncation, or a 768-d model). 512-d cuts vector size by 50% vs 1024-d; validate Arabic retrieval before committing.
8. **Skip unnecessary vector channels initially.** One dense vector + BM25/sparse is enough; skip ColBERT/multi-vector (huge storage) and skip separate dense embeddings for parent sections. Add a second model only after measuring a real gap.
9. **Separate hot vs cold content.** Put large reference sets (`مجلة`, `فهارس`, dictionaries, general books) in a separate on-disk collection or leave them unembedded; the main collection stays smaller and faster.
10. **Don’t embed the auxiliary tables.** `quran_verses` (6,236 rows) and `root_dictionary` (1.95M rows) are tools for matching/expansion, not chunk sources. `hadith_xrefs`/`tafsir_xrefs` are too incomplete to justify extra vector collections.

### 6.9 Capacity planning

**Full corpus (no curation/dedup):** ~6–8M chunks at 1024-d.

| Scenario | Chunks | RAM (int8 4×) | RAM (4-bit 8×) | RAM (1-bit 32×) | Original vectors on disk (fp16) |
|---|---:|---:|---:|---:|---:|
| Full corpus, low estimate | 6M | ~6.1 GB | ~3.1 GB | ~0.8 GB | ~12.3 GB |
| Full corpus, high estimate | 8M | ~8.2 GB | ~4.1 GB | ~1.0 GB | ~16.4 GB |
| After curation (~50%) | 3–4M | ~3.1–4.1 GB | ~1.5–2.0 GB | ~0.4–0.5 GB | ~6.1–8.2 GB |
| Tight core (~25%) | 1.5–2M | ~1.5–2.0 GB | ~0.8–1.0 GB | ~0.2–0.3 GB | ~3.1–4.1 GB |

Add ~20–50% overhead for HNSW links, payload indexes, sparse vectors/BM25 index, and segment/optimizer headroom. Payload text (if stored in Qdrant) is additional disk: roughly 2–4 GB per 1M chunks depending on chunk length (average 350–450 tokens ≈ 1–1.5k chars of Arabic), so full corpus with text in payload could add ~10–25 GB disk. Keep text outside Qdrant if disk is the main constraint.

### 6.10 Ingestion blueprint

1. Download `_meta/*.parquet` and `book_metadata.json`/`manifest.json` for all books (small, fast); build `books` registry and `curation` tables.
2. Apply curation + edition dedup; produce `approved_books.parquet` with `book_id`, `work_id`, `is_primary_edition`, `content_class`, `form`.
3. For each approved book, download `pages.jsonl` and `toc.jsonl` (or stream from HF); verify `manifest.json` SHA-256/row counts optionally.
4. Sort pages by `shamela_page_id`; parse TOC anchors; build sections and chunks per §6.3; write `chunks.parquet` + `parents.parquet` (or SQLite).
5. Produce `text` (clean original), `embed_text` (normalized + heading prefix), `lexical_text` (normalized, no prefix), and full payload; compute token counts with the embedding tokenizer.
6. Embed in batches (dense; optional sparse), validate vector norms/dimensions and spot-check retrieval.
7. Create Qdrant collection + payload indexes + quantization/HNSW config; bulk upsert in batches; wait for optimizer; create alias.
8. Run evaluation set; tune chunk size, fusion, quantization, reranker. If changing anything, build a new versioned collection and switch alias.
9. Back up: keep `chunks.parquet`, `parents.parquet`, Qdrant snapshots, and the curation registry; document `pipeline_version`.

---

## 7. Bottom-line recommendations

- **Use one curated main Qdrant collection** (`islamic_library_v1`, alias `islamic_library_current`) with payload filters; optionally one `islamic_reference_v1`; keep hadith units inside the main collection unless you need a dedicated hadith product.
- **Chunk by structure**: hadith units + TOC sections + paragraph/sentence splitting; target **350–500 normalized tokens**, max 512, 10–15% overlap, merge short sections; parent-child retrieval; never separate isnad from matn or split matn from its commentary.
- **Always merge `footnotes` with `body`**; in some books footnotes are the actual commentary or the majority of the content.
- **Order pages by `shamela_page_id`**; pages are interleaved across volumes in the raw JSONL.
- **Normalize for embedding, preserve original for display**: strip tashkeel/tatweel (≈36% fewer tokens overall; up to ~75% on fully vocalized books), unify alef/ya; store original text once.
- **Embedding/search default**: `BAAI/bge-m3` dense (1024-d) + sparse/BM25 hybrid with RRF + optional multilingual reranker; alternative `Qwen3-Embedding-0.6B`; evaluate on your own Arabic query set.
- **Quantization**: binary 1-bit + rescore for lowest RAM, 4-bit TurboQuant or int8 if recall needs it; `float16` originals on disk; test before committing.
- **Storage plan**: curate → deduplicate editions → normalize → keep payload lean/text outside Qdrant → quantize → on-disk HNSW. Full corpus is ~6–8M chunks; after curation/dedup expect ~1.5–5M depending on scope.
- **Curation is yours**: no automatic “Ahl al-Sunnah/Salafi/innovator” labels exist or should be guessed from metadata. Use a reviewed author/work allowlist and exclude unreviewed works by default.

---

## 8. Files produced

- `shamela4_investigation_report.md` — this report.
- `shamela4_books_catalogue.csv` — all 8,589 books with category, author, death year, format, pages, TOC entries, size, multi-part/volume/group info, and directory path.
- `shamela4_categories_summary.csv` — 40-category summary table.
- `shamela4_report.html` — visual dashboard summary (if generated alongside this report).

## 9. Method and confidence

- **Full metadata analysis:** all 8,589 rows in `book_metadata.parquet`, all 3,187 authors, 40 categories, 8,589 manifests, and all 8,589 `book_metadata.json` files; page/TOC/size totals from manifests.
- **TOC analysis:** 3,831,292 parsed TOC rows from 8,520 books (the remaining rows are in git-LFS pointer files not smudged during analysis; manifest total is 4,060,485).
- **Text/markup analysis:** 29 books sampled across categories and formats, 39,597 pages (~72 MB of `pages.jsonl`), covering hadith collections, commentaries, tafsir, aqeedah, fiqh, usul, history, language, thesis, manuscript, magazine, and transcribed lessons; plus book 1009 as a dedicated footnote/commentary case study.
- **Token estimates:** measured with `BAAI/bge-m3`, `intfloat/multilingual-e5-base`, and `Qwen3-Embedding-0.6B` tokenizers on sampled pages; full-corpus token/chunk counts are estimates (sampling-based) and should be validated on the final curated subset.
- **Auxiliary tables:** row counts, schemas, join coverage, and sample rows from all `_meta/*.parquet` files.
- **Caveat:** the 29-book sample is 0.4% of corpus bytes but was chosen to cover formats/genres; full-corpus averages (especially token counts, footnote share, and markup prevalence) may differ. Re-run the same measurements on the approved subset before final capacity planning.
