---
language:
- ar
- de
- en
- es
- fr
- hi
- kn
- mr
- pt
- ru
- ta
- te
- th
- ur
- vi
- zh
license:
- cc-by-4.0
- cc-by-sa-4.0
- cc-by-nc-4.0
- cc-by-nc-sa-4.0
- afl-3.0
- mit
size_categories:
- 10M<n<100M
task_categories:
- text-classification
pretty_name: semcer judged edits
tags:
- ocr
- evaluation
- cer
- semcer
configs:
- config_name: edits
  default: true
  data_files: edits/*.parquet
- config_name: pairs
  data_files: pairs/*.parquet
- config_name: text
  data_files: text/*.parquet
- config_name: text_nc
  data_files: text_nc/*.parquet
- config_name: ratings
  data_files: ratings/meaning.parquet
- config_name: preferences
  data_files: ratings/preference.parquet
---

# semcer judged edits

61,068,402 character-level OCR errors, each rated by an LLM judge for how
much it damages the text. This is the data behind
[semcer](https://github.com/nguyenx2t/semcer) and the paper
[Equal CER, Unequal Damage: Severity-Weighted Character Error Rate for OCR](https://arxiv.org/abs/2610.20461).

Seven OCR and vision-language systems transcribed lines from 25 public datasets
in 16 languages. Each transcription was aligned to its reference by grapheme,
and a judge (DeepSeek V4 Flash) rated every edit on a 0 to 4 rubric. `severity`
is the judge's expected rating divided by 4, from 0 (harmless) to 1 (meaning
lost). The severities are AI-generated labels.

## Load

```python
from datasets import load_dataset

edits = load_dataset("nguyenx2t/semcer-judged-edits", "edits", split="train")   # one row per edit
pairs = load_dataset("nguyenx2t/semcer-judged-edits", "pairs", split="train")   # one row per (system, line)
text  = load_dataset("nguyenx2t/semcer-judged-edits", "text",  split="train")   # reference and hypothesis text
```

To load one language: `load_dataset("nguyenx2t/semcer-judged-edits", "edits", data_files="edits/vi.parquet")`.
The files are Parquet, so pandas, Polars and DuckDB also read them.

## Tables

| Config | Rows | One row per | Text |
|---|---|---|---|
| `edits` | 61,068,402 | judged edit | none |
| `pairs` | 1,575,942 | (system, line) pair, including exact matches | none |
| `text` | 774,026 | pair whose source allows redistribution | reference and hypothesis |
| `text_nc` | 84,429 | pair from a non-commercial source | reference and hypothesis |
| `ratings` | 789 | line rated by readers for meaning lost | none |
| `preferences` | 524 | pair of transcriptions of one line that readers compared | none |

`(system, id)` identifies a pair in every table. `edits` joins to `pairs` and to
the text tables on it.

### `edits`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `lang` | string | no | ISO 639-1 language of the line. |
| `dataset` | string | no | Source dataset of the reference line. |
| `system` | string | no | OCR / VLM system that produced the hypothesis. |
| `id` | string | no | Line id within the source dataset. (system, id) identifies a pair. |
| `edit_index` | int32 | no | 0-based position of the edit in the pair's alignment order. |
| `op` | string | no | SUB, DEL or INS. |
| `ref_index` | int32 | no | Reference grapheme index of the edit; for INS, the reference position it precedes. |
| `hyp_index` | int32 | no | Hypothesis grapheme index of the edit; for DEL, the last hypothesis index before it (0 at the start). |
| `hyp_grapheme` | string | yes | The grapheme the system wrote at this edit (its substitute or insertion). Null for DEL. |
| `severity` | double | yes | Judge severity in [0, 1]: E[digit]/4 over the judge's 0-4 rubric. Null when the judge call failed. |
| `p0` | float | yes | Judge probability of rubric digit 0, renormalized over digit tokens. Null when the distribution was not kept or the call failed. |
| `p1` | float | yes | Judge probability of rubric digit 1, renormalized over digit tokens. Null when the distribution was not kept or the call failed. |
| `p2` | float | yes | Judge probability of rubric digit 2, renormalized over digit tokens. Null when the distribution was not kept or the call failed. |
| `p3` | float | yes | Judge probability of rubric digit 3, renormalized over digit tokens. Null when the distribution was not kept or the call failed. |
| `p4` | float | yes | Judge probability of rubric digit 4, renormalized over digit tokens. Null when the distribution was not kept or the call failed. |
| `digit_mass` | float | yes | Probability mass the judge put on digit tokens before renormalization. Null with p0..p4. |
| `rescored` | bool | no | True when the first judge call failed and the severity comes from the 2026-09-03 re-send. |

### `pairs`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `lang` | string | no | ISO 639-1 language of the line. |
| `dataset` | string | no | Source dataset of the reference line. |
| `system` | string | no | OCR / VLM system that produced the hypothesis. |
| `id` | string | no | Line id within the source dataset. (system, id) identifies a pair. |
| `n_ref_graphemes` | int32 | no | Reference length in NFC extended grapheme clusters (the denominator). |
| `n_hyp_graphemes` | int32 | no | Hypothesis length in graphemes: n_ref - deletions + insertions. |
| `reference_sha256` | string | no | SHA-256 of the NFC reference text in UTF-8, to check a reference you restored yourself. |
| `n_edits` | int32 | no | Edits in the alignment. |
| `n_unscored` | int32 | no | Edits with a null severity (failed judge calls). |
| `n_rescored` | int32 | no | Edits whose severity comes from the 2026-09-03 re-send. |
| `cer` | double | no | n_edits / n_ref_graphemes. |
| `severity_sum` | double | no | Sum of the non-null severities. |
| `semcer` | double | yes | severity_sum / n_ref_graphemes. Null when any edit is unscored. |
| `semcer_impute_one` | double | no | (severity_sum + n_unscored) / n_ref_graphemes: each unscored edit charged 1.0. |
| `text_consistent` | bool | no | True when applying the edits to our copy of the reference reproduces our copy of the hypothesis. |

### `text / text_nc`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `lang` | string | no | ISO 639-1 language of the line. |
| `dataset` | string | no | Source dataset of the reference line. |
| `system` | string | no | OCR / VLM system that produced the hypothesis. |
| `id` | string | no | Line id within the source dataset. (system, id) identifies a pair. |
| `reference` | string | no | Reference transcription, NFC. |
| `hypothesis` | string | no | System transcription, NFC. |

### `ratings`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `study` | string | no | single-edit (the line has exactly one edit) or pair-level (any number of edits). |
| `item_id` | string | no | Item id within the study and language. |
| `split` | string | yes | dev or test for pair-level items; null for single-edit. |
| `lang` | string | no | ISO 639-1 language of the line. |
| `dataset` | string | no | Source dataset of the reference line. |
| `system` | string | no | OCR / VLM system that produced the hypothesis. |
| `id` | string | no | Line id within the source dataset. (system, id) identifies a pair. |
| `mean_rating` | double | no | Mean reader rating of how much meaning the transcription loses, on 0, 0.25, 0.5, 0.75, 1. |
| `n_readers` | int32 | no | Readers who rated the item. |

### `preferences`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `item_id` | string | no | Item id within the language. |
| `lang` | string | no | ISO 639-1 language of the line. |
| `dataset` | string | no | Source dataset of the reference line. |
| `id` | string | no | Line id; (system_a, id) and (system_b, id) are the two pairs compared. |
| `system_a` | string | no | System shown as output A. |
| `system_b` | string | no | System shown as output B. |
| `majority` | string | no | The output most readers chose as the better transcription: A, B, or tie. |
| `n_readers` | int32 | no | Readers who judged the item. |

The alignment is unit-cost over NFC extended grapheme clusters, with ties
broken substitution, then deletion, then insertion. Given a pair's text,
`regex.findall(r"\X", reference)[ref_index]` is the reference side of an edit.

## Failed judge calls

486,523 edits (0.80%) have a null `severity` because the
judge's answer could not be read as a rating. Most are in English, Vietnamese
and Chinese.

- `pairs.n_unscored` counts them per pair. `pairs.semcer` is null for the
  94,751 pairs that have any.
- `pairs.semcer_impute_one` charges each of them 1.0, as in the paper.
- `p0`..`p4` and `digit_mass` are null for failed calls, and for 14,736
  scored edits whose distribution was not kept.
- 2,437 failed calls on lines used in the reader studies were sent to the
  judge again on 2026-09-03. They have `rescored = true` and no distribution.

## Counts

### By language

| Language | Pairs | Edits | Unscored edits | Text rows | Non-commercial text rows |
|---|---|---|---|---|---|
| ar | 15,016 | 1,395,341 | 3 | 0 | 0 |
| de | 173,358 | 3,544,447 | 1 | 168,762 | 0 |
| en | 297,933 | 4,192,821 | 103,478 | 124,668 | 0 |
| es | 104,147 | 1,295,254 | 0 | 104,147 | 0 |
| fr | 183,288 | 2,898,881 | 0 | 103,902 | 75,208 |
| hi | 6,126 | 641,397 | 1 | 0 | 0 |
| kn | 7,133 | 731,279 | 2 | 5,033 | 0 |
| mr | 2,498 | 306,288 | 0 | 407 | 0 |
| pt | 95,403 | 5,076,261 | 44 | 95,403 | 0 |
| ru | 98,775 | 4,941,359 | 1 | 98,680 | 0 |
| ta | 6,784 | 955,596 | 0 | 0 | 0 |
| te | 4,633 | 642,506 | 0 | 0 | 0 |
| th | 94,531 | 13,121,509 | 989 | 6,812 | 0 |
| ur | 116,589 | 10,814,534 | 45 | 66,212 | 0 |
| vi | 166,149 | 8,018,052 | 342,278 | 0 | 0 |
| zh | 203,579 | 2,492,877 | 39,681 | 0 | 9,221 |

### By system

| System | Pairs | Edits | Unscored edits |
|---|---|---|---|
| `easyocr` | 229,395 | 8,598,574 | 104,539 |
| `gemma-4-26b-a4b-it` | 229,395 | 3,753,400 | 32,857 |
| `internvl3_5-38b` | 229,395 | 15,305,149 | 141,024 |
| `pp-ocrv5` | 199,597 | 8,080,328 | 93,674 |
| `qianfan-ocr` | 229,395 | 17,332,533 | 55,412 |
| `qwen3-5-9b` | 229,370 | 4,012,782 | 22,007 |
| `qwen3-6-27b` | 229,395 | 3,985,636 | 37,010 |

### By source dataset

| Source | Pairs | Edits | Text released |
|---|---|---|---|
| `bressay` | 95,403 | 5,076,261 | yes (CC BY 4.0) |
| `casia_hwdb2` | 104,614 | 1,047,360 | labels only |
| `coco_text` | 458 | 46,673 | yes (CC BY 4.0) |
| `ctw` | 9,221 | 865,646 | non-commercial (CC BY-NC-SA 4.0) |
| `german_hw` | 65,234 | 927,950 | yes (AFL-3.0) |
| `hiertext_lines` | 15,258 | 524,543 | yes (CC BY-SA 4.0) |
| `iam` | 69,838 | 827,303 | labels only |
| `icdar_ihdr` | 10,384 | 2,539,639 | labels only |
| `khatt` | 9,933 | 1,149,197 | labels only |
| `lsvt_lines` | 4,976 | 72,794 | labels only |
| `mlt2019` | 18,381 | 876,237 | labels only |
| `mozhi` | 78,925 | 6,386,642 | yes for kn, mr, ur (CC BY 4.0); labels only for the rest |
| `omnidocbench` | 181,362 | 785,202 | labels only |
| `rctw17_lines` | 495 | 8,747 | labels only |
| `rects` | 5,892 | 163,340 | labels only |
| `retas_lines` | 415,677 | 6,776,368 | yes (Public domain (US)) |
| `rimes` | 75,208 | 1,105,748 | non-commercial (CC BY-NC 4.0) |
| `school_notebooks_ru` | 98,775 | 4,941,359 | yes (MIT) |
| `textocr` | 4,852 | 1,017,414 | yes (CC BY 4.0) |
| `thai_hw` | 87,719 | 9,462,059 | labels only |
| `thaiocrbench` | 6,812 | 3,659,450 | yes (CC BY-SA 4.0) |
| `unhd` | 50,376 | 4,790,418 | labels only |
| `viebookread` | 104,940 | 5,444,005 | labels only |
| `vintext` | 12,621 | 976,106 | labels only |
| `vnondb` | 48,588 | 1,597,941 | labels only |

## Reader ratings

Native or fluent readers of English, Vietnamese and Chinese rated three sets
of lines from this corpus. Only per-item aggregates are released.

- `ratings`, study `single-edit` (87, 80, 86 items in en, vi, zh): the line has
  one edit, so `mean_rating` is a reader severity for that edit.
- `ratings`, study `pair-level` (178, 173, 185): lines with any number of edits.
- `preferences` (186, 169, 169): readers chose the better of two systems'
  transcriptions of one line. `majority` is A, B or tie.

Each row joins to `pairs` on `(system, id)`.

## Text and licenses

The labels (ids, indices, severities, distributions, ratings) are released
under CC BY 4.0 for all 25 sources. Text is released only where the source's
license allows it:

- `text`: `bressay`, `coco_text`, `textocr`, `hiertext_lines`, `thaiocrbench`, `retas_lines`, `german_hw`, `school_notebooks_ru`, and Mozhi for kn, mr, ur. Each source keeps its
  own license, listed in the table above.
- `text_nc`: `rimes` (CC BY-NC 4.0), `ctw` (CC BY-NC-SA 4.0). Non-commercial use only.

For commercial use: the text in `text` comes from sources whose licenses
allow commercial use (CC BY, CC BY-SA, AFL-3.0, MIT, public domain), and the
CC BY-SA sources also require share-alike. The text in `text_nc` is for
non-commercial use only. The labels in `edits`, `pairs`, `ratings` and
`preferences` are CC BY 4.0, but they cover all 25 sources, including
`rimes`, `ctw` and the label-only sources. Check each source's terms
before you use those labels commercially.
- Other sources have labels only: no reference text, and for each edit only
  the grapheme the system wrote.

For 96 pairs our copy of the text no longer reproduces the judged
alignment (`text_consistent = false`). Their labels are released without text.

## Restoring text for label-only sources

If you hold your own copy of a label-only source, `restore_text.py` in this
repository rebuilds the text. Give it your reference lines by `id`:

```bash
hf download nguyenx2t/semcer-judged-edits --repo-type dataset --local-dir semcer-data
python semcer-data/restore_text.py --data semcer-data --references my_refs.jsonl --output restored.jsonl
```

`my_refs.jsonl` has one object per line with `id` and `reference`. The script
checks each reference against `pairs.reference_sha256`, so a line that differs
from the one we judged is reported and not used. It then rebuilds every
system's transcription from the edits and writes rows in the format of the
`text` table. Our references are the source's transcriptions after Unicode NFC;
for scene-text sources they are the words of an image joined in reading order.
For a small share of lines one system (`easyocr`) was scored against a slightly
different reference; add a `system` field to give a reference for one system.

## How the judge was run

- The judge sees the full reference and hypothesis, then one edit with ten
  graphemes of context on each side, and answers with a rating from 0 to 4. The
  prompt is the same for the whole corpus.
- `severity` is the probability-weighted mean rating divided by 4, from the
  judge's token log-probabilities. A call is failed when less than half of the
  probability is on rating tokens.
- The API name `deepseek-v4-flash` served a preview model when the corpus was
  scored and a later model on 2026-09-03, when the `rescored` edits were sent.
- The judge was compared with human readers in English, Vietnamese and Chinese
  only.

## Citation

If you use this data or report semcer scores, please cite the paper:

```bibtex
@misc{nguyen2026semcer,
  title         = {Equal CER, Unequal Damage: Severity-Weighted Character Error Rate for OCR},
  author        = {Nguyen, Nguyen and Zang, Yongyi},
  year          = {2026},
  eprint        = {2610.20461},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.20461}
}
```

## Checks

`MANIFEST.json` lists every file with its row count and SHA-256.
