# Postroman Latin

**A lemmatized corpus and pretrained word embeddings for Latin texts, 450–800 CE**

Postroman Latin is a research resource for historical semantics based on the [Latin Text Archive (LTA)](https://lta.bbaw.de/). It documents a corpus of 2,105 catalogue records, 5,220,742 tokens and 235,433 nonempty sequences in two representations. The selection is not a balanced sample or a critical edition.

## Corpus

Lemmas are lowercased; `v` is normalized to `u` and `j` to `i`. The POS representation preserves the Frankfurt Latin Lexicon part-of-speech suffix. The plain representation removes it. Generic annotations and ambiguous or missing superlemmas are excluded. Targeted philological corrections at 945 documented token positions preserve the token count and sequence boundaries.

| Representation | Full vocabulary | Min. frequency 5 | Min. frequency 50 |
|---|---:|---:|---:|
| Plain | 31,837 | 17,932 | 6,666 |
| POS | 35,310 | 19,764 | 7,003 |

See [corpus documentation](docs/CORPUS.md), [metadata](data/metadata.csv), and [corrections](docs/lemma_corrections.csv).

## Models

Four configurations combine plain/POS tokens with minimum frequencies of 5/50. Each uses Gensim FastText CBOW (100 dimensions, window 5, 10 epochs, no character n-grams, one worker), with ten runs using seeds 1–10. One representative per configuration is selected by mean Top-15 Jaccard agreement with the other nine runs on 300 fixed controls. LiLa benchmark accuracy does not enter representative selection.

| Model | Vocabulary | Mean Top-15 Jaccard | LiLa accuracy | LiLa coverage | Selected seed |
|---|---:|---:|---:|---:|---:|
| `postroman_plain_mc5` | 17,932 | 0.5528 | 80.02% | 31.03% | 3 |
| `postroman_plain_mc50` | 6,666 | 0.5929 | 82.22% | 3.26% | 3 |
| `postroman_pos_mc5` | 19,764 | 0.5410 | 79.27% | 14.86% | 3 |
| `postroman_pos_mc50` | 7,003 | 0.5899 | 82.35% | 1.85% | 5 |

**Recommended main model:** `postroman_plain_mc5`. Use `postroman_plain_mc50` when checking sensitivity to the frequency threshold on shared vocabulary. The POS models serve tasks requiring grammatical distinctions. Stability estimates concern the composition of nearest-neighbor lists on controls with at least 50 occurrences, not the entire MC5 vocabulary. Accuracy and coverage refer to the Classical-Latin-oriented LiLa synonym-selection test; they are not exhaustive measures of historical semantic quality. See [methods](docs/METHODS.md).

## Contents

```text
data/           # complete prepared corpus, metadata and vocabularies
raw_xml/        # exact source XML snapshots (local only)
models/         # four representatives, each .model and .vec
runs/           # all forty native training runs and cache metadata
private/        # manuscript, original reports and audit records (local only)
evaluation/    # controls, diagnostic pairs, LiLa benchmark
notebooks/      # training, validation and historical-semantic comparison
scripts/        # corpus reconstruction and result verification
results/        # recorded experimental tables
docs/           # selection rules, corrections, methods, licensing
```

This is the complete local research workspace, not a public release. The assembly utility installs the original corpus, XML snapshots, models and runs after checksum verification. Redistribution conditions remain to be confirmed. See [licensing](docs/DATA_LICENSE.md). Do not publish this directory as a whole. No public model download or DOI is claimed.

## Verify the recorded results

With Python 3.12 (no extra dependencies):

```shell
python scripts/verify_files.py --corpus --models --runs --xml
python scripts/check_article_results.py
```

The first command verifies the frozen small-file manifest, combined and individual corpus files, original XML, models and run cache. The second recalculates the comparisons with LatinISE and the Top-10/Top-15 stability of *ciuitas*, *pontifex* and *potestas* from the archived neighbor lists for all 40 runs. This checks the calculations, not the original training. The reference is McGillivray & Nowak (2025), p. 365, Table 5, https://doi.org/10.1484/M.LVLT-EB.5.143311. Their published lists are transcribed in `results/supplementary_article/latinise_table5.csv`.

## Reconstruct the corpus

The exact XML snapshots listed in `data/metadata.csv` are stored locally in `raw_xml/` as `<id>.xml`. Each record includes a download URL and the required SHA-256. Live LTA data may have changed; the reconstruction refuses to substitute a different snapshot. The script does not download XML automatically.

```shell
python scripts/prepare_corpus.py --xml-root raw_xml --check-only
```

Repeat `--xml-root` for additional directories. The script reconstructs both representations in metadata row order, checks all source hashes, section rules, correction paths and token positions, per-document hashes, line ranges, vocabulary tables and the final corpus hashes. It writes the corpus only after successful checks and refuses to overwrite an existing corpus. Add `--check-only` to verify without installing corpus files. Full reconstruction of all 2,105 source XML files was verified by the researcher: all document and corpus hashes, line ranges and vocabularies matched. Retrieval of identical snapshots from the current online LTA was not tested.

## Training and validation

Create a compatible Python environment and install the recorded dependencies and JupyterLab. The versions in `requirements.txt` reflect the original environment rather than a guarantee of availability or bitwise reproduction on every platform.

```shell
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab
```

The original experiment is already complete. Do not rerun training to start using the models. For intentional reproduction, run `notebooks/01_train_models.ipynb`, `notebooks/02_validate_models.ipynb` and `notebooks/03_supplementary_article.ipynb` from the repository root or `notebooks/`. The third notebook uses only the local `raw_xml/` directory. The training notebook writes models and results and verifies the corpus first. Keep an untouched copy of the archived reports if rerunning: outputs may vary across environments and the notebooks write to `results/`. The validation notebook can use the four original representative models and existing training reports without retraining. The original native models are stored in `models/` and the forty repeated runs in `runs/`. Both directories are local-only until distribution is cleared. To check the original files and compare their neighbors against the recorded lists:

```shell
python scripts/verify_files.py --models
python scripts/check_article_results.py --verify-models
```

With all 40 original native runs locally available, use `--runs` on `verify_files.py` and `--verify-runs` on `check_article_results.py`. The recorded hashes refer to the original experiment. Do not expect newly trained model files to have identical hashes across environments.

## Example

From the repository root:

```python
from gensim.models import KeyedVectors
kv = KeyedVectors.load_word2vec_format("models/postroman_plain_mc5.vec", binary=False)
print(kv.most_similar("populus", topn=15))
```

Native `.model` files use Python serialization; load only trusted files.

## Citation and licensing

See `CITATION.cff`. Cite the Latin Text Archive, the editions listed in the metadata, and the original LiLa benchmark and LatinISE comparison where applicable. A persistent identifier can be added after publication. The MIT licence is for original software only; it is not a blanket licence for texts, annotations, embeddings or third-party materials. See [data and model licensing](docs/DATA_LICENSE.md).

## Local archival materials

`private/manuscript/` contains the current Russian manuscript and bibliography. `private/reports/` retains the original final report ZIP files and the philological audit report. `private/audit/` contains the original audit checksums and correction decisions. These files are not publication materials by default. `file_manifest.json` is a frozen assembly manifest: an intentional edit or rerun will invalidate affected entries. Keep the original archived results before rerunning any notebook. The environment is not copied; recreate it or use the existing interpreter.
