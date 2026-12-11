# true-friends

Code and data for the paper *True Friends: Cross-Lingual Alignment for Similar Words in
Subword, Character-Based and PIXEL Models*. Link coming soon. 


## Data

True friends are word pairs with similar form and the same meaning across related
languages: 12 Slavic languages (Latin and Cyrillic script) and 9 Germanic languages (Latin script),
extracted from FLORES-200 sentences. Each item is an ABX triplet: `X` in
one language, its true friend `A` in another, and a distractor `B` in `A`'s language.
A model is correct if `X` is closer to `A` than to `B`.

| File (`<family>` = `slavic` / `germanic`) | Paper | Items (Slavic / Germanic) |
|---|---|---|
| `<family>/true_friends_words_powered.jsonl` | main set | 50,502 / 35,630 |
| `<family>/true_friends_words_control.jsonl` | control set (`A`, `B` are corrupted non-words) | 50,498 / 35,623 |
| `<family>/true_friends_words_context.jsonl` | words in context | 50,502 / 35,630 |
| `<family>/true_friends_sentences.jsonl` | sentences | 5,200 / 4,000 |

Main fields: `X`, `A`, `B`, `X_lang`, `A_lang`, `script_category`
(`same_script` / `cross_script`) and `norm_edit_distance` (after romanization). The
context file adds each word's sentence (`*_context`) and character span (`*_span`), and
`B_insent`, a distractor from `A`'s own sentence. 

To rebuild the data:

```bash
python build_full_dataset.py slavic         # all candidate pairs (likewise germanic)
python pos_sanity_check.py _full            # POS check with Stanza
python build_powered_dataset.py             # main set
python build_control_dataset.py             # control set
python build_context_dataset.py             # words in context
(cd slavic && python build_benchmark.py)    # sentences (likewise germanic)
python build_flores_parallel.py             # sentences for the clustering analysis
```

## Models

`pretraining/` trains three encoders that differ only in their input: PIXEL (rendered
text), subword (64k BPE) and character (`codepoint`). Each model is trained on two corpus
variants: `original`, and `mixed`/`+translit`. PIXEL is
trained with [mpixel](https://github.com/ilkerkesen/mpixel) (Kesen et al., 2026;
tested with commit `10625eb`). Training configs are in `pretraining/configs/`.


```bash
# environment: Python 3.11 from mpixel's environment.yml, then
conda install -c conda-forge pycairo "pygobject>=3.42,<3.52"
pip install -r pretraining/requirements.txt
python pretraining/download_fonts.py

# corpus, one job per language (pol_Latn ... isl_Latn), then per variant
sbatch pretraining/run_prepare_corpus.sh <lang>
sbatch pretraining/run_pretokenize.sh <original|mixed>

# training: <variant> <seed>, seeds 1-3
sbatch pretraining/run_pretrain_pixel.sh original 1
sbatch pretraining/run_pretrain_subword.sh original 1
sbatch pretraining/run_pretrain_codepoint.sh original 1
```

## Probes and figures

```bash
sbatch pretraining/run_probe.sh <run> ...                       # e.g. pixel-original-s1
sbatch pretraining/run_probe.sh --levels words_context_insent,words_bare,sentences <run> ...
sbatch pretraining/run_probe.sh --steps all <run>-s1 ...        # learning curves (seed 1)
sbatch pretraining/run_char_probe.sh [--context] <run> ...      # Cyrillic-Latin letters
sbatch pretraining/run_cluster.sh <run> ...                     # t-SNE (seed 1), Table 1

python pretraining/plot_paper.py <probes> <char_probes> <clusters> [out dir]
python pretraining/plot_char_probes.py <char_probes> [--context]   # Tables 2 and 3
python render_water_slavic.py                                   # Figure 1
```
