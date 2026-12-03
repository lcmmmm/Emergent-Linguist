# Emergent Linguist

**Can LLMs learn a language they have never seen?**

We built a constructed language (conlang) by transforming English with feature values from the [World Atlas of Language Structures](https://wals.info) (WALS). We then tested whether large language models can learn it from a single parallel story, as in a Rosetta Stone puzzle, and translate new sentences.

```
English:  The house was found by the farmer.        Can the old man see the mountain?
Conlang:  Rommo demmiqo kesar.                       Soos yosmo oalon telmiqo laro rapo?
```

## How the conlang is built

Each English sentence is parsed once with spaCy. The pipeline then edits a list of token records, which keep each word's tags and dependency head, and finally writes them out as conlang:

```
English sentence
  → spaCy parse → token records
  → sentence rewrites   (yes/no question particle, passive → active)
  → word order          (SOV, postpositions, genitive-noun, noun-adjective, relative clause-noun)
  → clause markers      (causative, accusative, applicative)
  → morphology          (two genders, definite suffix, plural prefix, case suffixes)
  → word translation    (English lemma → made-up word, from lexicon.tsv)
  → conlang sentence
```

The WALS features were split into three groups, and each group's rules live in its own section of `conlang_transformation_functions.py`:

| Group | WALS features (examples) | Details |
|---|---|---|
| Simple clauses | 98A, 107A, 109A, 111A, 116A | `yes_no_to_particle`, `passive_to_active`, `mark_causative_and_reorder`, `mark_applicative`, `mark_accusatives` |
| Word order | 81A, 85A, 86A, 87A, 90A | [docs/word_order.md](docs/word_order.md) |
| Morphology and nominal categories | 30A, 33A, 37A, 49A, 57A, ... | [docs/morphology.md](docs/morphology.md) |

`conlang_validation/validate_conlang.py` compares the conlang's WALS values with every language in WALS, to check that it is new (not too close to any real language) and plausible (not an unusual mix of features).

## Experiments

Each test shows a model the story as sentence pairs (English and conlang), then asks it to translate new sentences, either into the conlang or into English.

- **Stories:** 250, 500 and 1000 words, with 15, 30 and 60 test sentences (`llm_tests/`)
- **Models:**
  - Gemma 3 (4B, 12B, 27B)
  - Qwen3.5 (35B, 122B, 397B), with thinking on and off
  - GPT-5.4 (nano, mini, full), with thinking on and off
  - GPT-4.1
- **Calls:** 540 calls through OpenRouter, $12.88 in total. Settings, providers and costs are in [docs/model_calls.md](docs/model_calls.md).
- **Scoring:**
  - Overall: chrF
  - Three skills, each against a baseline: roots (did the model use the right words?), word order (Kendall's τ) and grammar (affixes on correctly translated roots)
  - Details: [scoring/README.md](scoring/README.md)

### Results (English → conlang, 1000-word story, no thinking)

| Model | Overall (chrF) | Roots (F1) | Word order (τ) | Grammar (affix F1) |
|---|---|---|---|---|
| Gemma 3 4B | 0.22 | 0.28 | 0.71* | 0.62 |
| Gemma 3 12B | 0.39 | 0.54 | 0.79 | 0.64 |
| Gemma 3 27B | 0.45 | 0.65 | 0.85 | 0.61 |
| Qwen3.5 35B | 0.48 | 0.71 | 0.79 | 0.61 |
| Qwen3.5 122B | 0.53 | 0.74 | 0.80 | 0.65 |
| Qwen3.5 397B | 0.60 | 0.82 | 0.84 | 0.67 |
| **Baseline** | 0.14 | 0.08 | 0.20 | 0.57 |

\* Only 7% of word pairs could be compared, because few roots were right.

- **Vocabulary scales with model size.** Root F1 rises steadily from 0.28 to 0.82.
- **Word order is learned once the roots are right.** τ is about 0.8, against 0.20 for keeping English word order.
- **Grammar is not learned.** Affix scores stay close to the baseline of always using each root's most common form.
- **Reasoning helps vocabulary but not grammar.** Thinking raised GPT-5.4 nano's root F1 by 0.28 but left affix scores unchanged.
- **Size is confounded with model family and architecture.** The Qwen3.5 models are mixture-of-experts with 3B to 17B active parameters, so the jump from Gemma to Qwen is not only a size effect.

Figures are in `scoring/output/figures/`.

## Repository layout

```
conlang_transformation_functions.py   the whole English → conlang pipeline
lexicon.tsv, build_lexicon.py          English lemma → conlang word, and the script that builds it
lemma_list.txt                         lemmas the stories were written from
ConLangTests.ipynb                     building the lemma lists and checking story/test-sentence similarity
make_llm_test.py                       builds the prompts and answer keys in llm_tests/
run_llm_tests.py                       sends the prompts through OpenRouter; replies go to results/
llm_tests/                             stories, test sentences, prompts and answer keys
results/                               every model reply, with settings, tokens and cost
scoring/                               scorer, metrics, figures and scored output
conlang_validation/                    WALS data and the novelty / plausibility check
docs/                                  word order, morphology, LLM tests and model call details
```

## Setup

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Translate English:

```python
from conlang_transformation_functions import translate_passage

print(translate_passage("The old man sees the mountain.", seed=0))
```

Words that are not in `lexicon.tsv` stay in English, so new text should use the story vocabulary in `llm_tests/*_story_lemma_list.txt`. The seed fixes the random clause order of causative sentences.

Reproduce the experiments:

```bash
python make_llm_test.py 1000              # also 500, 250
python run_llm_tests.py --dry-run         # lists the calls; without --dry-run it sends them (needs OPENROUTER_API_KEY in .env)
python scoring/score.py                   # scores everything in results/
python scoring/plots/make_all.py          # draws the figures
python conlang_validation/validate_conlang.py
```

The `meaning` metric uses a sentence-embedding model (all-MiniLM-L6-v2) that the scorer loads from the local cache. Download it once with `sentence-transformers` before scoring.

## References

- Dryer, M. S. & Haspelmath, M. (eds.). *The World Atlas of Language Structures Online*. 2013.
- Honnibal, M. et al. *spaCy: Industrial-strength Natural Language Processing in Python*. 2020.
- Ravfogel, S., Goldberg, Y. & Linzen, T. *Studying the Inductive Biases of RNNs with Synthetic Variations of Natural Languages*. NAACL 2019.
- Wang, D. & Eisner, J. *The Galactic Dependencies Treebanks: Getting More Data by Synthesizing New Languages*. TACL 2016.
