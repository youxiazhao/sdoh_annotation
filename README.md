# SDOH Annotation

Code for annotating eviction and related social determinants of health (SDOH) in clinical notes. It covers three parts:

1. **Data augmentation**: GPT models write SDOH content for each label into MIMIC social-history notes and PMC case reports.
2. **Annotation in three steps**, each a separate classifier:

   | Step | Task | Labels |
   |---|---|---|
   | `step1` | Does the note contain eviction-related SDOH? | `No`, `Yes` |
   | `step2` | Eviction status and time frame | 7 `t3_Eviction_*` labels |
   | `step3` | Other housing, food and financial SDOH | 7 `t1_*` / `t2_*` labels |

3. **Model comparison**: DSPy-optimized GPT prompts, fine-tuned BERT-style encoders, and LoRA fine-tuned open LLMs.

## Repository contents

| File | Purpose |
|---|---|
| `definition.json` | Definition and few-shot examples for each of the 14 SDOH labels |
| `prompts.py` | Prompt templates for augmentation (MIMIC rewrite, PMC insertion) and definition refinement |
| `augmenting.py` | Generates augmented notes for one label from a CSV |
| `optimize_prompt.py` | Refines a label definition from expert feedback on misclassified notes |
| `SHARE_dspy_train.ipynb` | Trains and evaluates a DSPy annotator with GPT-4o / GPT-4o-mini |
| `SHARE_dspy_load.ipynb` | Reloads a saved DSPy annotator and annotates new notes |
| `SHARE_bert_ft.ipynb` | Fine-tunes BERT-style classifiers |
| `SHARE_step2_Qwen_2_5_+_Unsloth_2x_faster_finetuning.ipynb` | LoRA fine-tuning of Llama, Qwen and other causal LMs with Unsloth, for any of the three steps |

## Labels

Integer ids are the class ids used by the `*_no_reasoning` datasets and the BERT models.

| id | step1 | step2 | step3 |
|---|---|---|---|
| 0 | `No` | `t3_Eviction_absent` | `t1_Homelessness` |
| 1 | `Yes` | `t3_Eviction_present_history` | `t1_InadequateHousing` |
| 2 | | `t3_Eviction_present_current` | `t1_LackOfAdequateFood` |
| 3 | | `t3_Eviction_pending` | `t2_FinancialInsecurity` |
| 4 | | `t3_Eviction_mr_history` | `t2_HousingInstability` |
| 5 | | `t3_Eviction_mr_current` | `t2_MaterialHardship` |
| 6 | | `t3_Eviction_hypothetical` | `t2_TransportationInsecurity` |

For step2, the status part is `absent`, `present` (eviction completed), `pending` (notice served, not completed), `mr` (mutual rescission) or `hypothetical` (expected, not started). For `present` and `mr` the time frame is `current` (within the current calendar year) or `history` (earlier, or no time given). The prompt-based annotators can also answer `Other`.

## Data

The augmented datasets are on the Hugging Face Hub under `youxiazhao/`. Raw MIMIC notes are not included; they are available from PhysioNet to credentialed users.

| Dataset | Content |
|---|---|
| `eviction_annotation_{step}_sample_{n}` | Training set, columns `instruction`, `input`, `output`. `output` is `annotation: <label>` followed by `reasoning: ...` (step1: a bare `Yes`/`No`). |
| `eviction_annotation_{step}_sample_{n}_no_reasoning` | The same notes as columns `text`, `label` (integer id) |
| `eviction-devset-synth` | Dev set of augmented MIMIC notes, 20 per label, 280 notes |
| `eviction-devset-pmc` | Dev set of augmented PMC case reports, 8 per label, 104 notes |
| `avijit_sbdh`, `avijit_sbdh_no_reasoning` | Sentence-level SBDH data with multi-label annotations, 7,012 sentences |

Training sizes `n` are 100, 200, 500, 1000, 2000 for step1 and 200, 1000, 3000, 5000, 10000 for step2 and step3. The dev sets have columns `id`, `augmented_note`, `step1_label` and `step2/step3_label`; each notebook keeps only the rows whose label belongs to its step.

## Models

| Method | Models | Notebook |
|---|---|---|
| DSPy (chain of thought, `BootstrapFewShotWithRandomSearch`) | `gpt-4o`, `gpt-4o-mini` | `SHARE_dspy_train.ipynb`, `SHARE_dspy_load.ipynb` |
| Encoder fine-tuning | `bert-base-cased`, `dmis-lab/biobert-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `answerdotai/ModernBERT-base` | `SHARE_bert_ft.ipynb` |
| LoRA fine-tuning (Unsloth, 4-bit) | `unsloth/Llama-3.2-3B`, `unsloth/Meta-Llama-3.1-8B`, `unsloth/Qwen2.5-3B`, `unsloth/Qwen2.5-7B-Instruct` and Instruct variants; `BioMistral/BioMistral-7B`, `dmis-lab/llama-3-meerkat-8b-v1.0`, `ProbeMedicalYonseiMAILab/medllama3-v20` | `SHARE_step2_Qwen_2_5_+_Unsloth_2x_faster_finetuning.ipynb` |
| Seq2seq fine-tuning | `t5-base` | not included |

Trained checkpoints are published on the Hub as `youxiazhao/<Task>_<Model>_<n>`. `<Task>` is `Binary_classification` (step1), `Annotator_eviction` (step2) or `Annotator_non_eviction` (step3), and `<n>` is the training size. A `_no_reason` suffix marks LLMs trained on labels without reasoning. Examples: `youxiazhao/Annotator_eviction_bert-base-cased_3000`, `youxiazhao/Annotator_non_eviction_Qwen2.5-7B-Instruct_5000`.

## Running the notebooks

The notebooks run on Google Colab; the two fine-tuning notebooks need a GPU runtime. Each one installs its own dependencies in its first cells. Mounting Google Drive is optional and only keeps outputs after the session ends.

Each notebook has a **1. Configuration** section, and it is the only part you edit. Every dataset id, output path and model name after it is derived from these values:

| Notebook | Settings |
|---|---|
| `SHARE_bert_ft.ipynb` | `STEP`, `TRAIN_SIZE`, `BASE_MODEL`, `SEED`, `MAX_LENGTH`, `OUTPUT_ROOT`, `HF_PUSH_REPO`; `MODEL_TO_EVAL` and `DEV_SOURCES` in section 4 |
| `SHARE_step2_Qwen_...ipynb` | `STEP`, `TRAIN_SIZE`, `BASE_MODEL`, `SEED`, `EPOCHS`, `OUTPUT_ROOT`, `HF_PUSH_REPO`; `MODEL_TO_EVAL` and `DEV_SOURCES` in section 5 |
| `SHARE_dspy_train.ipynb` | `MODEL_NAME`, `STEP`, `SEED`, `TRAIN_SOURCE`, `TRAIN_LIMIT`, `DEV_SOURCE`, `OUTPUT_ROOT` |
| `SHARE_dspy_load.ipynb` | `MODEL_NAME`, `STEP`, `PROGRAM_PATH`, `INPUTS`, `TEXT_COLUMN` |

- The DSPy notebooks read the OpenAI key from the Colab secret `OPENAI_API_KEY`.
- `MODEL_TO_EVAL` takes either a local directory or a published checkpoint id, so the published models can be scored without retraining.
- Set `HF_PUSH_REPO` only when you want to upload a trained model to your own Hub account.
- `SHARE_dspy_load.ipynb` must use the same `STEP` as the training run, because the program is rebuilt from that step's description before the saved demonstrations are loaded.

Defaults match the paper runs: BERT truncates notes to 128 tokens and trains for 3 epochs at a learning rate of 5e-5 with seed 3407; the LLMs use LoRA r=16, 2 epochs, a learning rate of 2e-4 and a 1,024-token context; DSPy uses seed 2023 and selects the best candidate program on the training examples.

## Running the scripts

```bash
pip install -r requirements.txt
cp .env.example .env   # set OPENAI_API_KEY; Langfuse keys are optional
```

Augment one label. `--mode mimic` rewrites the whole note in under 100 words; `--mode pmc` inserts 1–2 sentences into the existing note:

```bash
python augmenting.py --input raw_notes/pmc/t2_MaterialHardship.csv \
    --output augmented/pmc/t2_MaterialHardship.csv \
    --label t2_MaterialHardship --mode pmc --note-column note
```

The output CSV keeps the input columns and adds `augmented_note` and `augment_error`. Rows that still fail after retries have an empty `augmented_note` and the error text in `augment_error`. Run without `--input` to augment a built-in example note.

Refine a definition from expert feedback; edit the cases in `main()` first:

```bash
python optimize_prompt.py
```
