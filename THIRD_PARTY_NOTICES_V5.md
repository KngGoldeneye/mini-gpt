# Third-party data used by mini-gpt v5 Chat

The v5 training text is built from the datasets below by `prepare_data.py` (pre-training)
and `prepare_chat_sft.py` (chat fine-tuning). Each file is pinned to a Hugging Face dataset
commit and checked against its SHA-256. The text was cleaned (folded to ASCII, markup and
tables removed, filtered, de-duplicated) and, for the chat data, reformatted with
`<|user|>` / `<|assistant|>` / `<|endoftext|>` markers. Model weights trained on this text
are distributed with this attribution.

## Simple English Wikipedia articles (2023-11-01 dump), via the wikimedia/wikipedia dataset

- Used for: pre-training corpus
- Source: https://huggingface.co/datasets/wikimedia/wikipedia (commit `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`)
- File: `20231101.simple/train-00000-of-00001.parquet` (156.9 MB, SHA-256 `31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0`)
- Licence: CC-BY-SA-3.0 and GFDL

## Cosmopedia-100k synthetic stories, how-to guides and explanations (Hugging Face)

- Used for: pre-training corpus
- Source: https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-100k (commit `8fdb6dada238c1d46dd8cf61da2fb4f9c36f654d`)
- File: `data/train-00000-of-00002.parquet` (153.4 MB, SHA-256 `fe285ca4164b581ccd268962027c7d100c2d2df35dab41784c8f92d08c51dce7`)
- Licence: Apache-2.0

## SODA: million-scale dialogue distillation with social commonsense contextualization (Allen AI)

- Used for: pre-training corpus
- Source: https://huggingface.co/datasets/allenai/soda (commit `fdc848ab0183208ea7808206c91c724414d0a071`)
- File: `test.parquet` (84.2 MB, SHA-256 `edd0a57b460fa7faa3782b332327f3a4bc9681dcaaec88e77727c47fd5870180`)
- Licence: CC-BY-4.0

## Everyday multi-turn conversations (Hugging Face SmolLM team)

- Used for: chat fine-tuning (SFT)
- Source: https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k (commit `14f543216b9ba42b6b951dc5bd199460d193b162`)
- File: `data/train_sft-00000-of-00001.parquet` (2.1 MB, SHA-256 `4750214d12b4b92d07fca953e0b5cc59e313c575282d08b605c639aa87531daa`)
- Licence: Apache-2.0

## OpenAssistant Conversations 2 (LAION / OpenAssistant contributors)

- Used for: chat fine-tuning (SFT)
- Source: https://huggingface.co/datasets/OpenAssistant/oasst2 (commit `179dd21fc55192153d94adb0e0ce8f69e222bf75`)
- File: `data/train-00000-of-00001-88ba0162028a73fc.parquet` (63.5 MB, SHA-256 `9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1`)
- Licence: Apache-2.0

## databricks-dolly-15k instruction/response pairs (Databricks employees)

- Used for: chat fine-tuning (SFT)
- Source: https://huggingface.co/datasets/databricks/databricks-dolly-15k (commit `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`)
- File: `databricks-dolly-15k.jsonl` (13.1 MB, SHA-256 `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`)
- Licence: CC-BY-SA-3.0

## Hand-written conversations

- `prepare_chat_sft.py` also contains a small set of conversations written for this
  project (greetings, identity, small talk, the web demo's starter prompts). They are
  part of this repository and share its licence.
