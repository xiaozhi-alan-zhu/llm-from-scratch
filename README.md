# LLM From Scratch

Implementation of core LLM components from scratch, including BPE tokenization.

## Setup

### Download Datasets

The training datasets are not included in this repository due to their size. Download them with:

```bash
mkdir -p data
cd data

# TinyStories dataset
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

# OpenWebText sample
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

## Contents

- `train_bpe.py` - Byte-Pair Encoding (BPE) tokenizer training implementation
- `data/` - Directory for datasets and trained tokenizer artifacts (vocab.pkl, merges.pkl)
