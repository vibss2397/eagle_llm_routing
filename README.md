# EAGLE Router Implementation

A Python implementation of the EAGLE (Efficient Training-Free Router for Multi-LLM Inference) algorithm for intelligently routing queries between Large Language Models based on predicted performance.

## Overview

This repository implements the EAGLE router described in ["Eagle: Efficient Training-Free Router for Multi-LLM Inference"](https://arxiv.org/abs/2409.15518v2). The router combines global and local ELO ranking systems to predict which LLM (GPT-4o vs GPT-4o-mini) will perform better on a given query, enabling cost-effective model selection.

### Key Components

- **Global ELO**: Overall model performance across entire training dataset
- **Local ELO**: Task-specific performance based on semantically similar queries  
- **Weighted Combination**: Balances global and local scores using parameter P
- **Training-Free**: No model retraining required, only ELO score updates

## Project Structure
```
core/
├── eagle_algorithm.py    # Main EAGLE router implementation
├── elo_update.py        # ELO rating system functions
└── grid_search.py       # Hyperparameter optimization
batch_embed.py           # Batch embedding generation using OpenAI API
load_dataset.py          # Dataset preprocessing utilities
.env                     # Environment variables (API keys)
```

## Key Findings & Observations

### Dataset Characteristics
- **High Tie Rate**: ~85% of samples result in tied performance between GPT-4o and GPT-4o-mini
- **Training Set**: 1,673 clear winners vs 8,372 ties  
- **Validation Set**: 122 clear winners vs 879 ties

### Methodological Adaptations
For hyperparameter tuning and final testing, we cannot consider ties so the following strategy was used:
1. **Tie Handling Challenge**: High tie frequency (85%) severely reduced effective sample size for hyperparameter selection
2. **Solution**: Generated filtered validation dataset (`val_no_ties_embedded.pkl`) containing only clear winners (122 samples)
3. **Statistical Justification**: Ensures sufficient sample size for reliable P parameter optimization
4. **Evaluation Consistency**: Applied same filtering approach to test set for consistent evaluation
5. **Test set considerations**: To ensure a stable and meaningful evaluation of the model's performance, the final accuracy was calculated on a larger test set composed of all available non-tied samples from the test data.

### Performance Results
- **Optimal P'**: 0.2
- **Paper's P=0.5**: [Test accuracy]  
- **Optimized P'**: [Test accuracy]
- **Improvement**: [Difference]

### Limitations & Observations
- **Validation Instability**: Grid search results vary across runs due to small effective sample size (122 non-tied samples)

## Usage

1. **Setup**: Install dependencies and set OpenAI API key in `.env`
2. **Download data**: run `load_dataset.py` to download csv files.
3. **Embeddings**: Run `batch_embed.py` to generate embeddings for all datasets
4. **grid search**: Run `python -m core.grid_search` to get results for p value to be used
5. **Final testing**: Run `python -m core.test_eval p_val` with p value from the last set to get results.