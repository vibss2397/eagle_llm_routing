import pandas as pd

# model cols
MODEL_A_NAME = 'gpt-4o-2024-08-06'
MODEL_B_NAME = 'gpt-4o-mini-2024-07-18'

# Login using e.g. `huggingface-cli login` to access this dataset
splits = {'train': 'data/train-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet', 'val': 'data/val-00000-of-00001.parquet'}
train_df = pd.read_parquet("hf://datasets/notdiamond/repliqa_gpt4o_gpt4omini_evals/" + splits["train"])
train_df = train_df.sample(n=1000, random_state=42)  # Sample 1000 rows for training
train_df.to_csv("train.csv", index=False)

val_df = pd.read_parquet("hf://datasets/notdiamond/repliqa_gpt4o_gpt4omini_evals/" + splits["val"])
df_no_ties = val_df.loc[val_df[f'{MODEL_A_NAME}/score'] != val_df[f'{MODEL_B_NAME}/score']]
df_no_ties = df_no_ties.sample(n=100, random_state=42)  # Sample 100 rows without ties for testing
df_w_ties = val_df.sample(n=100, random_state=42)  # Sample 100 rows for testing
# For now, saving both versions
df_no_ties.to_csv("val_no_ties.csv", index=False)
df_w_ties.to_csv("val_with_ties.csv", index=False)

test_df = pd.read_parquet("hf://datasets/notdiamond/repliqa_gpt4o_gpt4omini_evals/" + splits["test"])
# test_df = test_df.sample(n=100, random_state=42)  # Sample 100 rows for testing
test_df.to_csv("test.csv", index=False)


# print statistics and non tied samples
print(f"Train set size: {len(train_df)}, number of non-tied samples: {train_df[train_df[f'{MODEL_A_NAME}/score'] != train_df[f'{MODEL_B_NAME}/score']].shape[0]}")
print(f"Validation set size (with ties): {len(df_w_ties)}, number of non-tied samples: {df_w_ties[df_w_ties[f'{MODEL_A_NAME}/score'] != df_w_ties[f'{MODEL_B_NAME}/score']].shape[0]}")
print(f"Test set size: {len(test_df)}, number of non-tied samples: {test_df[test_df[f'{MODEL_A_NAME}/score'] != test_df[f'{MODEL_B_NAME}/score']].shape[0]}")