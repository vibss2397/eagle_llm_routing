from core.eagle_algorithm import calculate_global_elo, predict_winner
import pandas as pd
import numpy as np
import tqdm
import sys


SAMPLE_P_VALUES = np.arange(0, 1.1, 0.1)  # Sample p values from 0 to 1 in increments of 0.1
model_a = 'gpt-4o-2024-08-06'
model_b = 'gpt-4o-mini-2024-07-18'


def get_eagle_accuracy(val_df, global_scores, train_df, p_weight):
    accuracy = 0
    # Implement the accuracy calculation logic here

    for i in tqdm.tqdm(range(len(val_df)), desc="Calculating EAGLE accuracy"):
        row = val_df.iloc[i]
        true_winner = model_a if row[f'{model_a}/score'] > row[f'{model_b}/score'] else model_b
        predicted_winner = predict_winner(row['embedding'], global_scores, train_df, p_weight=p_weight)
        if predicted_winner == true_winner:
            accuracy += 1
    return accuracy / len(val_df) if len(val_df) > 0 else 0


if __name__ == '__main__':
    print("Starting EAGLE accuracy tests...")
    # Test each p value and collect results
    args = sys.argv[1:]
    if args and args[0] == 'ties':
        file_name = 'val_w_ties_embedded.pkl'
        print("Using validation set with ties for testing.")
    else:
        file_name = 'val_no_ties_embedded.pkl'
        print("Using validation set without ties for testing.")
    
    train_df = pd.read_pickle('train_embedded.pkl')
    global_scores = calculate_global_elo(train_df)
    print(f"Global scores: {global_scores}")

    val_df = pd.read_pickle(file_name)

    # Collect results for each p value
    all_results = {}
    for p_val in  SAMPLE_P_VALUES:
        print(f"Testing p value: {p_val}")
        accuracy_val = get_eagle_accuracy(val_df, global_scores, train_df, p_weight=p_val)
        all_results[p_val] = accuracy_val
        print(f"Accuracy for p={p_val}: {accuracy_val:.2f}")

    best_p_val = max(all_results, key=all_results.get)
    best_accuracy = all_results[best_p_val]

    print(f"Best p value: {best_p_val}, Best accuracy: {best_accuracy:.2f}")

