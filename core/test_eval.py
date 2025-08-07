import pandas as pd
from tqdm import tqdm
import sys

from core.eagle_algorithm import calculate_global_elo, predict_winner


MODEL_A_NAME = 'gpt-4o-2024-08-06'
MODEL_B_NAME = 'gpt-4o-mini-2024-07-18'
# P value from the paper's Appendix A
PAPER_P = 0.5 

def evaluate_on_test_set(test_df, global_scores, train_df, p_weight):
    """Calculates the accuracy on the test set for a given P value, ignoring ties."""
    correct_predictions = 0
    score_a_col = f'{MODEL_A_NAME}/score'
    score_b_col = f'{MODEL_B_NAME}/score'

    # Filter out ties from the test set for accuracy calculation
    non_tied_samples = test_df[test_df[score_a_col] != test_df[score_b_col]]
    total_for_accuracy = len(non_tied_samples)

    if total_for_accuracy == 0:
        print("Warning: No non-tied samples found in the test set to evaluate.")
        return 0.0

    for _, row in tqdm(non_tied_samples.iterrows(), total=total_for_accuracy, desc=f"Evaluating with P={p_weight}"):
        query_embedding = row['embedding']
        actual_winner = MODEL_A_NAME if row[score_a_col] > row[score_b_col] else MODEL_B_NAME
        
        predicted_winner = predict_winner(
            query_embedding=query_embedding,
            global_scores=global_scores,
            train_df=train_df,
            p_weight=p_weight
        )
        
        if predicted_winner == actual_winner:
            correct_predictions += 1
            
    return correct_predictions / total_for_accuracy

if __name__ == '__main__':
    # Set up command-line argument parser
    args = sys.argv[1:]
    if len(args) != 1:
        raise ValueError("Please provide the P value to test as a command-line argument.")
    try:
        optimal_p = float(args[0])
    except Exception as e:
        raise ValueError(f"Invalid P value provided: {args[0]}. Please provide a valid float value.") from e

    # load data
    print("Loading data from .pkl files...")
    try:
        train_df = pd.read_pickle('train_embedded.pkl')
        test_df = pd.read_pickle('test_embedded.pkl')
    except FileNotFoundError:
        print("Error: Make sure 'train_embedded.pkl' and 'test_embedded.pkl' are in the same directory.")
        exit()

    # calculate global elo scores
    global_elo_scores = calculate_global_elo(train_df)

    # 3. Evaluate with the paper's default P
    print(f"\n--- Evaluating with paper's default hyperparameter (P={PAPER_P}) ---")
    accuracy_paper = evaluate_on_test_set(test_df, global_elo_scores, train_df, p_weight=PAPER_P)
    
    # 4. Evaluate with your optimized P'
    print(f"\n--- Evaluating with your optimized hyperparameter (P'={optimal_p}) ---")
    accuracy_optimized = evaluate_on_test_set(test_df, global_elo_scores, train_df, p_weight=optimal_p)

    # 5. Report final results
    print("\n" + "="*55)
    print(" " * 16 + "FINAL RESULTS ON TEST SET")
    print("="*55)
    print(f"   Accuracy with paper's P={PAPER_P}:      {accuracy_paper:.2%}")
    print(f"   Accuracy with optimized P'={optimal_p}:   {accuracy_optimized:.2%}")
    print("="*55)
