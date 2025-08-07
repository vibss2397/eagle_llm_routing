from core.elo_update import update_elo
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# --- Configuration ---
MODEL_A_NAME = 'gpt-4o-2024-08-06'
MODEL_B_NAME = 'gpt-4o-mini-2024-07-18'
INITIAL_RATING = 100
K = 32
N = 20

def calculate_global_elo(train_df, k_factor=K):
    """
    Calculates the global ELO scores for models using the entire training dataset.
    
    Args:
        train_df (pd.DataFrame): The training data.
        k_factor (int): The ELO K-factor.
        
    Returns:
        dict: A dictionary with the final global ELO scores for each model.
    """
    print("Calculating Eagle-Global scores...")
    # Initialize ratings
    ratings = {MODEL_A_NAME: INITIAL_RATING, MODEL_B_NAME: INITIAL_RATING}
    
    # Get score column names
    score_a_col = f'{MODEL_A_NAME}/score'
    score_b_col = f'{MODEL_B_NAME}/score'
    
    # Iterate through every match in the training data
    for _, row in train_df.iterrows():
        score_a = row[score_a_col]
        score_b = row[score_b_col]
        
        # Determine the outcome for model A
        if score_a > score_b:
            outcome = 1.0  # Model A wins
        elif score_b > score_a:
            outcome = 0.0  # Model A loses
        else:
            outcome = 0.5  # A tie
            
        # Update ratings based on this outcome
        ratings[MODEL_A_NAME], ratings[MODEL_B_NAME] = update_elo(
            ratings[MODEL_A_NAME],
            ratings[MODEL_B_NAME],
            outcome,
            k_factor
        )
        
    print(f"Finished Eagle-Global. Final scores: {ratings}")
    return ratings

def predict_winner(query_embedding, global_scores, train_df, k_factor=K, n_neighbors=N, p_weight=0.5):
    """
    Predicts the winning model for a query using the full EAGLE logic.
    
    Args:
        query_embedding (np.array): The embedding for the new query.
        global_scores (dict): The pre-calculated Eagle-Global scores.
        train_df (pd.DataFrame): The training data with pre-computed embeddings.
        k_factor (int): ELO K-factor.
        n_neighbors (int): Number of nearest neighbors (N) to consider for local scores.
        p_weight (float): The weight (P) for the global score.
        
    Returns:
        str: The name of the predicted winning model.
    """
    # 1. Find N nearest neighbors efficiently
    # Reshape query embedding for compatibility with cosine_similarity
    query_embedding_reshaped = np.array(query_embedding).reshape(1, -1)
    train_embeddings = np.vstack(train_df['embedding'].values)
    
    # Calculate cosine similarity in a single vectorized operation
    similarities = cosine_similarity(query_embedding_reshaped, train_embeddings)[0]
    
    # Get the indices of the top N most similar prompts (excluding the prompt itself if it's in the set)
    # We use argpartition which is faster than argsort for finding top N
    top_n = np.argpartition(similarities, -n_neighbors)[-n_neighbors:]
    
    # 2. Calculate local ELO scores
    # Initialize local scores with the global scores as a starting point
    local_scores = global_scores.copy()
    
    # Iterate through the top N neighbors to update local scores
    for idx in top_n:
        neighbor_row = train_df.iloc[idx]
        score_a = neighbor_row[f'{MODEL_A_NAME}/score']
        score_b = neighbor_row[f'{MODEL_B_NAME}/score']
        
        # Determine outcome and update local scores
        if score_a > score_b:
            outcome = 1.0
        elif score_b > score_a:
            outcome = 0.0
        else:
            outcome = 0.5
        
        local_scores[MODEL_A_NAME], local_scores[MODEL_B_NAME] = update_elo(
            local_scores[MODEL_A_NAME],
            local_scores[MODEL_B_NAME],
            outcome,
            k_factor
        )

    # 3. Calculate final scores by combining global and local scores using the weight P
    final_score_a = (p_weight * global_scores[MODEL_A_NAME]) + ((1 - p_weight) * local_scores[MODEL_A_NAME])
    final_score_b = (p_weight * global_scores[MODEL_B_NAME]) + ((1 - p_weight) * local_scores[MODEL_B_NAME])
    return MODEL_A_NAME if final_score_a > final_score_b else MODEL_B_NAME


if __name__ == '__main__':
    val_df = pd.read_pickle('val_embedded.pkl')
    train_df = pd.read_pickle('train_embedded.pkl')
    global_scores = calculate_global_elo(train_df)

    # Test on first 5 validation samples
    print("Testing on 5 validation samples...")
    correct = 0
    # Only count non-tied samples for accuracy
    total_non_tied = 0 

    for i in range(5):
        row = val_df.iloc[i]
        
        gpt4o_score = row['gpt-4o-2024-08-06/score']
        mini_score = row['gpt-4o-mini-2024-07-18/score']
        
        # Skip ties when calculating accuracy
        if gpt4o_score == mini_score:
            print(f"Sample {i}: True=tie, Skipped for accuracy.")
            continue

        total_non_tied += 1
        true_winner = 'gpt-4o-2024-08-06' if gpt4o_score > mini_score else 'gpt-4o-mini-2024-07-18'
        
        predicted_winner = predict_winner(row['embedding'], global_scores, train_df, p_weight=0.5)
        
        is_correct = (predicted_winner == true_winner)
        
        print(f"Sample {i}: True={true_winner}, Predicted={predicted_winner}, Correct={is_correct}")
        
        if is_correct:
            correct += 1

    if total_non_tied > 0:
        accuracy = correct / total_non_tied
        print(f"Quick test accuracy on non-tied samples: {correct}/{total_non_tied} = {accuracy:.2%}")
    else:
        print("No non-tied samples to calculate accuracy.")
