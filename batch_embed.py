import pandas as pd
import numpy as np
from openai import OpenAI
import os
import time
from dotenv import load_dotenv
load_dotenv()

# --- Configuration ---
# IMPORTANT: Replace with your actual OpenAI API key
# For better security, consider using environment variables
API_KEY = os.getenv("OPEN_AI_API_KEY")
if not API_KEY:
    raise ValueError("Please set the OPEN_AI_API_KEY environment variable with your OpenAI API key.")

# File paths
TRAIN_FILE = 'train.csv'
VAL_NO_TIES_FILE = 'val_no_ties.csv'
VAL_WITH_TIES_FILE = 'val_with_ties.csv'
TEST_FILE = 'test.csv'

# Sample sizes
N_TRAIN  = 1000
N_VAL = 100
N_TEST = 1000

# OpenAI model for embeddings
EMBEDDING_MODEL = "text-embedding-3-large"
BATCH_SIZE = 100 # A safe batch size to avoid token limits

# Output file names
OUTPUT_TRAIN_FILE = 'train_embedded.pkl'
OUTPUT_VAL_NO_TIES_FILE = 'val_no_ties_embedded.pkl'
OUTPUT_VAL_TIES_FILE = 'val_w_ties_embedded.pkl'
OUTPUT_TEST_FILE = 'test_embedded.pkl'


def load_and_sample_data(file_path, n_samples, name):
    """Loads a CSV file and returns a specified number of samples."""
    print(f"Loading and sampling {name} data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
        if len(df) < n_samples:
            print(f"Warning: {file_path} has only {len(df)} rows, which is less than the desired {n_samples} samples.")
            return df
        return df.sample(n=n_samples, random_state=42)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None

def get_batch_embeddings(texts, client, model=EMBEDDING_MODEL, batch_size=BATCH_SIZE):
    """
    Generates embeddings for a list of texts, handling API limits by chunking.
    """
    if not texts:
        print("Warning: No texts provided to embed.")
        return []
    
    all_embeddings = []
    print(f"Requesting embeddings for {len(texts)} prompts in batches of {batch_size}...")
    
    # Process the texts in mini-batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}...")
        
        try:
            start_time = time.time()
            # Make the API call for the current batch
            response = client.embeddings.create(
                input=batch,
                model=model
            )
            # Extract the embedding data and add to our list
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
            
            end_time = time.time()
            print(f"    -> Batch received in {end_time - start_time:.2f} seconds.")
            
            # A small delay is good practice to avoid hitting rate limits
            time.sleep(0.5)

        except Exception as e:
            print(f"An error occurred during the OpenAI API call for a batch: {e}")
            # If one batch fails, we stop and return None
            return None
            
    print(f"Successfully received all {len(all_embeddings)} embeddings.")
    return all_embeddings

def main():
    """Main script execution."""
    if API_KEY == "<your_openai_api_key_here>":
        print("Error: Please replace '<your_openai_api_key_here>' with your actual OpenAI API key.")
        return

    # Initialize the OpenAI client
    client = OpenAI(api_key=API_KEY)

    # 1. Load and sample the datasets
    train_df = load_and_sample_data(TRAIN_FILE, N_TRAIN, 'training')
    val_df = load_and_sample_data(VAL_NO_TIES_FILE, N_VAL, 'validation')
    val_df_ties = load_and_sample_data(VAL_WITH_TIES_FILE, N_VAL, 'validation with ties')
    test_df = load_and_sample_data(TEST_FILE, N_TEST, 'test')

    if train_df is None or val_df is None or test_df is None:
        print("Aborting due to missing data files.")
        return

    # 2. Combine all prompts for batching
    print("\nCombining prompts for efficient batch processing...")
    prompts_train = train_df['prompt'].fillna('').tolist()
    prompts_val_no_ties = val_df['prompt'].fillna('').tolist()
    prompts_val_ties = val_df_ties['prompt'].fillna('').tolist()
    prompts_test = test_df['prompt'].fillna('').tolist()

    all_prompts = prompts_train + prompts_val_no_ties + prompts_val_ties + prompts_test
    total_prompts = len(all_prompts)
    print(f"Total prompts to embed: {total_prompts}")

    # 3. Get embeddings in chunks
    all_embeddings = get_batch_embeddings(all_prompts, client)

    if all_embeddings is None or len(all_embeddings) != total_prompts:
        print("Aborting due to embedding generation failure or mismatch.")
        return

    # 4. Add embeddings back to their respective DataFrames
    print("\nAssigning embeddings back to DataFrames...")
    train_embeddings = all_embeddings[:len(prompts_train)]
    val_embeddings_no_ties = all_embeddings[len(prompts_train):len(prompts_train) + len(prompts_val_no_ties)]
    val_embeddings_ties = all_embeddings[len(prompts_train) + len(prompts_val_no_ties):len(prompts_train) + len(prompts_val_no_ties) + len(prompts_val_ties)]
    test_embeddings = all_embeddings[len(prompts_train) + len(prompts_val_no_ties) + len(prompts_val_ties):]

    train_df['embedding'] = train_embeddings
    val_df['embedding'] = val_embeddings_no_ties
    val_df_ties['embedding'] = val_embeddings_ties  
    test_df['embedding'] = test_embeddings

    # 5. Verify and save the results
    print("\nVerification:")
    print("Training DataFrame with new 'embedding' column:")
    print(train_df[['prompt', 'embedding']].head())
    
    train_df.to_pickle(OUTPUT_TRAIN_FILE)
    val_df.to_pickle(OUTPUT_VAL_NO_TIES_FILE)
    val_df_ties.to_pickle(OUTPUT_VAL_TIES_FILE)
    test_df.to_pickle(OUTPUT_TEST_FILE)

    print(f"\n✅ Success! DataFrames with embeddings have been saved to:")
    print(f"- {OUTPUT_TRAIN_FILE}")
    print(f"- {OUTPUT_VAL_NO_TIES_FILE}")
    print(f"- {OUTPUT_VAL_TIES_FILE}")
    print(f"- {OUTPUT_TEST_FILE}")


if __name__ == "__main__":
    main()
