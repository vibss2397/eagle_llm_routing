def update_elo(rating_a, rating_b, score_a, k=32):
    """
    Update Elo ratings based on the outcome of a match.
    
    Parameters:
    rating_a (float): Current rating of player A.
    rating_b (float): Current rating of player B.
    score_a (int): Score of player A (1 for win, 0 for loss).
    k (int): K-factor, which determines the sensitivity of the rating update.
    
    Returns:
    tuple: Updated ratings for player A and player B.
    """
    expected_a = 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    
    new_rating_a = rating_a + k * (score_a - expected_a)
    new_rating_b = rating_b + k * ((1 - score_a) - (1 - expected_a))
    return new_rating_a, new_rating_b