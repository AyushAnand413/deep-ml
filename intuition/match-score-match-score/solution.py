def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it
    score =0

    for pref , amt in zip(taste,movie):
        score += pref*amt
    return score    
