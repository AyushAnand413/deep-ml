def target(correct, classes, doubt):
    # correct: the right class's number (0 is the first)
    # classes: how many classes there are
    # doubt: 0 to 1, how much of your belief to spread around
    # return the chance to train toward for each class
    
    #we need to distribute the doubt in other classes equally 
    result = [doubt/classes] * classes
    result[correct] += 1-doubt
    return result
