def steps(slopes_seen, step_size):
    # slopes_seen: one list per direction, every slope felt so far
    # step_size: the biggest step you'd ever take
    # return the step to take now in each direction
    result = []

    for history in slopes_seen:
        latest = history[-1]
        
        total =0
        for slope in history:
            total = total + slope*slope

        average = sum(history) / len(history)
        scale = (total / len(history)) ** 0.5

        if scale==0:
            result.append(0)
        else:
            result.append(-step_size * average/ scale)
    
    return result