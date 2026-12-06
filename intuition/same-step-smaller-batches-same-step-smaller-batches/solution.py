def big_batch_slope(batch_slopes, batch_sizes):
    # batch_slopes: each small batch's AVERAGE slope over its photos
    # batch_sizes: how many photos were in each small batch
    # return the slope one big batch of all those photos would give
    #lets take weighted average
    total =0

    for i in range(len(batch_slopes)):
        total += batch_slopes[i]* batch_sizes[i]

    return total/sum(batch_sizes)
