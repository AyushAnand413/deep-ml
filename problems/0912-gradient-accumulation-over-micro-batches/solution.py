import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    #clear exisitng grads 
    optimizer.zero_grad()
    total_loss =0
    n = len(micro_batches)

    for x,y in micro_batches:
        pred = model(x)
        loss = criterion(pred,y)

        total_loss += loss.item()

        (loss/n).backward()

    optimizer.step()

    return total_loss/n
