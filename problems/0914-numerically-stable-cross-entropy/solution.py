import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    #cross_entropy means how wrong the model prediction is 
    #and numerical stablity is needed to ensure expo dont explode 
    #steps 
    # apply softmax to logits ,
    # pick prob of correct class ,
    # calc its log -ve ,
    # take avg across all sample

    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim = True)

    correct_log_probs = log_probs.gather(1,targets.unsqueeze(1))
    return -correct_log_probs.mean()