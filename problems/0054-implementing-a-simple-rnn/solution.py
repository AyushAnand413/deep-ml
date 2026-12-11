import numpy as np

def rnn_forward(input_sequence: list[list[float]], initial_hidden_state: list[float], Wx: list[list[float]], Wh: list[list[float]], b: list[float]) -> list[float]:
    # Your code here

    #start with given memory
    h = np.asarray(initial_hidden_state,dtype=float)

    #weights from curr input to hidden layer 
    Wx = np.asarray(Wx, dtype=float)

    #weights from previous memory to hidden layer 
    Wh = np.asarray(Wh, dtype = float)

    b = np.asarray(b , dtype= float)

    for x in input_sequence:
        h = np.tanh(Wx @ x + Wh @ h + b) #use old memory and save new one 
         
    return np.round(h,4).tolist()