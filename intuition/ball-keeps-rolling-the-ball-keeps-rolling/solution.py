def roll(state, slope, step_size, keep):
    # state: [position, velocity], velocity = how far it moved last step
    # slope: how steeply the ground rises to the right here
    # step_size: how hard the slope pushes the ball each step
    # keep: 0 to 1, how much of its motion the ball keeps
    # return the new [position, velocity]
    position, velocity = state
    new_velocity = velocity*keep - slope*step_size
    new_pos = position + new_velocity
    return [new_pos,new_velocity] 