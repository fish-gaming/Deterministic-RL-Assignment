# Grid size: 3 x 4
WIDTH = 3
HEIGHT = 4

ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']

STATES = [(x, y) for x in range(WIDTH) for y in range(HEIGHT)]

TERMINAL_STATES = {(1, 1), (1, 2), (2, 1), (2, 3)}

REWARDS = {
    (1, 1): -10,
    (2, 1): -20,
    (1, 2): 10,
    (2, 3): 20
}

def reward(state):
    return REWARDS.get(state, 0)

def next_state(state, action):
    if state in TERMINAL_STATES:
        return state

    x, y = state

    if action == 'UP':
        y += 1
    elif action == 'DOWN':
        y -= 1
    elif action == 'LEFT':
        x -= 1
    elif action == 'RIGHT':
        x += 1

    if (x, y) not in STATES:
        return state

    return (x, y)
