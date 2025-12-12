# policy_iteration.py
import random
from environment import STATES, ACTIONS, TERMINAL_STATES, reward, next_state

def policy_iteration(gamma, epsilon=1e-6):
    policy = {s: random.choice(ACTIONS) for s in STATES if s not in TERMINAL_STATES}
    V = {s: 0 for s in STATES}
    iterations = 0

    while True:
        # Policy Evaluation
        while True:
            delta = 0
            for s in STATES:
                if s in TERMINAL_STATES:
                    continue
                v = V[s]
                s1 = next_state(s, policy[s])
                V[s] = reward(s1) + gamma * V[s1]
                delta = max(delta, abs(v - V[s]))
            if delta < epsilon:
                break

        # Policy Improvement
        stable = True
        for s in STATES:
            if s in TERMINAL_STATES:
                continue
            old = policy[s]
            policy[s] = max(
                ACTIONS,
                key=lambda a: reward(next_state(s, a)) + gamma * V[next_state(s, a)]
            )
            if old != policy[s]:
                stable = False

        iterations += 1
        if stable:
            break

    return V, policy, iterations

if __name__ == "__main__":
    for gamma in [0.9, 0.5, 0.1]:
        V, policy, iters = policy_iteration(gamma)
        print(f"\nPolicy Iteration (γ={gamma})")
        print("Iterations:", iters)
        print("Values:", V)
        print("Policy:", policy)
