import random


class EntryRL:
    def __init__(self):
        self.q_table = {}

    def get_state(self, features):
        return tuple(features[:50])

    def choose_action(self, state):
        if random.random() < 0.1:
            return random.randint(1, 3)

        return self.q_table.get(state, 2)

    def update(self, state, reward):
        self.q_table[state] = reward
