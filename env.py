class EmailEnv:
    def __init__(self):
        self.emails = [
            ("Meeting at 5pm urgent", "urgent"),
            ("Win a free iPhone now", "spam"),
            ("Project deadline tomorrow", "work"),
            ("Let's hang out this weekend", "personal")
        ]
        self.index = 0

    def reset(self):
        self.index = 0
        return self.emails[self.index][0]

    def step(self, action):
        correct_label = self.emails[self.index][1]

        # Reward system
        if action == correct_label:
            reward = 1
        else:
            reward = -1

        self.index += 1
        done = self.index >= len(self.emails)

        if not done:
            next_state = self.emails[self.index][0]
        else:
            next_state = None

        return next_state, reward, done