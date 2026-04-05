class EmailAgent:
    def choose_action(self, state):
        state = state.lower()

        if "urgent" in state or "deadline" in state:
            return "urgent"
        elif "win" in state or "free" in state:
            return "spam"
        elif "meeting" in state or "project" in state:
            return "work"
        else:
            return "personal"