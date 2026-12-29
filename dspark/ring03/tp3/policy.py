"""History-only policy. Start wide, cut after repeated early rejection."""


class Depth:
    def __init__(self, mode):
        if mode not in {"short", "full", "adaptive"}:
            raise ValueError(mode)
        self.mode = mode
        self.recent = []

    def choose(self):
        if self.mode == "full":
            return 7
        if self.mode == "short":
            return 3
        if len(self.recent) < 2:
            return 7
        return 3 if sum(x <= 2 for x in self.recent) >= 2 else 7

    def observe(self, offered, accepted):
        if offered != self.choose() or not 0 <= accepted <= offered:
            raise ValueError((offered, accepted))
        self.recent = (self.recent + [accepted])[-3:]
