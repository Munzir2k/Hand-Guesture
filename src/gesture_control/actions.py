"""Part 9: map gesture names to keyboard/mouse actions (from config.yaml -> actions)."""
import pyautogui

pyautogui.FAILSAFE = True   # emergency stop: slam the mouse into a screen corner
pyautogui.PAUSE = 0         # no built-in delay after each call


def describe(spec):
    t = spec["type"]
    if t == "press":
        return f"press {spec['key']}"
    if t == "hotkey":
        return "hotkey " + "+".join(spec["keys"])
    if t == "scroll":
        return f"scroll {spec['amount']}"
    return f"unknown {t}"


class ActionExecutor:
    def __init__(self, cfg, dry_run=True):
        self.mapping = cfg["actions"]
        self.dry_run = dry_run

    def run(self, name):
        """Perform the action linked to a gesture. Returns its description, or None if unmapped."""
        spec = self.mapping.get(name)
        if spec is None:
            return None
        if not self.dry_run:
            t = spec["type"]
            if t == "press":
                pyautogui.press(spec["key"])
            elif t == "hotkey":
                pyautogui.hotkey(*spec["keys"])
            elif t == "scroll":
                pyautogui.scroll(spec["amount"])
            else:
                raise ValueError(f"unknown action type: {t}")
        return describe(spec)
