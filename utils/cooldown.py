"""
utils/cooldown.py
──────────────────
GPU cool-down utility.
Displays a countdown timer WITHOUT overwriting previous progress bars
(uses a brand-new tqdm bar that closes itself after the wait is done).
"""

import time
from tqdm import tqdm


def gpu_cooldown(seconds: int, batches_done: int):
    """
    Sleep for `seconds`, showing a dedicated countdown progress bar.
    The bar is a fresh tqdm instance so it appears below the training bar
    and does not overwrite it.
    """
    if seconds <= 0:
        return

    print()   # blank line so the cooldown bar sits cleanly below training output
    bar = tqdm(
        total=seconds,
        desc=f"  🌡️  GPU cooldown after {batches_done} batches",
        unit="s",
        colour="cyan",
        bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f}s  [{elapsed}<{remaining}]",
        leave=True,       # keep the completed bar visible
        position=None,    # auto-position below any existing bars
    )
    elapsed = 0
    while elapsed < seconds:
        time.sleep(1)
        bar.update(1)
        elapsed += 1
    bar.close()
    print()   # blank line after cooldown
