"""Check the source branch and the title GitHub uses for the squash commit."""

import os
import re

TYPES = "feat|fix|perf|refactor|docs|test|ci|build|chore|style|revert"


def check(branch, title):
    if not re.fullmatch(rf"({TYPES}|dependabot)/[a-zA-Z0-9][a-zA-Z0-9._/-]*", branch):
        raise ValueError(
            "Use a topic branch such as feat/voice-speed or fix/asr-stream"
        )
    if not re.fullmatch(rf"({TYPES})(\([\w./-]+\))?!?: \S.*", title):
        raise ValueError("Use a PR title such as fix(asr): 保留短暂停顿前的文字")


if __name__ == "__main__":
    check(os.environ["HEAD_BRANCH"], os.environ["PR_TITLE"])
