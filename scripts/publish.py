"""Publish a verified stable tag from main into its reviewed GitHub draft."""

import argparse
import json
import os
import re
import subprocess
import time
from urllib.request import urlopen

from scripts.release import DIST, VERSION, digest

TARGETS = ("darwin-arm64", "darwin-x64", "linux-arm64", "linux-x64", "win32-x64")
MODELS = {"tts": "mili-linxi", "asr": "x-asr-mixed"}
REPO = "Jaxton07/percho-audio"
TAG = "v" + VERSION


def version(tag):
    # Protocol 1 clients accept stable versions only.
    if (
        not re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag)
        or len(tag) > 64
    ):
        raise ValueError(f"invalid stable version {tag}")
    return tuple(map(int, tag[1:].split(".")))


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True).strip()


def preflight():
    sha = os.environ["GITHUB_SHA"]
    if (
        os.environ["GITHUB_REPOSITORY"] != REPO
        or os.environ["GITHUB_REF"] != f"refs/tags/{TAG}"
    ):
        raise ValueError(
            "expected the official repository and a tag matching Cargo.toml"
        )
    if gh("api", f"repos/{REPO}/commits/{TAG}", "--jq", ".sha") != sha:
        raise ValueError("remote tag changed")
    if version(TAG) <= version(
        gh("release", "view", "--json", "tagName", "--jq", ".tagName")
    ):
        raise ValueError("the stable channel cannot be overwritten or downgraded")
    result = gh(
        "run",
        "list",
        "--workflow",
        "ci.yml",
        "--branch",
        "main",
        "--event",
        "push",
        "--commit",
        sha,
        "--limit",
        "1",
        "--json",
        "conclusion",
        "--jq",
        ".[0].conclusion",
    )
    if result != "success":
        raise ValueError("main CI has not passed for this commit")


def bundle():
    index = DIST / "index.json"
    data = json.loads(index.read_text())
    if data["tag"] != TAG or data["protocol"] != 1 or data["models"] != MODELS:
        raise ValueError("unexpected release identity")
    names = set(MODELS.values())
    for target in TARGETS:
        suffix = ".exe" if target.startswith("win32-") else ""
        for prefix, binary in (
            ("runtime-", "percho-audio"),
            ("xasr-runtime-", "percho-xasr"),
        ):
            name = prefix + target
            names.add(name)
            if binary + suffix not in data["assets"].get(name, {}).get("files", {}):
                raise ValueError(f"missing binary in {name}")
    if set(data["assets"]) != names:
        raise ValueError("incomplete or unexpected release assets")
    expected = {index.name: (index.stat().st_size, "sha256:" + digest(index))}
    for name, row in data["assets"].items():
        archive = DIST / (name + ".tar.gz")
        if (archive.stat().st_size, digest(archive)) != (row["bytes"], row["digest"]):
            raise ValueError(f"archive mismatch for {name}")
        expected[archive.name] = (row["bytes"], "sha256:" + row["digest"])
    return expected


def draft(expected):
    release = json.loads(
        gh(
            "release",
            "view",
            TAG,
            "--json",
            "tagName,targetCommitish,isDraft,isPrerelease,body,assets,databaseId",
        )
    )
    if (
        release["tagName"] != TAG
        or release["targetCommitish"] != os.environ["GITHUB_SHA"]
        or not release["isDraft"]
        or release["isPrerelease"]
        or not release["body"].strip()
    ):
        raise ValueError("expected a reviewed stable draft pinned to this commit")
    uploaded = set()
    for asset in release["assets"]:
        name = asset["name"]
        if (
            asset["state"] != "uploaded"
            or name in uploaded
            or expected.get(name) != (asset["size"], asset["digest"])
        ):
            raise ValueError(f"unexpected or mismatched draft asset {name}")
        uploaded.add(name)
    return release["databaseId"], set(expected) - uploaded


def publish(expected):
    preflight()
    release_id, missing = draft(expected)
    if missing:
        subprocess.run(
            ["gh", "release", "upload", TAG, *(DIST / n for n in sorted(missing))],
            check=True,
        )
    preflight()
    if draft(expected) != (release_id, set()):
        raise ValueError("draft changed or upload incomplete")
    gh(
        "api",
        "--method",
        "PATCH",
        f"repos/{REPO}/releases/{release_id}",
        "-F",
        "draft=false",
        "-f",
        "make_latest=true",
        "--silent",
    )
    print(f"Published {TAG}. Verifying the public update URL.", flush=True)
    url = f"https://github.com/{REPO}/releases/latest/download/index.json"
    for delay in (0, 5, 15, 30):
        time.sleep(delay)
        try:
            with urlopen(url, timeout=20) as response:
                if response.read(262145) == (DIST / "index.json").read_bytes():
                    return
        except OSError as exc:
            print(f"Public index unavailable: {exc}")
    raise RuntimeError("already published, check the public update URL before retrying")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["preflight", "preview", "publish"])
    task = parser.parse_args().task
    version(TAG)
    if task == "preflight":
        preflight()
    else:
        files = bundle()
        print(TAG, len(files), "assets", files["index.json"], flush=True)
        if task == "publish":
            publish(files)
