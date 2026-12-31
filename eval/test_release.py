"""Offline tests of PR and release gates. Never contact GitHub."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_pr, publish


class PullRequest(unittest.TestCase):
    def test_branch_and_title(self):
        check_pr.check("feat/new-voice", "feat(tts): 新增朗读音色")
        check_pr.check("chore/release-workflow", "ci: test both workers")
        check_pr.check("fix/speech", "fix(asr)!: update format")
        for branch in ("main", "release/v1.2.3", "feat/", "my-work"):
            with self.assertRaises(ValueError):
                check_pr.check(branch, "feat: new voice")
        for title in ("misc", "feat:", "fix:  ", "fix: first\nsecond"):
            with self.assertRaises(ValueError):
                check_pr.check("fix/stream", title)


class Release(unittest.TestCase):
    def setUp(self):
        self.sha = "a" * 40
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "GITHUB_REPOSITORY": publish.REPO,
                    "GITHUB_SHA": self.sha,
                    "GITHUB_REF": "refs/tags/" + publish.TAG,
                },
            )
        )
        self.gh = self.enterContext(patch.object(publish, "gh"))

    def test_preflight(self):
        self.gh.side_effect = [self.sha, "v0.0.1", "success"]
        publish.preflight()
        for answers in (
            ["moved"],
            [self.sha, publish.TAG],
            [self.sha, "v999.0.0"],
            [self.sha, "v0.0.1", ""],
            [self.sha, "v0.0.1", "failure"],
        ):
            self.gh.side_effect = answers
            with self.assertRaises(ValueError):
                publish.preflight()
        for ref in ("refs/heads/main", "refs/tags/v0.0.0"):
            with patch.dict(os.environ, GITHUB_REF=ref), self.assertRaises(ValueError):
                publish.preflight()

    def test_stable_versions(self):
        self.assertGreater(publish.version("v1.10.0"), publish.version("v1.9.0"))
        for tag in ("v1", "1.1.0", "v01.2.3", "v1.0.0-beta.1"):
            with self.assertRaises(ValueError):
                publish.version(tag)

    def test_package_set(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(publish, "DIST", root))
        assets = {}
        for name in publish.MODELS.values():
            assets[name] = {"files": {"model": "value"}}
        for target in publish.TARGETS:
            suffix = ".exe" if target == "win32-x64" else ""
            assets["runtime-" + target] = {"files": {"percho-audio" + suffix: "value"}}
            assets["xasr-runtime-" + target] = {
                "files": {"percho-xasr" + suffix: "value"}
            }
        for name, meta in assets.items():
            (root / (name + ".tar.gz")).write_bytes(b"data")
            meta.update(bytes=4, digest=hashlib.sha256(b"data").hexdigest())
        data = dict(assets=assets, models=publish.MODELS, tag=publish.TAG, protocol=1)
        index = root / "index.json"
        index.write_text(json.dumps(data))
        self.assertEqual(len(publish.bundle()), 13)
        (root / "mili-linxi.tar.gz").write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "archive mismatch"):
            publish.bundle()
        del assets["runtime-win32-x64"]
        index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "missing binary"):
            publish.bundle()

    def test_draft_requires_exact_target_and_content(self):
        asset = dict(name="index.json", size=3, digest="sha256:abc", state="uploaded")
        expected = {
            "index.json": (3, "sha256:abc"),
            "pending.tar.gz": (6, "sha256:def"),
        }
        draft = dict(
            tagName=publish.TAG,
            targetCommitish=self.sha,
            isDraft=True,
            isPrerelease=False,
            body="Notes",
            assets=[asset],
            databaseId=11,
        )
        self.gh.return_value = json.dumps(draft)
        self.assertEqual(publish.draft(expected), (11, {"pending.tar.gz"}))
        for change in (
            dict(isDraft=False),
            dict(targetCommitish="main"),
            dict(body=""),
            dict(assets=[dict(asset, digest="sha256:changed")]),
            dict(assets=[dict(asset, state="new")]),
        ):
            self.gh.return_value = json.dumps(draft | change)
            with self.assertRaises(ValueError):
                publish.draft(expected)

    def test_no_publication_when_upload_is_incomplete(self):
        with (
            patch.object(publish, "preflight"),
            patch.object(publish, "draft", return_value=(1, {"a"})),
            patch.object(publish.subprocess, "run"),
            self.assertRaises(ValueError),
        ):
            publish.publish({"a": (3, "abc")})
        self.gh.assert_not_called()

    def test_publish_complete_draft_and_read_back_public_index(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "index.json").write_bytes(b"verified")
        with (
            patch.object(publish, "DIST", root),
            patch.object(publish, "preflight"),
            patch.object(publish, "draft", return_value=(11, set())),
            patch.object(publish, "urlopen", return_value=io.BytesIO(b"verified")),
            patch("builtins.print"),
        ):
            publish.publish({})
        self.gh.assert_called_once()
        self.assertIn("draft=false", self.gh.call_args.args)
        self.assertIn("repos/" + publish.REPO + "/releases/11", self.gh.call_args.args)
