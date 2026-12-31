"""Local web preview tests that do not start a browser or access the network."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_emberhold_web as preview


class PreviewTests(unittest.TestCase):
    def test_safe_launch_is_scoped_to_browser(self):
        with TemporaryDirectory() as home, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(preview.platform, "system", return_value="Linux"), \
                patch.object(preview.platform, "machine", return_value="x86_64"), \
                patch.object(preview.shutil, "which", return_value="/usr/bin/waterfox"), \
                patch.dict(os.environ, GLIBC_TUNABLES="glibc.malloc.check=0"), \
                patch.object(preview.subprocess, "Popen") as start:
            url = "http://127.0.0.1:8000/"
            preview.launch_safe(url)
            args = start.call_args.args[0]
            self.assertIn("-no-remote", args)
            self.assertTrue(Path(args[args.index("-profile") + 1]).is_dir())
            self.assertEqual(args[-1], url)
            self.assertEqual(os.environ["GLIBC_TUNABLES"], "glibc.malloc.check=0")
            self.assertEqual(start.call_args.kwargs["env"]["GLIBC_TUNABLES"],
                             "glibc.malloc.check=0:glibc.cpu.x86_non_temporal_threshold=1073741824")


class RuntimeTests(unittest.TestCase):
    def test_bundle_uses_local_package_index(self):
        import json
        import emberhold_runtime as runtime

        html = 'config = { cdn : "https://pygame-web.github.io/cdn/0.9.3/", }'
        with TemporaryDirectory() as folder, patch.object(runtime, "fetch", return_value=b"platform.shell = shell"):
            root = Path(folder)
            page = runtime.bundle(root, html)
            self.assertNotIn(runtime.CDN, page)
            self.assertIn("document.baseURI", page)
            self.assertEqual({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()},
                             runtime.FILES)
            index = json.loads((root / "runtime" / runtime.INDEX).read_text())
            self.assertTrue((root / "runtime" / index["pygame"]).is_file())
            self.assertIn("PYGPI", (root / "runtime/0.9.3/cpythonrc.py").read_text())

    def test_bad_runtime_download_is_not_cached(self):
        import emberhold_runtime as runtime
        from io import BytesIO

        with TemporaryDirectory() as folder, patch.object(runtime, "CACHE", Path(folder)), \
                patch.object(runtime, "urlopen", return_value=BytesIO(b"incomplete")):
            with self.assertRaises(ValueError):
                runtime.fetch(runtime.WHEEL, runtime.HASHES[runtime.WHEEL])
            self.assertFalse((Path(folder) / runtime.WHEEL).exists())
