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
