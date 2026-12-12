import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.runtime_paths import discover_mt5_common


class RuntimePathTests(unittest.TestCase):
    def test_discovers_windows_mt5_common_files_from_appdata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            common_files = (
                Path(temp_dir)
                / "MetaQuotes"
                / "Terminal"
                / "Common"
                / "Files"
            )
            common_files.mkdir(parents=True)

            with patch.dict(
                os.environ,
                {"APPDATA": temp_dir},
                clear=True,
            ):
                self.assertEqual(
                    discover_mt5_common(),
                    common_files.resolve(),
                )


if __name__ == "__main__":
    unittest.main()
