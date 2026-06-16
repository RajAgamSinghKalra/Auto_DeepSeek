import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from workspace_paths import resolve_workspace_path


class WorkspacePathTests(unittest.TestCase):
    def test_implicit_write_stays_in_output_folder_and_does_not_overwrite(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            outputs = workspace / "outputs"
            first = resolve_workspace_path(workspace, outputs, None, full_access=False, allow_none=True)
            second = resolve_workspace_path(workspace, outputs, None, full_access=False, allow_none=True)
            self.assertEqual(first.parent, outputs.resolve())
            self.assertNotEqual(first, second)

    def test_restricted_relative_write_and_escape(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            self.assertEqual(resolve_workspace_path(workspace, workspace / "outputs", "sub/file.txt", full_access=False),
                             workspace.resolve() / "sub" / "file.txt")
            with self.assertRaisesRegex(ValueError, "outside the workspace"):
                resolve_workspace_path(workspace, workspace / "outputs", "../private.txt", full_access=False)
            with self.assertRaisesRegex(ValueError, "outside the workspace"):
                resolve_workspace_path(workspace, workspace / "outputs", str(Path(tmp) / "external.txt"), full_access=False)
