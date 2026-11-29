import json
import sys

from sarflood.env_check import CheckResult, all_passed, check_command, check_module


class TestCheckModule:
    def test_importable_module_reports_its_version(self):
        assert check_module("json") == CheckResult("json", ok=True, detail=json.__version__)

    def test_module_without_version_still_passes(self):
        assert check_module("this").ok

    def test_missing_module_fails_with_reason(self):
        result = check_module("no_such_module_xyz")
        assert not result.ok
        assert "ModuleNotFoundError" in result.detail


class TestCheckCommand:
    def test_zero_exit_passes(self):
        assert check_command([sys.executable, "--version"]).ok

    def test_non_zero_exit_fails_with_exit_code(self):
        result = check_command([sys.executable, "-c", "raise SystemExit(3)"])
        assert (result.ok, result.detail) == (False, "exit 3")

    def test_missing_executable_fails(self):
        result = check_command(["no-such-command-xyz", "--help"])
        assert (result.name, result.ok) == ("no-such-command-xyz", False)


def test_all_passed_requires_every_result_ok():
    passed, failed = CheckResult("a", True, ""), CheckResult("b", False, "")
    assert all_passed([passed, passed])
    assert not all_passed([passed, failed])
