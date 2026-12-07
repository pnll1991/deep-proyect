"""Security and functional tests for serve/py_sandbox.py (including escape-vector verification)."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

from serve import py_sandbox


class PySandboxTests(unittest.TestCase):
    def test_math_and_last_expr_repl(self):
        out = py_sandbox.run_python_sandboxed("x = fractions.Fraction(1, 3) + fractions.Fraction(1, 6)\nx")
        self.assertEqual(out, "Fraction(1, 2)")

        out2 = py_sandbox.run_python_sandboxed("print('hi')\n2 ** 10")
        self.assertEqual(out2, "hi\n1024")

    def test_clean_env_no_home_or_secrets(self):
        os.environ["_TEST_SECRET_TOKEN_XYZ"] = "super_secret_123"
        try:
            out = py_sandbox.run_python_sandboxed(
                "import os\nprint('HOME' in os.environ, '_TEST_SECRET_TOKEN_XYZ' in os.environ, os.getcwd())"
            )
            self.assertIn("False False", out)
            if py_sandbox._probe_bwrap():
                self.assertIn("/tmp", out)
        finally:
            os.environ.pop("_TEST_SECRET_TOKEN_XYZ", None)

    def test_fail_closed_without_bwrap_unless_explicitly_allowed(self):
        with mock.patch.object(py_sandbox, "_probe_bwrap", return_value=False):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("DEEP_ALLOW_UNSAFE_NO_SANDBOX", None)
                out_blocked = py_sandbox.run_python_sandboxed("1 + 1")
                self.assertEqual(out_blocked, "ERROR: bubblewrap (bwrap) sandbox unavailable")

                os.environ["DEEP_ALLOW_UNSAFE_NO_SANDBOX"] = "0"
                out_blocked_zero = py_sandbox.run_python_sandboxed("1 + 1")
                self.assertEqual(out_blocked_zero, "ERROR: bubblewrap (bwrap) sandbox unavailable")

                os.environ["DEEP_ALLOW_UNSAFE_NO_SANDBOX"] = "1"
                out_opt_in = py_sandbox.run_python_sandboxed("1 + 1")
                self.assertEqual(out_opt_in, "2")

    def test_direct_fd_write_pipe_byte_cap(self):
        # Direct os.write(1/2, ...) bypasses StringIO redirection; pipe cap must kill the process group safely.
        out_fd1 = py_sandbox.run_python_sandboxed(
            "import os\nos.write(1, b'A' * (256 * 1024))",
            max_pipe_bytes=32 * 1024,
        )
        self.assertTrue(out_fd1.startswith("ERROR:"), out_fd1)
        self.assertIn("bytes limit", out_fd1)

        out_fd2 = py_sandbox.run_python_sandboxed(
            "import os\nos.write(2, b'B' * (256 * 1024))",
            max_pipe_bytes=32 * 1024,
        )
        self.assertTrue(out_fd2.startswith("ERROR:"), out_fd2)
        self.assertIn("bytes limit", out_fd2)

    def test_real_bwrap_execution_and_stdin_code_delivery(self):
        self.assertTrue(os.path.isfile("/usr/bin/bwrap"), "/usr/bin/bwrap must be installed")
        py_sandbox._BWRAP_OK = None
        self.assertTrue(py_sandbox._probe_bwrap(), "bwrap probe must succeed")
        marker = "SUPER_SECRET_STDIN_MARKER_98765"
        code = (
            "import os\n"
            f"_m = '{marker}'\n"
            "cmd = open('/proc/self/cmdline', 'rb').read().decode('utf-8', 'replace')\n"
            "print(_m not in cmd, '_SB_CODE' not in os.environ, 6 * 7)"
        )
        out = py_sandbox.run_python_sandboxed(code)
        self.assertEqual(out, "True True 42")

        # Verify virtualenv / non-/usr prefix mounting in _bwrap_cmd when prefixes live outside /usr
        with mock.patch.object(sys, "prefix", "/tmp"), mock.patch.object(sys, "base_prefix", "/usr"):
            cmd = py_sandbox._bwrap_cmd("/usr/bin/bwrap", {"PATH": "/usr/bin:/bin"})
            self.assertNotIn("_SB_CODE", cmd)

    def test_blocks_network_and_host_loopback(self):
        if not py_sandbox._probe_bwrap():
            self.skipTest("bwrap not available")
        code = (
            "import socket\n"
            "s = socket.socket()\n"
            "s.settimeout(1.0)\n"
            "s.connect(('127.0.0.1', 18000))\n"
            "print('CONNECTED')"
        )
        out = py_sandbox.run_python_sandboxed(code)
        self.assertNotIn("CONNECTED", out)
        self.assertIn("ERROR:", out)

    def test_blocks_passwd_and_home_under_bwrap(self):
        if not py_sandbox._probe_bwrap():
            self.skipTest("bwrap not available")
        out_passwd = py_sandbox.run_python_sandboxed("open('/etc/passwd').read()")
        self.assertIn("ERROR:", out_passwd)
        out_home = py_sandbox.run_python_sandboxed("import os; os.listdir('/home')")
        self.assertIn("ERROR:", out_home)

    def test_cpu_timeout_and_output_cap(self):
        out_to = py_sandbox.run_python_sandboxed("while True: pass", cpu_limit_s=1, wall_timeout_s=2.5)
        self.assertIn("ERROR:", out_to)

        out_cap = py_sandbox.run_python_sandboxed("print('A' * 10000)", max_output_chars=128)
        self.assertEqual(len(out_cap), 128)

    def test_memory_cap(self):
        out_mem = py_sandbox.run_python_sandboxed("x = bytearray(512 * 1024 * 1024)", mem_limit_mb=128)
        self.assertIn("ERROR:", out_mem)


if __name__ == "__main__":
    unittest.main()
