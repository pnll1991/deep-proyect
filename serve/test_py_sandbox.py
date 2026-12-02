"""Security and functional tests for serve/py_sandbox.py (including escape-vector verification)."""
from __future__ import annotations

import os
import unittest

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

    def test_blocks_network_and_host_loopback(self):
        if not (py_sandbox._probe_bwrap() or py_sandbox._probe_unshare()):
            self.skipTest("no Linux network namespace isolation available")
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
