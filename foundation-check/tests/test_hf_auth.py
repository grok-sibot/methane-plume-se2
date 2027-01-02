import io
import os
import sys
import unittest
from contextlib import redirect_stdout

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC)
from hf_auth import read_hf_token  # noqa: E402


class TokenTests(unittest.TestCase):
    def test_token_not_printed(self):
        os.environ["HF_TOKEN"] = "secret-token-value-do-not-print"
        buf = io.StringIO()
        with redirect_stdout(buf):
            tok = read_hf_token()
        self.assertEqual(tok, "secret-token-value-do-not-print")
        self.assertNotIn("secret-token-value-do-not-print", buf.getvalue())
        del os.environ["HF_TOKEN"]


if __name__ == "__main__":
    unittest.main()
