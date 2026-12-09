import os
import unittest
from unittest import mock

from mac.config import load


class RecipeConfigTests(unittest.TestCase):
    def test_defaults_pin_native_serve_engine(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            s = load()
        self.assertEqual(s.tensorfold_branch, "feat/moss-image-metal-serve")
        self.assertEqual(len(s.tensorfold_sha), 40)
        self.assertIn(s.checkpoint, ("base", "sft"))
        cmd = s.serve_command()
        self.assertIn("serve", cmd)
        self.assertIn("--port", cmd)
        self.assertIn("--name", cmd)
        self.assertEqual(s.serve_env()["TF_LORA_CACHE_MIB"], str(s.lora_cache_mib))
        self.assertEqual(s.serve_env()["TF_MOSS_OFFLOAD_ENCODER"], "1")
        self.assertEqual(s.serve_env()["TF_MOSS_IDLE_UNLOAD_S"], "300")

    def test_env_overrides_checkpoint_and_lora_dir(self) -> None:
        env = {"CHECKPOINT": "base", "PORT": "9900", "LORA_DIR": "/tmp/loras", "LORA_CACHE_MIB": "2048", "OFFLOAD_ENCODER": "0", "IDLE_UNLOAD_S": "0"}
        with mock.patch.dict(os.environ, env, clear=True):
            s = load()
        self.assertEqual(s.checkpoint, "base")
        self.assertEqual(s.resolved_served_name, "moss-image-base")
        self.assertEqual(s.port, 9900)
        self.assertEqual(s.serve_env(), {"TF_LORA_CACHE_MIB": "2048", "TF_LORA_DIR": "/tmp/loras"})


if __name__ == "__main__":
    unittest.main()
