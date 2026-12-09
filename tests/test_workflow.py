"""Exercise real feature extraction, CLIP scoring, search, retraining and resume on CPU."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from safetensors.torch import save_file
from transformers import CLIPConfig, CLIPModel

from cmo_merging.__main__ import main
from cmo_merging.datasets import TASKS
from cmo_merging.model import build_model


class WorkflowTest(unittest.TestCase):
    def test_two_task_run_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.manual_seed(5)
            hidden = 8
            encoder = dict(hidden_size=hidden, intermediate_size=16,
                           num_hidden_layers=1, num_attention_heads=2)
            config = CLIPConfig(text_config={**encoder, "vocab_size": 16},
                                vision_config={**encoder, "image_size": 224, "patch_size": 32},
                                projection_dim=4)
            CLIPModel(config).save_pretrained(root / "clip")
            for task in ("cars", "fer2013"):
                folder, classes = TASKS[task]
                images = root / "images" / folder / "test" / "class0"
                images.mkdir(parents=True)
                Image.new("RGB", (32, 32), (10, 20, 30)).save(images / "a.png")
                adapter = root / "adapters" / task
                adapter.mkdir(parents=True)
                (adapter / "adapter_config.json").write_text('{"r":2,"lora_alpha":4}')
                layer = "base_model.model.vision_model.encoder.layers.0.self_attn.q_proj"
                save_file({layer + ".lora_A.weight": torch.randn(2, hidden),
                           layer + ".lora_B.weight": torch.randn(hidden, 2)},
                          adapter / "adapter_model.safetensors")
                torch.save(torch.nn.Linear(hidden, classes).state_dict(), adapter / "classifier.pt")

            run_dir = root / "run"
            args = ["cmo_merging", "continual", "--dataset-pool", "cars,fer2013",
                    "--run-dir", str(run_dir), "--base-model", str(root / "clip"),
                    "--base-model-dir", str(root / "clip"), "--image-root", str(root / "images"),
                    "--adapters-dir", str(root / "adapters"), "--population", "16",
                    "--initial-exact", "15", "--exact-per-gen", "1", "--ea-seed", "3",
                    "--generations", "2", "--epochs", "1", "--device", "cpu"]
            step = run_dir / "t00_cars_fer2013"
            with patch.object(sys, "argv", args):
                main()
                result = json.loads((step / "moead_results.json").read_text())
                self.assertEqual(result["ea_seed"], 3)
                self.assertEqual(result["surrogate"]["exact_evaluations"], 16)
                self.assertGreater(result["surrogate"]["surrogate_prescreen_predictions"], 0)
                self.assertTrue(result["final_pareto_front"]["all_values_exactly_verified"])
                self.assertEqual(np.load(step / "initial_solutions.npy").shape, (15, 2))
                snapshot = step / "centralized.pt"
                build_model(num_solutions=15).load_state_dict(torch.load(snapshot, weights_only=True))
                saved = snapshot.stat().st_mtime_ns
                main()
                self.assertEqual(snapshot.stat().st_mtime_ns, saved)


if __name__ == "__main__":
    unittest.main()
