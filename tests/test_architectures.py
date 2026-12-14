"""Unit and contract tests for rhizo_architectures."""

import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestArchitectureContracts(unittest.TestCase):
    """Static and structural checks that run even without PyTorch installed."""

    def test_all_python_files_parse_cleanly(self):
        py_files = list((ROOT / "rhizo_architectures").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
        self.assertGreater(len(py_files), 8)
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_no_unused_hw_hw_oom_bmm(self):
        src = (ROOT / "rhizo_architectures/segmentation/dual_stream_root_net.py").read_text(encoding="utf-8")
        self.assertNotIn("attn_s2t = torch.bmm(q_s.transpose(1, 2), k_t)", src)

    def test_cross_modal_attention_not_scalar_softmax(self):
        src = (ROOT / "rhizo_architectures/fusion/rhizo_fusion_net.py").read_text(encoding="utf-8")
        self.assertNotIn("BatchNorm1d", src)
        self.assertIn("num_groups", src)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python environment")
class TestPyTorchForwardAndLosses(unittest.TestCase):
    """Full tensor shape, single-batch stability, and gradient checks."""

    def test_segmentation_models_forward_and_backward(self):
        import torch
        from rhizo_architectures import create_model

        x = torch.randn(1, 3, 128, 128)
        for name in ["rhizo_unet", "rhizo_attention_net", "dual_stream_root_net", "rhizo_hybrid_transformer"]:
            m = create_model(name).eval()
            y = m(x)
            self.assertEqual(tuple(y.shape), (1, 1, 128, 128), msg=name)
            loss = y.mean()
            loss.backward()

    def test_graph_former_and_fusion_batch_one(self):
        import torch
        from rhizo_architectures import RhizoGraphFormer, RhizoFusionNet, RootGNNEncoder

        x_nodes = torch.randn(6, 8)
        edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 4, 4, 5], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4]])
        edge_attr = torch.randn(10, 4)

        gf = RhizoGraphFormer()
        emb = gf(x_nodes, edge_index, edge_attr)
        self.assertEqual(tuple(emb.shape), (1, 128))

        gnn = RootGNNEncoder()
        emb2 = gnn(torch.randn(1, 8), torch.zeros((2, 0), dtype=torch.long))
        self.assertEqual(tuple(emb2.shape), (1, 128))

        fusion = RhizoFusionNet()
        fusion.train()
        out = fusion(torch.randn(1, 17), torch.tensor([999]), torch.tensor([999]), emb)
        self.assertEqual(tuple(out.shape), (1, 5))

    def test_losses_nonzero_gradients(self):
        import torch
        from rhizo_architectures import TopologyAwareLoss

        pred = torch.randn(2, 1, 64, 64, requires_grad=True)
        target = (torch.rand(2, 1, 64, 64) > 0.9).float()
        crit = TopologyAwareLoss()
        loss = crit(pred, target)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
