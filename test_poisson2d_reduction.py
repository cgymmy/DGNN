"""Regression tests for the test-moment normalization used by Poisson2D."""
import tempfile
import unittest

import torch

from src.equations import create_equation
from src.nn import ModelConfig, build_model
from src.run import build_parser, equation_kwargs
from src.training import DistributedContext, Trainer, TrainingConfig


class TestMomentReduction(unittest.TestCase):
    def test_sum_over_tests_mean_over_elements(self):
        equation = create_equation("poisson2d")
        moments = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        self.assertEqual(float(equation.reduce_weak_residual(moments)), 91 / 2)
        repeated = moments.repeat(1, 3)
        self.assertEqual(float(equation.reduce_weak_residual(repeated)), 91 / 2)
        padded = torch.cat((moments, torch.zeros_like(moments)))
        self.assertEqual(float(equation.reduce_weak_residual(padded)), 91 / 2)

    def test_full_objective_matches_reweighted_legacy_gradients(self):
        for degree in (0, 1, 2, 3, 5):
            with self.subTest(degree=degree):
                kwargs = dict(subdivisions_x=2, test_degree=degree,
                              interface_weight=2.5, boundary_weight=3.)
                current = create_equation("poisson2d", equation_weight=1.25, **kwargs)
                count = (degree + 1) * (degree + 2) // 2
                legacy = create_equation("poisson2d", equation_weight=1.25 * count,
                                         loss_reduction="mean", **kwargs)
                torch.manual_seed(1234)
                model = build_model(current, ModelConfig(hidden_size=5)).double()
                reports = [eq.prepare(torch.device("cpu"), torch.float64).loss(model)
                           for eq in (current, legacy)]
                new, old = reports
                torch.testing.assert_close(new.terms["equation"], count * old.terms["equation"])
                for term in ("boundary", "interface"):
                    torch.testing.assert_close(new.terms[term], old.terms[term], rtol=0, atol=0)
                torch.testing.assert_close(new.metrics, old.metrics, rtol=0, atol=0)
                torch.testing.assert_close(new.total, old.total, rtol=1e-12, atol=1e-12)
                gradients = [torch.autograd.grad(r.total, tuple(model.parameters())) for r in reports]
                torch.testing.assert_close(*gradients, rtol=1e-11, atol=1e-12)

    def test_cli_and_metadata(self):
        parser = build_parser()
        for name, default in (("poisson2d", "sum"), ("poisson2d_lshape", "sum"),
                              ("heat2d", "mean"), ("poisson1d", "sum"), ("burgers1d", "sum")):
            for mode in (None, "mean", "sum"):
                args = parser.parse_args(["--equation", name] +
                                         (["--loss-reduction", mode] if mode else []))
                eq = create_equation(name, **equation_kwargs(args))
                self.assertEqual(eq.metadata()["equation_config"]["loss_reduction"], mode or default)
        with self.assertRaisesRegex(ValueError, "loss_reduction"):
            create_equation("poisson2d", loss_reduction="unknown")

    def test_old_checkpoint_scores_use_legacy_mean(self):
        with tempfile.TemporaryDirectory() as root:
            eq = create_equation("poisson2d", subdivisions_x=1)
            trainer = Trainer(eq, build_model(eq, ModelConfig()), TrainingConfig(output_dir=root),
                              DistributedContext(torch.device("cpu")))
            if trainer.writer:
                trainer.writer.close()
            path = trainer.run_dir / "legacy.pt"
            state = trainer._checkpoint_payload()
            state["best"] = 0.012
            del state["equation"]["equation_config"]["loss_reduction"]
            torch.save(state, path)
            with self.assertWarnsRegex(UserWarning, "--loss-reduction mean"):
                trainer.load_checkpoint(path)
            self.assertEqual(trainer.best, float("inf"))
            eq.config.loss_reduction = "mean"
            trainer.load_checkpoint(path)
            self.assertEqual(trainer.best, state["best"])


if __name__ == "__main__":
    unittest.main()
