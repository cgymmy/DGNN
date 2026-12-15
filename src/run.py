"""Unified DGNN training entrypoint.

Single GPU::

    python3 -m src.run --equation poisson1d

DistributedDataParallel::

    torchrun --standalone --nproc_per_node=4 -m src.run --equation poisson1d
"""

from __future__ import annotations

import argparse
import sys

import torch

from .equations import available_equations, create_equation
from .nn import ModelConfig, build_model
from .training import DistributedContext, Trainer, TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Equation-independent DGNN trainer")
    parser.add_argument("--equation", choices=available_equations(), default="poisson1d")
    parser.add_argument("--list-equations", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")

    equation = parser.add_argument_group("equation discretization")
    equation.add_argument("--n-elements", type=int, default=None)
    equation.add_argument("--quadrature-points", type=int, default=None)
    equation.add_argument("--test-degree", type=int, default=None)
    equation.add_argument(
        "--test-basis",
        choices=("monomial", "legendre", "legendre_orthonormal"),
        default=None,
        help="weak test basis (orthonormal variant is Poisson1D-only)",
    )
    equation.add_argument(
        "--loss-reduction",
        choices=("sum", "mean"),
        default=None,
        help=("2D: reduce squared test moments within each element, then average "
              "over elements and any time samples. Poisson2D defaults to sum "
              "(legacy: mean), Heat2D to mean. 1D defaults to global sum."),
    )
    equation.add_argument(
        "--interface-condition",
        choices=("state", "state_flux", "state_gradient"),
        default=None,
        help="interface penalty for the selected equation",
    )
    equation.add_argument(
        "--periodic-condition",
        choices=("state", "state_flux", "state_derivative"),
        default=None,
        help="1+1D periodic boundary penalty",
    )
    equation.add_argument("--time-points", type=int, default=None, help="1+1D equations only")
    equation.add_argument("--subdivisions-x", type=int, default=None, help="2D structured mesh only")
    equation.add_argument("--subdivisions-y", type=int, default=None, help="2D structured mesh only")

    model = parser.add_argument_group("model")
    model.add_argument("--hidden-size", type=int, default=20)
    model.add_argument("--num-layers", type=int, default=2)
    model.add_argument("--activation", choices=("tanh", "sigmoid", "gelu", "relu", "elu"), default="tanh")
    model.add_argument(
        "--initialization",
        choices=("legacy_normal", "xavier_zero_bias"),
        default="legacy_normal",
    )

    training = parser.add_argument_group("training")
    training.add_argument(
        "--cuda-graph", action="store_true",
        help="replay the fixed-mesh loss and backward on a single CUDA device",
    )
    training.add_argument("--adam-steps", type=int, default=10_000)
    training.add_argument("--adam-lr", type=float, default=1e-4)
    training.add_argument("--lbfgs-steps", type=int, default=0)
    training.add_argument(
        "--optimizer-order",
        choices=("lbfgs-adam", "adam-lbfgs"),
        default="lbfgs-adam",
    )
    training.add_argument("--log-every", type=int, default=100)
    training.add_argument("--checkpoint-every", type=int, default=1_000)
    training.add_argument("--threshold", type=float, default=None)
    training.add_argument("--convergence-metric", default="loss/total")
    training.add_argument("--output-dir", default="outputs")
    training.add_argument("--run-name", default=None)
    training.add_argument("--resume", default=None)
    training.add_argument("--seed", type=int, default=1234)
    training.add_argument("--smoke-test", action="store_true", help="run two Adam steps with a tiny configuration")
    return parser


def equation_kwargs(args) -> dict:
    if args.equation in {"poisson2d", "poisson2d_lshape", "poisson2d_star", "poisson2d_star_constant", "heat2d"}:
        values = {
            "subdivisions_x": args.subdivisions_x,
            "subdivisions_y": args.subdivisions_y,
            "volume_quadrature_order": args.quadrature_points,
            "test_degree": args.test_degree,
            "loss_reduction": args.loss_reduction,
        }
    else:
        values = {
            "n_elements": args.n_elements,
            "quadrature_points": args.quadrature_points,
            "test_degree": args.test_degree,
        }
    if args.equation == "burgers1d":
        values["time_points"] = args.time_points
        values["loss_reduction"] = args.loss_reduction
        values["test_basis"] = args.test_basis
        values["interface_condition"] = args.interface_condition
        values["periodic_condition"] = args.periodic_condition
    elif args.equation == "poisson1d":
        values["loss_reduction"] = args.loss_reduction
        values["test_basis"] = args.test_basis
        values["interface_condition"] = args.interface_condition
    elif args.equation in {"poisson2d", "poisson2d_lshape", "poisson2d_star", "poisson2d_star_constant", "heat2d"}:
        values["interface_condition"] = args.interface_condition
        if args.equation == "heat2d":
            values["time_points"] = args.time_points
    return {key: value for key, value in values.items() if value is not None}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_equations:
        print("\n".join(available_equations()))
        return 0
    if args.smoke_test:
        args.adam_steps = 2
        args.log_every = 1
        args.checkpoint_every = 2
        args.n_elements = args.n_elements or 3
        args.quadrature_points = args.quadrature_points or 4
        args.test_degree = args.test_degree if args.test_degree is not None else 2
        if args.equation == "burgers1d":
            args.time_points = args.time_points or 5
        elif args.equation in {"poisson2d", "poisson2d_lshape", "poisson2d_star", "poisson2d_star_constant", "heat2d"}:
            args.subdivisions_x = args.subdivisions_x or 2
            args.subdivisions_y = args.subdivisions_y or 2
            if args.equation == "heat2d":
                args.time_points = args.time_points or 3

    context = DistributedContext.from_environment(args.device)
    try:
        torch.manual_seed(args.seed)
        equation = create_equation(args.equation, **equation_kwargs(args))
        model = build_model(
            equation,
            ModelConfig(
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                activation=args.activation,
                initialization=args.initialization,
            ),
        )
        config = TrainingConfig(
            adam_steps=args.adam_steps,
            adam_lr=args.adam_lr,
            lbfgs_steps=args.lbfgs_steps,
            optimizer_order=args.optimizer_order,
            log_every=args.log_every,
            checkpoint_every=args.checkpoint_every,
            convergence_threshold=args.threshold,
            convergence_metric=args.convergence_metric,
            output_dir=args.output_dir,
            run_name=args.run_name,
            seed=args.seed,
            dtype=args.dtype,
            cuda_graph=args.cuda_graph,
        )
        if context.is_main:
            print(
                f"equation={equation.name} device={context.device} world_size={context.world_size} "
                f"distributed_strategy={equation.distributed_strategy}",
                flush=True,
            )
            if context.distributed and equation.distributed_strategy == "replicated":
                print(
                    "warning: DDP is numerically correct, but this deterministic DG residual is "
                    "replicated on every rank; it does not yet provide near-linear speedup.",
                    flush=True,
                )
        trainer = Trainer(equation, model, config, context)
        if args.resume:
            trainer.load_checkpoint(args.resume)
        report = trainer.fit()
        if context.is_main:
            print("final", report.scalars(), flush=True)
        return 0
    finally:
        context.close()


if __name__ == "__main__":
    sys.exit(main())
