"""Command line entry point."""

from __future__ import annotations

import argparse

from qmsdt import __version__


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="qmsdt",
        description="Quantitative microstructure and stochastic dynamics terminal",
    )
    parser.add_argument("--version", action="version", version=f"qmsdt {__version__}")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="open the terminal (default)")
    _add_common(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8050)

    report = sub.add_parser("report", help="print a text brief for one symbol")
    _add_common(report)

    args = parser.parse_args(argv)
    command = args.command or "serve"
    if command == "report":
        _report(args)
        return
    _serve(args)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--source", choices=("auto", "yahoo", "synthetic"), default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--notional", type=float, default=1_000_000.0)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--urgency", type=float, default=1.5)


def _serve(args: argparse.Namespace) -> None:
    from qmsdt.dashboard.app import create_app

    app = create_app()
    url = f"http://{args.host}:{args.port}/?symbol={args.symbol}&source={args.source}&seed={args.seed}"
    print(f"QMSD terminal  {url}", flush=True)
    app.run(host=args.host, port=args.port, debug=False)


def _report(args: argparse.Namespace) -> None:
    from qmsdt.study import get_study
    from qmsdt.viewmodel import client_view

    study = get_study(args.symbol, source=args.source, seed=args.seed, verbose=True)
    view = client_view(
        study,
        notional=args.notional,
        alpha=args.alpha,
        horizon_days=args.horizon,
        urgency=args.urgency,
    )
    print(study.market.note)
    print()
    for label, value in view.metrics:
        print(f"{label:<16} {value}")
    print()
    for paragraph in view.paragraphs:
        print(paragraph)
        print()


if __name__ == "__main__":
    main()
