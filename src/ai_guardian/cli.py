"""Command line interface: ``ai-guardian <command> --help``."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path


def _add_data_options(parser: argparse.ArgumentParser, sessions: int, seed: int) -> None:
    parser.add_argument("--data", help="folder of recorded sessions (default: synthetic data)")
    parser.add_argument("--sessions", type=int, default=sessions, help="synthetic sessions")
    parser.add_argument("--steps", type=int, default=120, help="steps per synthetic session")
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    _add_vision_options(parser)


def _add_vision_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--yolo", help="YOLO weights for real video, e.g. yolov8n.pt")
    parser.add_argument("--faces", action="store_true", help="run the face model on real video")


def _vision(args):
    from .vision import FaceAnalyser, ObjectDetector

    return (ObjectDetector(args.yolo) if args.yolo else None), (
        FaceAnalyser() if args.faces else None
    )


def _load(args):
    if args.data:
        from .sessions import load_dataset

        return load_dataset(args.data, *_vision(args))
    from .synthetic import synthetic_dataset

    return synthetic_dataset(args.sessions, args.steps, args.seed, args.jobs)


def cmd_synth(args) -> None:
    import numpy as np

    from .sessions import save_session
    from .synthetic import generate_observations

    for seed in np.random.SeedSequence(args.seed).generate_state(args.sessions):
        observations, labels = generate_observations(int(seed), args.steps)
        name = f"synthetic-{seed}"
        save_session(
            Path(args.out) / name, observations, labels, {"session_id": name, "source": "synthetic"}
        )
    print(f"wrote {args.sessions} synthetic sessions to {args.out}")


def cmd_train(args) -> None:
    import numpy as np

    from .fusion.scorers import AggregateBaseline
    from .fusion.windows import feature_windows

    sessions = _load(args)
    out = Path(args.out or ("models/baseline.joblib" if args.model == "baseline" else "models/cnn_lstm.keras"))
    if out.suffix != (".joblib" if args.model == "baseline" else ".keras"):
        raise ValueError("--out must end in .joblib (baseline) or .keras (cnn_lstm)")
    begin = time.perf_counter()
    if args.model == "baseline":
        columns = None
        if args.no_detectors:
            from .pipeline import DETECTOR_FEATURES, FEATURES

            columns = [i for i, name in enumerate(FEATURES) if name not in DETECTOR_FEATURES]
        windows = np.concatenate([feature_windows(s.features) for s in sessions])
        labels = np.concatenate([s.labels for s in sessions])
        scorer = AggregateBaseline(args.seed, columns).fit(windows, labels)
    else:
        from .fusion.model import CnnLstmScorer

        if len(sessions) < 2:
            raise ValueError("the CNN-LSTM needs at least two sessions (one is held out)")
        held_out = max(1, len(sessions) // 5)
        scorer, _ = CnnLstmScorer.fit(
            sessions[held_out:], sessions[:held_out], epochs=args.epochs, seed=args.seed
        )
    scorer.save(out)
    print(f"trained {scorer.name} on {len(sessions)} sessions in "
          f"{time.perf_counter() - begin:.1f} s -> {out}")


def cmd_evaluate(args) -> None:
    from .evaluation import evaluate, report_markdown
    from .fusion.scorers import load_scorer

    scorers = {m: load_scorer(None if m == "rules" else m) for m in args.models}
    sessions = _load(args)
    source = args.data or f"synthetic, {args.sessions} sessions x {args.steps} steps, seed {args.seed}"
    print(f"Test data: {source}\n")
    reports = {}
    for name, scorer in scorers.items():
        reports[name] = evaluate(scorer, sessions, args.thresholds)
        print(report_markdown(name, reports[name]))
    if args.json:
        Path(args.json).write_text(json.dumps({"data": source, "reports": reports}, indent=2))


def cmd_benchmark(args) -> None:
    from .benchmark import benchmark_markdown, run_benchmark

    for shift in args.max_shift:
        print(f"Displacements up to {shift} px, {args.pairs} pairs, seed {args.seed}\n")
        print(benchmark_markdown(run_benchmark(args.pairs, args.seed, shift)))


def cmd_demo(args) -> None:
    from .demo import read_source, refuse_input_as_output, run_demo
    from .fusion.risk import RiskConfig
    from .fusion.scorers import load_scorer

    refuse_input_as_output(args.annotated, args.source, args.audio)
    name, observations = read_source(args.source, args.audio, args.seed)
    result = run_demo(
        name, observations, load_scorer(args.model), RiskConfig(threshold=args.threshold),
        *_vision(args), annotated=args.annotated,
    )
    print(json.dumps(result, indent=2))


def cmd_serve(args) -> None:
    from .server import create_app

    app = create_app()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: serving beyond this machine; put HTTPS in front (browsers also need "
              "it for camera access)", file=sys.stderr)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


def cmd_token(args) -> None:
    from .server.store import Store

    token = Store(args.db).new_proctor_token()
    # In full: the default path means another database in every folder.
    print(f"database: {Path(args.db).resolve()}")
    print(f"proctor token (shown only once): {token}")


def cmd_add_student(args) -> None:
    from .server.app import EMAIL, STUDENT_ID
    from .server.store import Store

    if not STUDENT_ID.fullmatch(args.id) or not EMAIL.fullmatch(args.email):
        raise ValueError("invalid student id or email")
    if not args.name.strip() or len(args.name) > 80 or not args.name.isprintable():
        raise ValueError("the name must be 1 to 80 printable characters")
    code = Store(args.db).add_student(args.id, args.name, args.email)
    print(f"access code for {args.id}: {code}")


def cmd_purge(args) -> None:
    from .server.store import Store

    if not args.days >= 0:  # a negative age would match every session, and NaN none
        raise ValueError("--days must be 0 or more")
    print(f"deleted {Store(args.db).purge(args.days)} sessions older than {args.days:g} days")


def cmd_agent(args) -> None:
    from .agent import run_agent

    # Not an option of the command: it would stay in the shell history.
    token = os.environ.get("AI_GUARDIAN_SESSION_TOKEN") or getpass.getpass(
        "Token from the exam page (nothing appears while you paste): "
    )
    # Pasting can add spaces and control characters: old Windows consoles send \x16 for Ctrl+V.
    token = "".join(c for c in token if c.isprintable()).strip()
    if not token:
        raise ValueError("no token was pasted; in an old Windows console, paste with a right click")
    run_agent(args.server, args.session, token, args.blocklist)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-guardian", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    database = os.environ.get("AI_GUARDIAN_DB", "instance/guardian.db")

    p = commands.add_parser("synth", help="write synthetic sessions to disk")
    p.add_argument("--out", required=True)
    p.add_argument("--sessions", type=int, default=4)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=cmd_synth)

    p = commands.add_parser("train", help="train the baseline or the CNN-LSTM")
    p.add_argument("--model", choices=("baseline", "cnn_lstm"), default="baseline")
    p.add_argument("--out")
    p.add_argument("--epochs", type=int, default=15, help="CNN-LSTM only")
    p.add_argument("--no-detectors", action="store_true",
                   help="baseline only: drop the YOLO/face columns (ablation)")
    _add_data_options(p, sessions=60, seed=0)
    p.set_defaults(run=cmd_train)

    p = commands.add_parser("evaluate", help="metrics on held-out sessions, gated vs ungated")
    p.add_argument("models", nargs="*", default=["rules"], help="'rules' and/or model files")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8])
    p.add_argument("--json", help="also write the full report as JSON")
    _add_data_options(p, sessions=30, seed=1000)
    p.set_defaults(run=cmd_evaluate)

    p = commands.add_parser("benchmark", help="KRCDS vs full-search SAD")
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-shift", type=int, nargs="+", default=[7, 15])
    p.set_defaults(run=cmd_benchmark)

    p = commands.add_parser("demo", help="analyse a video, a session folder or synthetic data")
    p.add_argument("source", nargs="?", help="video file or session folder (default: synthetic)")
    p.add_argument("--audio", help="WAV file that belongs to the video")
    p.add_argument("--model", help=".joblib or .keras file (default: rules)")
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--annotated", help="write an annotated MP4 here")
    p.add_argument("--seed", type=int, default=0)
    _add_vision_options(p)
    p.set_defaults(run=cmd_demo)

    p = commands.add_parser("token", help="make the proctor token; an earlier one stops working")
    p.add_argument("--db", default=database)
    p.set_defaults(run=cmd_token)

    p = commands.add_parser("serve", help="run the web app (needs a token; see README for settings)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.set_defaults(run=cmd_serve)

    p = commands.add_parser("add-student", help="add a student and print the access code")
    p.add_argument("id")
    p.add_argument("name")
    p.add_argument("email")
    p.add_argument("--db", default=database)
    p.set_defaults(run=cmd_add_student)

    p = commands.add_parser("purge", help="delete old sessions now")
    p.add_argument("--days", type=float, required=True)
    p.add_argument("--db", default=database)
    p.set_defaults(run=cmd_purge)

    p = commands.add_parser("agent", help="desktop app monitor for a running session; asks for its token")
    p.add_argument("--server", default="http://127.0.0.1:5000")
    p.add_argument("--session", required=True, help="session id")
    p.add_argument("--blocklist", help="YAML blocklist (default: packaged one)")
    p.set_defaults(run=cmd_agent)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):  # Ctrl+C, or Ctrl+D when asked for the token
        return 130
    return 0
