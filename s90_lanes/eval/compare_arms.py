"""Compare only actual routes; no stand-in predictions for absent weights."""
from pathlib import Path

from .dataset import DATA, read_rows
from .run import DECODER, MODEL_B, REPORTS, digest, evaluate, parser, protocol, publish

ROUTES = (("S88", "s88"), ("local S89", "local_s89"), ("S89-B", "external_b"),
          ("S90-integrated", "s90-integrated"), ("S90-engine", "s90-engine"))
LANES = DATA.parents[1]
ENGINE_WEIGHTS = (LANES / "argument/weights.json", LANES / "role_rank.json", LANES / "competition.json",
                  LANES / "segments.json")
ENGINE_INPUTS = (*ENGINE_WEIGHTS, LANES / "predicate/data/synthetic_dialogues.py")
CONSENSUS_MODELS = (LANES / "argument/state_path.json", LANES / "argument/subject_type.json",
                    LANES / "predicate/segments_aux.json")
TRANSFER_MODELS = (*CONSENSUS_MODELS, LANES / "argument/transfer57.json")
HISTORY_CONTROLS = (("S90-engine-consensus", "s90-engine-consensus", CONSENSUS_MODELS),
                    ("S90-engine-slots", "s90-engine-slots", TRANSFER_MODELS),
                    ("S90-engine-transfer", "s90-engine-transfer", TRANSFER_MODELS))
SCOPE_CONTROLS = (("S90-engine-contrast", "s90-engine-contrast", TRANSFER_MODELS),
                  ("S90-engine-modal", "s90-engine-modal", TRANSFER_MODELS))
GUARD_MODEL = LANES / "predicate/bio_guard.json"
RESEARCH_INPUTS = (LANES / "research/data/devset.jsonl",)


def _inventory(paths):
    # Never copy caller-supplied model paths or arbitrary files into the report.
    return {path.relative_to(LANES.parent).as_posix(): digest(path)
            for path in paths if path.is_file() and not path.is_symlink()}


def _measure(rows, label, predictor, *, inputs=(), **kwargs):
    """Bind known disk weights and runtime fitting data outside predictor timing."""
    before = _inventory(inputs)
    arm = evaluate(rows, label, predictor, **kwargs)
    # Missing files must keep the original NOT_RUN diagnosis.
    if arm["status"] == "RUN" and inputs:
        if len(before) != len(inputs) or before != _inventory(inputs):
            raise ValueError("missing or changed inference inputs")
        arm["inference_inputs_sha256"] = before
    return arm


def main():
    arguments = parser(compare=True)
    arguments.add_argument("--baselines", type=Path, metavar="NEW_DIRECTORY",
                           help="verify the four reviewed dev baselines and the separate link87 control")
    arguments.add_argument("--guard", action="store_true", help="also run the pinned BIO guard")
    arguments.add_argument("--transfer", action="store_true", help="compare consensus, slots and location transfer")
    arguments.add_argument("--scope", action="store_true", help="add contrast and modality to --transfer")
    args = arguments.parse_args()
    if args.baselines is not None:
        if args.split != "dev" or any((args.guard, args.transfer, args.scope, args.research,
                                       args.predictor is not None, args.model_file, args.predictions_dir, args.output)):
            arguments.error("--baselines requires the unmodified dev protocol and its own new directory")
        from . import baselines
        baselines.run(args.baselines)
        return
    if args.scope and not args.transfer:
        arguments.error("--scope requires --transfer for the matched control")
    if args.transfer and (args.predictor or args.model_file):
        arguments.error("--transfer requires the built-in engine and weight inventory")
    if args.guard and (args.predictor or args.model_file):
        arguments.error("--guard requires the built-in engine and weight inventory")
    rows = read_rows(args.split)
    arms = [dict(arm="S87", route="s87", predictor=DECODER, status="NOT_RUN", metrics={},
                 reason="No s87 route in s90_integrated.decoder; model files alone are not an adapter.")]
    for label, route in ROUTES:
        path = args.predictions_dir / f"{route}.jsonl" if args.predictions_dir else None
        inputs = (MODEL_B,) if route in {"external_b", "s90-integrated"} else ()
        models = []
        if route == "s90-engine":
            models = args.model_file
            if args.predictor:
                route = None
                label = args.predictor
            else:
                inputs = ENGINE_INPUTS
                models = models or ENGINE_WEIGHTS
        arms.append(_measure(rows, label, DECODER if route else args.predictor, route=route,
                             inputs=inputs, models=models, predictions=path))
    if args.guard:
        route = "s90-engine-guard"
        path = args.predictions_dir / f"{route}.jsonl" if args.predictions_dir else None
        arms.append(_measure(rows, "S90-engine-guard", DECODER, route=route,
                             inputs=(*ENGINE_INPUTS, GUARD_MODEL), models=(*ENGINE_WEIGHTS, GUARD_MODEL),
                             predictions=path))
    if args.transfer:
        controls = HISTORY_CONTROLS + (SCOPE_CONTROLS if args.scope else ())
        for label, route, extra in controls:
            path = args.predictions_dir / f"{route}.jsonl" if args.predictions_dir else None
            arms.append(_measure(rows, label, DECODER, route=route, inputs=(*ENGINE_INPUTS, *extra),
                                 models=(*ENGINE_WEIGHTS, *extra), predictions=path))
    if args.research:
        for variant in ("d", "e"):
            path = args.predictions_dir / f"research-{variant}.jsonl" if args.predictions_dir else None
            arms.append(_measure(rows, f"research-{variant}", f"s90_lanes.research.api:decode_{variant}",
                                 inputs=RESEARCH_INPUTS, predictions=path))
    publish(dict(protocol=protocol(args.split, rows), arms=arms), args.output or REPORTS / f"compare-{args.split}")


if __name__ == "__main__":
    main()
