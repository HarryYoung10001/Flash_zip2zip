"""Run one prompt with the first study's checkpoint or a specified inference policy."""
import argparse
import json
from pathlib import Path

from .alternatives import Options
from .data import math_prompt
from .evaluation import PHI, generate, load
from .run import Policy, verify_selection


def transfer_policy(name, task):
    """Frozen choices for the second study. General prompts retain R2."""
    if task == "math":
        return Options(stop_math=True, phi_weight=.35 if name == "routed" else 0.)
    if task == "code":
        return Options(code_prefix=True)
    return Options()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/quality"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--policy", choices=("candidate", "R0", "R1", "R2", "R3", "single", "routed"), default="candidate")
    parser.add_argument("--task", choices=("general", "math", "code", "complete"), default="general",
                        help="Math adds an answer instruction. Complete expects a Python stub ending in a newline.")
    parser.add_argument("--math-two-shot", action="store_true",
                        help="Use the two-example GSM8K diagnostic on a raw math question")
    parser.add_argument("--final-line", action="store_true",
                        help="Also stop at a complete numeric 'Final answer' line in interactive math mode")
    parser.add_argument("--fix-loop-case", action="store_true",
                        help="Correct unbound reads of a Python loop index with flipped case")
    parser.add_argument("--completion-bonus", choices=("medium", "bonus"),
                        help="Experimental +1 or +1.5 dynamic logits for R2 Python completion")
    parser.add_argument("prompt")
    args = parser.parse_args()
    options = Options()
    if args.math_two_shot and args.task in ("code", "complete"):
        parser.error("Math examples cannot be combined with code mode")
    if args.fix_loop_case and args.task != "code":
        parser.error("--fix-loop-case requires --task code")
    if args.task == "complete" and not args.prompt.endswith("\n"):
        parser.error("Pass the Python stub with its final newline")
    if args.completion_bonus and (args.task != "complete" or args.policy != "R2"):
        parser.error("--completion-bonus requires --policy R2 --task complete")
    task = "math" if args.math_two_shot else args.task
    if args.final_line and (task != "math" or args.policy not in ("single", "routed")):
        parser.error("--final-line requires single or routed math mode")
    if args.policy in ("single", "routed"):
        options = transfer_policy(args.policy, task)
        policy = Policy("R2")
    elif args.policy in ("R0", "R1", "R2"):
        policy = Policy(args.policy)
    else:
        selection = json.loads((args.output / "selection.json").read_text())
        verify_selection(args.output, selection)
        policy = Policy(**selection["ce" if args.policy == "R3" else "candidate"])
    checkpoint = policy.weights(args.output)[1] if policy.epoch else None
    arm = policy.mode or policy.arm
    model, tok, cfg = load(arm, args.device, checkpoint)
    if args.completion_bonus:
        from .continuation import ARMS
        options = ARMS[args.completion_bonus]
    options.configure(model, PHI)
    sample = dict(id="interactive", task=task, prompt=math_prompt(args.prompt) if task == "math" else args.prompt)
    if task == "complete":
        from .continuation import prefill
        sample.update(template=False, prompt=prefill(tok, args.prompt))
    if args.math_two_shot:
        from .prompt_control import add_examples
        add_examples(tok, [sample])
    result = generate(model, tok, cfg, [sample], arm, args.budget,
                      args.output / "gate/model.json" if arm == "C2" else None, policy.threshold,
                      options=options, final_line=args.final_line)
    text = result[0]["text"]
    if task == "complete":
        from .continuation import complete
        text = complete(tok, args.prompt, result[0], args.budget)
    if args.fix_loop_case:
        from .loop_case import repair
        text = repair(text)
    print(text)


if __name__ == "__main__":
    main()
