r"""`triggernet` -- the front door.

    triggernet                  # this listing
    triggernet train --help     # the trainer's own flags
"""
import importlib
import sys

COMMANDS = {
    "train": ("triggernet.train",
              "train the triggering kernel and score it against the baselines"),
    "demo": ("triggernet.demo",
             "render one real forecast beside what actually happened"),
    "export": ("triggernet.export",
               "write a saved run's forecast maps for figures and animations"),
    "render": ("triggernet.render",
               "animate exported maps (needs the viz extra: uv run --extra viz)"),
}


def usage():
    """Prints the command listing.

    Returns:
        0, so `main` can return it as the exit status.
    """
    print("triggernet -- a learned spatiotemporal triggering kernel\n")
    print("usage: triggernet <command> [args...]"
          "  (each command has its own --help)\n")
    for name, (_, summary) in COMMANDS.items():
        print(f"  {name:<7} {summary}")
    print("\nThe model predicts a CORRECTION to smoothed seismicity, not a map.")
    print("Its correction starts at exactly zero, so an untrained network")
    print("reproduces the long-term map and training can only move away from a")
    print("forecast already worth +0.48 nats per earthquake over uniform.")
    print("\nThe loss is the evaluation metric: the negative log-likelihood of")
    print("the earthquakes that occurred. The bar is the regime-switched blend.")
    return 0


def main():
    """Dispatches to one command's `main()`.

    Returns:
        The command's exit status: 0 on success, 2 for an unknown command.
    """
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help", "help"):
        return usage()
    name = argv[0]
    if name not in COMMANDS:
        print(f"triggernet: unknown command {name!r}", file=sys.stderr)
        return 2
    sys.argv = [f"triggernet {name}"] + argv[1:]
    return importlib.import_module(COMMANDS[name][0]).main() or 0


if __name__ == "__main__":
    sys.exit(main())
