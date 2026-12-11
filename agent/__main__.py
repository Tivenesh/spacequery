"""CLI:  python -m agent ask <scene> "question"   |   python -m agent tool <scene> <tool> '{"json":"args"}'"""
import json, sys


def main(argv):
    if len(argv) >= 3 and argv[0] == "ask":
        from .loop import answer
        print(json.dumps(answer(argv[1], " ".join(argv[2:])), indent=2))
    elif len(argv) >= 3 and argv[0] == "tool":
        from .loop import get_tools
        print(json.dumps(getattr(get_tools(argv[1]), argv[2])(**json.loads(argv[3] if len(argv) > 3 else "{}")), indent=2))
    else:
        print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
