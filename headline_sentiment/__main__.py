import argparse

from .server import build_server


def main() -> None:
    parser = argparse.ArgumentParser(prog="mcp-headline-sentiment",
                                     description="Headline sentiment MCP server (FinBERT on ONNX Runtime), over stdio.")
    parser.parse_args()
    build_server().run()


if __name__ == "__main__":
    main()
