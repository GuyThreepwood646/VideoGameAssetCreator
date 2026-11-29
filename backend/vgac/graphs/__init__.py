"""ComfyUI API-format graph builders, one module per engine.

Each builder is a pure function returning the dict POSTed to /prompt. The default form of each
graph is written to workflows/*.json; backend/tests/test_graphs.py checks that those files match the builders.
"""

BS = chr(92)  # backslash: ComfyUI model names on this machine use Windows subfolders
