"""An ordered snapshot of reviewed sources, usable as a standalone FX rewrite."""
import ast
import json
import textwrap

from graph_rsi.tools.graph.review import review

_MARKER = "# graph-rsi-chain-v1\n"


def pack(chain: list[str]) -> bytes:
    if not chain or not all(isinstance(s, str) for s in chain):
        raise ValueError("Expected a nonempty Pass chain")
    for text in chain:
        if text.startswith(_MARKER):
            raise ValueError("Submit a single layer, not a packed chain")
        review(text.encode())
    if len(chain) == 1:
        return chain[0].encode()
    # Keep each layer's imports/helpers local. The workers audit and execute
    # the original bytes individually, including idempotence for every layer.
    lines = [_MARKER + repr(json.dumps(chain, ensure_ascii=True)), "def rewrite(gm):"]
    for i, text in enumerate(chain):
        body = ast.unparse(ast.parse(text.removeprefix("\ufeff")))
        lines.extend([f"    def _stage_{i}(_graph_arg):", textwrap.indent(body, "        "),
                      "        rewrite(_graph_arg)", f"    _stage_{i}(gm)"])
    raw = ("\n".join(lines) + "\n").encode()
    if len(raw) > 256 * 1024:
        raise ValueError("Combined Pass exceeds 256 KiB")
    compile(raw, "<packed>", "exec", dont_inherit=True)
    return raw


def unpack(raw: bytes) -> list[bytes]:
    if not raw.startswith(_MARKER.encode()):
        review(raw)
        return [raw]
    if len(raw) > 256 * 1024:
        raise ValueError("Combined Pass exceeds 256 KiB")
    doc = ast.get_docstring(ast.parse(raw), clean=False)
    parts = json.loads(doc or "null")
    if not isinstance(parts, list) or pack(parts) != raw:
        raise ValueError("Pass chain mismatch")
    return [text.encode() for text in parts]
