"""Tool schemas, stdio transport for isolated roles."""
import json
import sys


def tool(name, description, props, required=()):
    return dict(name=name, description=description, inputSchema=dict(
        type="object", properties=props, required=list(required), additionalProperties=False))


STR = {"type": "string"}
CONTEXT = {"context_id": STR}


def serve(tools):
    for line in sys.stdin.buffer:
        msg = None
        try:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            result = tools.dispatch(msg["method"], msg.get("params", {}))
            response = {"result": result}
        except KeyError:
            response = dict(error=dict(code=-32601, message="Method not found"))
        except (ValueError, TypeError, AttributeError):
            response = dict(error=dict(code=-32600, message="Invalid request"))
        response.update(jsonrpc="2.0", id=msg.get("id") if isinstance(msg, dict) else None)
        sys.stdout.buffer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
