import json
import sys
from forge import Session

session = Session("blue")
for line in sys.stdin:
    try:
        msg = json.loads(line)
        if not isinstance(msg, dict):
            raise TypeError
        response = session.handle(msg)
    except (ValueError, TypeError):
        response = dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="Invalid input"))
    if response is not None:
        print(json.dumps(response), flush=True)
