#!/bin/sh
# Starts the server and prints the URL to open. Pass --open to have it launch the
# desktop browser as well.
here=$(cd "$(dirname "$0")" && pwd)
exec "$here/bin/mocap_server" --root "$here" "$@"
