#!/bin/bash
# Keep existing campaign commands working after the monitor moved to scripts/.
exec bash "$(dirname "$0")/../../scripts/status.sh" "$@"
