#!/bin/bash
# Makes sure that the container was given the cards it is meant to use, then starts sagrada.
#
# The container runtime hands out cards by index, and indexes can change after a reboot or a driver update. Module ids
# do not. Without this check a container that Docker restarts on its own could end up on somebody else's card.
set -euo pipefail

wanted="${HABANA_VISIBLE_MODULES:-}"
if [[ -n "$wanted" ]] && command -v hl-smi >/dev/null; then
    present="$(hl-smi -Q module_id -f csv,noheader 2>/dev/null | tr -d '[:blank:]' | paste -sd, -)" || present=""
    if [[ -n "$present" ]]; then
        IFS=, read -ra modules <<<"${wanted// /}"
        for module in "${modules[@]}"; do
            if [[ ",$present," != *",$module,"* ]]; then
                echo "ERROR: this container should use module(s) $wanted but was given $present." >&2
                echo "The card numbering has probably changed. Run 'sagradactl up' on the host again." >&2
                exit 78
            fi
        done
    fi
fi
exec sagrada "$@"
