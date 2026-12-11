#!/usr/bin/env bash
# Shared shell helpers for GateCraft's run.sh / install.sh.
# Sourced (not executed): provides color-aware, leveled logging.

if [[ -t 1 ]]; then
    BOLD=$(tput bold 2>/dev/null || echo)
    RED=$(tput setaf 1 2>/dev/null || echo)
    GREEN=$(tput setaf 2 2>/dev/null || echo)
    YELLOW=$(tput setaf 3 2>/dev/null || echo)
    BLUE=$(tput setaf 4 2>/dev/null || echo)
    RESET=$(tput sgr0 2>/dev/null || echo)
else
    BOLD="" RED="" GREEN="" YELLOW="" BLUE="" RESET=""
fi

log_info()    { echo "${BLUE}${BOLD}[gatecraft]${RESET} $*"; }
log_success() { echo "${GREEN}${BOLD}[gatecraft]${RESET} $*"; }
log_warning() { echo "${YELLOW}${BOLD}[gatecraft]${RESET} $*" >&2; }
log_error()   { echo "${RED}${BOLD}[gatecraft]${RESET} $*" >&2; exit 1; }
