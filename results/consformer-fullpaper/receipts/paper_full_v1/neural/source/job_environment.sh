#!/usr/bin/env bash
# Sourced by each job before importing Python or starting any model process.
tau_source_bashrc() {
  # EAI's persistent user environment is mounted here; container HOME may
  # point to an unrelated image account with no .bashrc.
  local tau_bashrc="${1:-/mnt/home/.bashrc}"
  if [[ ! -r "$tau_bashrc" ]]; then
    echo "Required job .bashrc is missing or unreadable" >&2
    return 1
  fi
  # Shell startup files commonly reference variables absent in batch jobs.
  local tau_restore_errexit=0
  case "$-" in *e*) tau_restore_errexit=1 ;; esac
  set +eu
  # Match the established EAI launch scripts: initialize the interactive shell
  # file before enabling experiment errexit. Its last optional HOME-relative
  # helper may be absent in batch containers even after exports were loaded.
  source "$tau_bashrc" >/dev/null
  local tau_bashrc_status=$?
  export TAU_BASHRC_EXIT_STATUS="$tau_bashrc_status"
  if [[ "$tau_bashrc_status" != 0 ]]; then
    echo "Job .bashrc sourced with a nonzero status; runtime preflight will verify required facilities" >&2
  fi
  set +x
  export TAU_BASHRC_SOURCED=1
  export TAU_BASHRC_PATH="$tau_bashrc"
  if [[ "$tau_restore_errexit" == 1 ]]; then set -e; fi
  return 0
}
