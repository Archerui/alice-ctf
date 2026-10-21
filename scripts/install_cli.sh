#!/usr/bin/env bash
# Install a user command backed by this checkout's shared Python environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/install_cli.sh [--bin-dir PATH] [--python PYTHON]

Reuse this project's .venv, or create it with Python 3.13 or newer, then
install the project and link ai-ctfer into PATH (default: ~/.local/bin).
--python selects the interpreter used only when creating a new environment.
This script does not change shell configuration or require sudo.
EOF
}

bin_dir="${HOME}/.local/bin"
python_command=""
while (( $# )); do
    case "$1" in
        --bin-dir|--python)
            if (( $# < 2 )) || [[ -z "$2" ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            if [[ "$1" == --bin-dir ]]; then
                bin_dir=$2
            else
                python_command=$2
            fi
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

script_path=${BASH_SOURCE[0]}
while [[ -L "$script_path" ]]; do
    script_dir=$(cd -P -- "$(dirname -- "$script_path")" && pwd)
    script_path=$(readlink -- "$script_path")
    [[ "$script_path" = /* ]] || script_path="$script_dir/$script_path"
done
project_dir=$(cd -P -- "$(dirname -- "$script_path")/.." && pwd)
launcher="$project_dir/ai-ctfer"
project_python="$project_dir/.venv/bin/python"
[[ "$bin_dir" = /* ]] || bin_dir="$PWD/$bin_dir"
command_path="$bin_dir/ai-ctfer"

# Check first so a conflicting command is never overwritten, even on reinstall.
if [[ -e "$command_path" || -L "$command_path" ]]; then
    if [[ ! -L "$command_path" ]] || [[ ! "$command_path" -ef "$launcher" ]]; then
        printf 'Refusing to overwrite an existing command: %s\n' "$command_path" >&2
        printf 'Choose a different directory with --bin-dir PATH.\n' >&2
        exit 1
    fi
fi

if [[ ! -x "$project_python" ]]; then
    if [[ -e "$project_dir/.venv" || -L "$project_dir/.venv" ]]; then
        printf 'Existing .venv has no usable Python: %s\n' "$project_python" >&2
        printf 'Repair this environment before rerunning the installer.\n' >&2
        exit 1
    fi
    if [[ -z "$python_command" ]]; then
        if command -v python3.13 >/dev/null 2>&1; then
            python_command=python3.13
        else
            python_command=python3
        fi
    fi
    if ! command -v "$python_command" >/dev/null 2>&1 || \
       ! "$python_command" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)'; then
        printf 'Python 3.13 or newer is required. Select one with --python /path/to/python.\n' >&2
        exit 1
    fi
    "$python_command" -m venv "$project_dir/.venv"
fi

if ! "$project_python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)'; then
    printf 'The project .venv must use Python 3.13 or newer.\n' >&2
    exit 1
fi

"$project_python" -m pip install -e "$project_dir"
mkdir -p -- "$bin_dir"
# Do not use ln -f: another process may have created a command after our check.
if [[ ! -L "$command_path" ]]; then
    ln -s -- "$launcher" "$command_path"
fi
if [[ ! "$command_path" -ef "$launcher" ]]; then
    printf 'The destination changed during installation: %s\n' "$command_path" >&2
    exit 1
fi

printf 'Installed: %s\n' "$command_path"
printf 'Usage (inside a challenge directory):\n  ai-ctfer s\n  ai-ctfer r\n'
resolved_command=$(command -v ai-ctfer || true)
if [[ -z "$resolved_command" ]] || [[ ! "$resolved_command" -ef "$launcher" ]]; then
    if [[ -n "$resolved_command" ]]; then
        printf '\nAnother ai-ctfer command currently takes precedence: %s\n' "$resolved_command"
    fi
    printf '\nPrepend this directory to PATH (also save this line in your shell configuration for future terminals):\n'
    printf 'export PATH=%q:"$PATH"\n' "$bin_dir"
fi
printf '\nRefresh cached command paths in the current shell:\n  hash -r\n'
