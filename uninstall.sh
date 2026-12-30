#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_home="${XDG_DATA_HOME:-${HOME}/.local/share}"
config_home="${XDG_CONFIG_HOME:-${HOME}/.config}"
bin_home="${XDG_BIN_HOME:-${HOME}/.local/bin}"
launcher="${bin_home}/reccli"
venv_dir="${project_dir}/.venv"

remove_config=0
for arg in "$@"; do
    case "$arg" in
        --config) remove_config=1 ;;
        -h|--help)
            printf 'Usage: ./uninstall.sh [--config]\n'
            printf '  --config  Also remove saved settings in %s/reccli\n' "$config_home"
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$arg" >&2
            exit 1
            ;;
    esac
done

if [[ -e "$launcher" || -L "$launcher" ]]; then
    resolved_launcher="$(readlink -f -- "$launcher" 2>/dev/null || true)"
    case "$resolved_launcher" in
        "${venv_dir}/bin/reccli"|"${data_home}/reccli/.venv/bin/reccli"|"${HOME}/reccli/.venv/bin/reccli")
            rm -f -- "$launcher"
            printf 'Removed launcher %s\n' "$launcher"
            ;;
        *)
            printf 'Leaving %s untouched (points to %s)\n' "$launcher" "$resolved_launcher" >&2
            ;;
    esac
fi

for dir in "$venv_dir" "${data_home}/reccli" "${HOME}/reccli"; do
    if [[ -d "$dir" ]]; then
        rm -rf -- "$dir"
        printf 'Removed %s\n' "$dir"
    fi
done

if (( remove_config )); then
    if [[ -d "${config_home}/reccli" ]]; then
        rm -rf -- "${config_home}/reccli"
        printf 'Removed config %s/reccli\n' "$config_home"
    fi
else
    printf 'Kept settings in %s/reccli (pass --config to remove them too).\n' "$config_home"
fi

printf 'RecCLI uninstalled. Your saved recordings were not touched.\n'
