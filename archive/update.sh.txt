#!/usr/bin/env bash
# Safe in-place updater for russian_draughts_engine.
# Works from the stable project directory and preserves runtime/training state.

set -Eeuo pipefail

PROJECT_NAME="russian_draughts_engine"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$SCRIPT_DIR"
UPDATES_DIR="$ROOT/.updates"
DEFAULT_DOWNLOAD_DIR="${HOME}/storage/downloads"

usage() {
    cat <<'USAGE'
Usage:
  ./update.sh [release.zip]       Update to a release archive.
  ./update.sh --dry-run [zip]     Validate and show what would be updated.
  ./update.sh --status            Show current version and saved backups.
  ./update.sh --rollback          Roll back to the most recent source backup.
  ./update.sh --force [zip]       Allow same-version update or downgrade.

If release.zip is omitted, the newest matching
~/storage/downloads/russian_draughts_engine_v*.zip is selected.

Preserved across updates:
  models/ replay/ target/ .git/ .updates/ and unknown user files.

Release-managed paths are listed in .release-manifest.
USAGE
}

die() {
    printf 'update error: %s\n' "$*" >&2
    exit 1
}

package_version() {
    local cargo_toml="$1"
    awk '
        /^\[package\][[:space:]]*$/ { in_package=1; next }
        /^\[/ { if (in_package) exit }
        in_package && /^[[:space:]]*version[[:space:]]*=/ {
            line=$0
            sub(/^[^=]*=[[:space:]]*/, "", line)
            gsub(/[[:space:]"]/, "", line)
            print line
            exit
        }
    ' "$cargo_toml"
}

package_name() {
    local cargo_toml="$1"
    awk '
        /^\[package\][[:space:]]*$/ { in_package=1; next }
        /^\[/ { if (in_package) exit }
        in_package && /^[[:space:]]*name[[:space:]]*=/ {
            line=$0
            sub(/^[^=]*=[[:space:]]*/, "", line)
            gsub(/[[:space:]"]/, "", line)
            print line
            exit
        }
    ' "$cargo_toml"
}

current_version() {
    package_version "$ROOT/Cargo.toml"
}

latest_archive() {
    local newest=""
    local f
    shopt -s nullglob
    local files=("$DEFAULT_DOWNLOAD_DIR"/${PROJECT_NAME}_v*.zip)
    shopt -u nullglob
    ((${#files[@]} != 0)) || return 1
    newest="$(ls -1t -- "${files[@]}" 2>/dev/null | head -n 1)"
    [[ -n "$newest" ]] || return 1
    printf '%s\n' "$newest"
}

manifest_paths() {
    local manifest="$1"
    if [[ -f "$manifest" ]]; then
        sed -e 's/[[:space:]]*#.*$//' -e '/^[[:space:]]*$/d' "$manifest"
    else
        cat <<'FALLBACK'
Cargo.toml
src
tests
examples
python
README.md
ARCHITECTURE.md
TRAINING_FORMAT.md
CODE_REVIEW_v0.19.2.md
update.sh
FALLBACK
    fi
}

validate_manifest_path() {
    local p="$1"
    [[ -n "$p" ]] || die "empty path in release manifest"
    [[ "$p" != /* ]] || die "absolute path is forbidden in release manifest: $p"
    [[ "$p" != *".."* ]] || die "parent traversal is forbidden in release manifest: $p"
    case "$p" in
        models|models/*|replay|replay/*|target|target/*|.git|.git/*|.updates|.updates/*)
            die "release manifest attempts to own preserved state path: $p"
            ;;
    esac
}

find_release_root() {
    local unpacked="$1"
    local cargo
    cargo="$(find "$unpacked" -mindepth 1 -maxdepth 3 -type f -name Cargo.toml -print | head -n 1)"
    [[ -n "$cargo" ]] || return 1
    dirname -- "$cargo"
}

version_is_older() {
    local candidate="$1" current="$2"
    [[ "$candidate" == "$current" ]] && return 1
    local first
    first="$(printf '%s\n%s\n' "$candidate" "$current" | sort -V | head -n 1)"
    [[ "$first" == "$candidate" ]]
}

show_status() {
    local cv
    cv="$(current_version)"
    printf '%s v%s\n' "$PROJECT_NAME" "$cv"
    printf 'directory : %s\n' "$ROOT"
    if [[ "$(basename -- "$ROOT")" != "$PROJECT_NAME" ]]; then
        printf 'warning   : project directory is not the stable name "%s"\n' "$PROJECT_NAME"
    fi
    printf 'backups   :\n'
    if [[ -d "$UPDATES_DIR" ]]; then
        find "$UPDATES_DIR" -maxdepth 1 -mindepth 1 -type d -name 'backup-*' -printf '  %f\n' 2>/dev/null | sort || true
    fi
}

copy_packaged_models_if_missing() {
    local release_root="$1"
    [[ -d "$release_root/models" ]] || return 0
    mkdir -p "$ROOT/models"
    local f
    shopt -s nullglob
    for f in "$release_root"/models/*; do
        [[ -f "$f" ]] || continue
        local dst="$ROOT/models/$(basename -- "$f")"
        if [[ ! -e "$dst" ]]; then
            cp -p -- "$f" "$dst"
            printf 'installed packaged model: models/%s\n' "$(basename -- "$f")"
        fi
    done
    shopt -u nullglob
}

rollback_latest() {
    mkdir -p "$UPDATES_DIR"
    local backup
    backup="$(find "$UPDATES_DIR" -maxdepth 1 -mindepth 1 -type d -name 'backup-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
    [[ -n "$backup" && -d "$backup" ]] || die "no update backup available"

    local old_version
    old_version="$(package_version "$backup/Cargo.toml" 2>/dev/null || true)"
    [[ -n "$old_version" ]] || die "backup is invalid: $backup"

    local stamp swap
    stamp="$(date '+%Y%m%d-%H%M%S')"
    swap="$UPDATES_DIR/rollback-from-v$(current_version)-$stamp"
    mkdir -p "$swap"

    local p
    while IFS= read -r p; do
        validate_manifest_path "$p"
        if [[ -e "$ROOT/$p" || -L "$ROOT/$p" ]]; then
            mkdir -p "$swap/$(dirname -- "$p")"
            mv -- "$ROOT/$p" "$swap/$p"
        fi
    done < <(manifest_paths "$ROOT/.release-manifest")
    if [[ -f "$ROOT/.release-manifest" ]]; then
        mv -- "$ROOT/.release-manifest" "$swap/.release-manifest"
    fi

    while IFS= read -r p; do
        validate_manifest_path "$p"
        if [[ -e "$backup/$p" || -L "$backup/$p" ]]; then
            mkdir -p "$ROOT/$(dirname -- "$p")"
            mv -- "$backup/$p" "$ROOT/$p"
        fi
    done < <(manifest_paths "$backup/.release-manifest")
    if [[ -f "$backup/.release-manifest" ]]; then
        mv -- "$backup/.release-manifest" "$ROOT/.release-manifest"
    fi

    rmdir "$backup" 2>/dev/null || true
    printf 'rolled back to v%s\n' "$old_version"
    printf 'previous current source saved in: %s\n' "$swap"
}

MODE="update"
FORCE=0
DRY_RUN=0
ARCHIVE=""

while (($#)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --status)
            MODE="status"
            shift
            ;;
        --rollback)
            MODE="rollback"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --*)
            die "unknown option: $1"
            ;;
        *)
            [[ -z "$ARCHIVE" ]] || die "only one release archive may be specified"
            ARCHIVE="$1"
            shift
            ;;
    esac
done

[[ -f "$ROOT/Cargo.toml" ]] || die "run update.sh from a project installation"
[[ "$(package_name "$ROOT/Cargo.toml")" == "$PROJECT_NAME" ]] || die "unexpected project in $ROOT"

case "$MODE" in
    status)
        show_status
        exit 0
        ;;
    rollback)
        rollback_latest
        exit 0
        ;;
esac

command -v unzip >/dev/null 2>&1 || die "unzip is required"
command -v sort >/dev/null 2>&1 || die "sort is required"

if [[ -z "$ARCHIVE" ]]; then
    ARCHIVE="$(latest_archive || true)"
    [[ -n "$ARCHIVE" ]] || die "no ${PROJECT_NAME}_v*.zip found in $DEFAULT_DOWNLOAD_DIR"
fi
ARCHIVE="$(cd -- "$(dirname -- "$ARCHIVE")" && pwd -P)/$(basename -- "$ARCHIVE")"
[[ -f "$ARCHIVE" ]] || die "archive not found: $ARCHIVE"

mkdir -p "$UPDATES_DIR"
TMP="$(mktemp -d "$UPDATES_DIR/unpack.XXXXXX")"
cleanup() {
    rm -rf -- "$TMP" 2>/dev/null || true
}
trap cleanup EXIT

unzip -q -- "$ARCHIVE" -d "$TMP"
RELEASE_ROOT="$(find_release_root "$TMP" || true)"
[[ -n "$RELEASE_ROOT" ]] || die "archive does not contain a Cargo project"
[[ "$(package_name "$RELEASE_ROOT/Cargo.toml")" == "$PROJECT_NAME" ]] || die "archive contains a different project"
[[ -f "$RELEASE_ROOT/.release-manifest" ]] || die "release has no .release-manifest"
[[ -f "$RELEASE_ROOT/update.sh" ]] || die "release has no update.sh"
[[ -f "$RELEASE_ROOT/src/lib.rs" ]] || die "release source is incomplete"

CURRENT_VERSION="$(current_version)"
NEW_VERSION="$(package_version "$RELEASE_ROOT/Cargo.toml")"
[[ -n "$NEW_VERSION" ]] || die "cannot determine release version"

if ((FORCE == 0)); then
    [[ "$NEW_VERSION" != "$CURRENT_VERSION" ]] || die "already on v$CURRENT_VERSION (use --force to reinstall)"
    if version_is_older "$NEW_VERSION" "$CURRENT_VERSION"; then
        die "refusing downgrade v$CURRENT_VERSION -> v$NEW_VERSION (use --force)"
    fi
fi

printf '%s update\n' "$PROJECT_NAME"
printf 'current : v%s\n' "$CURRENT_VERSION"
printf 'new     : v%s\n' "$NEW_VERSION"
printf 'archive : %s\n' "$ARCHIVE"
printf 'preserve: models/ replay/ target/ .git/ unknown user files\n'

printf 'managed :\n'
while IFS= read -r p; do
    validate_manifest_path "$p"
    printf '  %s\n' "$p"
done < <(manifest_paths "$RELEASE_ROOT/.release-manifest")

if ((DRY_RUN)); then
    printf 'dry-run : OK; no files changed\n'
    exit 0
fi

STAMP="$(date '+%Y%m%d-%H%M%S')"
BACKUP="$UPDATES_DIR/backup-v${CURRENT_VERSION}-$STAMP"
mkdir -p "$BACKUP"

COMMITTED=0
restore_on_error() {
    local rc=$?
    if ((rc != 0 && COMMITTED == 0)); then
        printf 'update failed; restoring v%s source...\n' "$CURRENT_VERSION" >&2
        local p
        while IFS= read -r p; do
            [[ -n "$p" ]] || continue
            rm -rf -- "$ROOT/$p" 2>/dev/null || true
        done < <(manifest_paths "$RELEASE_ROOT/.release-manifest")
        rm -f -- "$ROOT/.release-manifest" 2>/dev/null || true
        while IFS= read -r p; do
            [[ -n "$p" ]] || continue
            if [[ -e "$BACKUP/$p" || -L "$BACKUP/$p" ]]; then
                mkdir -p "$ROOT/$(dirname -- "$p")"
                mv -- "$BACKUP/$p" "$ROOT/$p" || true
            fi
        done < <(manifest_paths "$BACKUP/.release-manifest")
        if [[ -f "$BACKUP/.release-manifest" ]]; then
            mv -- "$BACKUP/.release-manifest" "$ROOT/.release-manifest" || true
        fi
    fi
    cleanup
    exit "$rc"
}
trap restore_on_error ERR

# Move only release-managed source to the backup. Runtime state remains in place.
while IFS= read -r p; do
    validate_manifest_path "$p"
    if [[ -e "$ROOT/$p" || -L "$ROOT/$p" ]]; then
        mkdir -p "$BACKUP/$(dirname -- "$p")"
        mv -- "$ROOT/$p" "$BACKUP/$p"
    fi
done < <(manifest_paths "$ROOT/.release-manifest")
if [[ -f "$ROOT/.release-manifest" ]]; then
    mv -- "$ROOT/.release-manifest" "$BACKUP/.release-manifest"
else
    # Record the fallback paths used for this legacy installation.
    manifest_paths /nonexistent > "$BACKUP/.release-manifest"
fi

# Install the new release-managed source.
while IFS= read -r p; do
    validate_manifest_path "$p"
    [[ -e "$RELEASE_ROOT/$p" || -L "$RELEASE_ROOT/$p" ]] || die "release manifest path is missing: $p"
    mkdir -p "$ROOT/$(dirname -- "$p")"
    cp -a -- "$RELEASE_ROOT/$p" "$ROOT/$p"
done < <(manifest_paths "$RELEASE_ROOT/.release-manifest")
cp -p -- "$RELEASE_ROOT/.release-manifest" "$ROOT/.release-manifest"
chmod +x "$ROOT/update.sh"

copy_packaged_models_if_missing "$RELEASE_ROOT"

INSTALLED_VERSION="$(current_version)"
[[ "$INSTALLED_VERSION" == "$NEW_VERSION" ]] || die "installed version check failed"

if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$ARCHIVE" > "$UPDATES_DIR/last-archive.sha256"
fi
printf '%s\n' "$ARCHIVE" > "$UPDATES_DIR/last-archive.path"
printf '%s\n' "$NEW_VERSION" > "$UPDATES_DIR/current-version"

COMMITTED=1
trap - ERR
printf 'updated : v%s -> v%s\n' "$CURRENT_VERSION" "$NEW_VERSION"
printf 'backup  : %s\n' "$BACKUP"
printf 'next    : cargo test --release\n'
