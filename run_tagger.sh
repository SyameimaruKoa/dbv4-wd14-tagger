#!/usr/bin/env bash

# run_tagger.sh: run_tagger.ps1 を pwsh で起動する薄いラッパー
# 引数はそのまま ps1 へ渡し、終了コードもそのまま返す。
# pwsh が無い場合は OS に対応した PowerShell を tmp へダウンロードし、
# インストールコマンドを表示して終了する (インストール自体はしない)。

SCRIPT_DIR="${BASH_SOURCE[0]%/*}"
if [ "$SCRIPT_DIR" = "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR="."
fi
SCRIPT_DIR="$(cd -- "$SCRIPT_DIR" && pwd)"

download_pwsh() {
    local os arch asset install_cmd version url dest tmpdir
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$arch" in
        x86_64|amd64) arch="x64" ;;
        aarch64|arm64) arch="arm64" ;;
        armv7l|armhf) arch="arm32" ;;
        *) echo "[ERROR] 未対応のアーキテクチャです: $arch" >&2; return 1 ;;
    esac

    # Arch系は AUR、Bazzite は Homebrew で導入できるため、ダウンロードせず案内のみ
    if [ "$os" = "Linux" ] && [ -r /etc/os-release ]; then
        local distro_id distro_like_id
        distro_id="$(sed -n 's/^ID=//p' /etc/os-release | tr -d '"')"
        distro_like_id="$(sed -n 's/^ID_LIKE=//p' /etc/os-release | tr -d '"')"
        case "$distro_id" in
            bazzite)
                echo "[INFO] pwsh が見つかりません。Homebrew から PowerShell 7 を導入してください:" >&2
                if [ "$(id -u)" = "0" ]; then
                    echo "[INFO] brew は root では使えません。通常ユーザーで実行してください:" >&2
                    echo "sudo -u ${SUDO_USER:-<通常ユーザー>} brew install powershell" >&2
                    echo "[INFO] 導入後は PATH に /home/linuxbrew/.linuxbrew/bin を追加してください。" >&2
                else
                    echo "brew install powershell" >&2
                fi
                return 0
                ;;
            arch|cachyos|manjaro|endeavouros|garuda|artix)
                echo "[INFO] pwsh が見つかりません。AUR から PowerShell 7 を導入してください:" >&2
                echo "yay -S powershell-bin" >&2
                echo "(paru の場合は paru -S powershell-bin)" >&2
                return 0
                ;;
        esac
        if [ "${distro_like_id#*arch}" != "$distro_like_id" ]; then
            echo "[INFO] pwsh が見つかりません。AUR から PowerShell 7 を導入してください:" >&2
            echo "yay -S powershell-bin" >&2
            echo "(paru の場合は paru -S powershell-bin)" >&2
            return 0
        fi
    fi

    # 最新リリースのバージョンを取得する (jq には依存しない)
    if command -v curl >/dev/null 2>&1; then
        version="$(curl -fsSL https://api.github.com/repos/PowerShell/PowerShell/releases/latest 2>/dev/null \
            | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -n 1)"
    elif command -v wget >/dev/null 2>&1; then
        version="$(wget -qO- https://api.github.com/repos/PowerShell/PowerShell/releases/latest 2>/dev/null \
            | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -n 1)"
    else
        echo "[ERROR] curl も wget も見つかりません。" >&2
        return 1
    fi
    if [ -z "$version" ]; then
        echo "[ERROR] PowerShell の最新バージョンを取得できませんでした。" >&2
        echo "https://github.com/PowerShell/PowerShell/releases から手動でダウンロードしてください。" >&2
        return 1
    fi

    tmpdir="${TMPDIR:-/tmp}"
    case "$os" in
        Linux)
            local distro="" distro_like=""
            if [ -r /etc/os-release ]; then
                distro="$(sed -n 's/^ID=//p' /etc/os-release | tr -d '"')"
                distro_like="$(sed -n 's/^ID_LIKE=//p' /etc/os-release | tr -d '"')"
            fi
            case "$distro" in
                debian|ubuntu)
                    case "$arch" in
                        x64) asset="powershell_${version}-1.deb_amd64.deb" ;;
                        arm64) asset="powershell_${version}-1.deb_arm64.deb" ;;
                        *) asset="" ;;
                    esac
                    install_cmd="sudo apt-get install -y \"\$DEST\""
                    ;;
                rhel|centos|fedora|rocky|almalinux)
                    case "$arch" in
                        x64) asset="powershell-${version}-1.rh.x86_64.rpm" ;;
                        arm64) asset="powershell-${version}-1.rh.aarch64.rpm" ;;
                        *) asset="" ;;
                    esac
                    install_cmd="sudo dnf install -y \"\$DEST\""
                    ;;
                *)
                    asset=""
                    ;;
            esac
            if [ -z "$asset" ]; then
                asset="powershell-${version}-linux-${arch}.tar.gz"
                install_cmd="mkdir -p ~/.local/powershell && tar zxf \"\$DEST\" -C ~/.local/powershell && chmod +x ~/.local/powershell/pwsh && ln -sf ~/.local/powershell/pwsh ~/.local/bin/pwsh"
            fi
            ;;
        Darwin)
            if [ "$arch" = "arm32" ]; then
                echo "[ERROR] 未対応のアーキテクチャです: $(uname -m)" >&2
                return 1
            fi
            asset="powershell-${version}-osx-${arch}.pkg"
            install_cmd="sudo installer -pkg \"\$DEST\" -target /"
            ;;
        *)
            echo "[ERROR] 未対応の OS です: $os" >&2
            echo "https://github.com/PowerShell/PowerShell/releases から手動でダウンロードしてください。" >&2
            return 1
            ;;
    esac

    url="https://github.com/PowerShell/PowerShell/releases/download/v${version}/${asset}"
    dest="${tmpdir}/${asset}"
    echo "[INFO] pwsh が見つかりません。PowerShell ${version} をダウンロードします: $url" >&2
    if command -v curl >/dev/null 2>&1; then
        curl -fL --progress-bar -o "$dest" "$url" || return 1
    else
        wget -O "$dest" "$url" || return 1
    fi
    DEST="$dest"
    echo "[INFO] ダウンロード完了: $dest" >&2
    echo "[INFO] 次のコマンドでインストールしてください:" >&2
    eval "echo \"$install_cmd\"" >&2
}

if ! command -v pwsh >/dev/null 2>&1; then
    download_pwsh
    exit 1
fi

exec pwsh -NoProfile -File "$SCRIPT_DIR/run_tagger.ps1" "$@"
