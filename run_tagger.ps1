<#
.SYNOPSIS
    DBV4 Tagger Universal Wrapper (日本語版)

.DESCRIPTION
    DBV4モデルを使用して画像のタグ付けや整理を行うスクリプトじゃ。
    引数なしで実行すると「環境構築モード」として動作し、セットアップのみを行って終了する。
    事故防止のため、処理を行いたい場合は必ず -Path などを指定するのじゃ。

    【主な実行モード】
    1. Standalone (通常): その場で画像を処理する。
    2. Server: GPU推論サーバーとして待機する。
    3. Client: サーバーに画像を投げる。

.PARAMETER Path
    【対象パス】 (文字列)
    処理対象の画像ファイル、またはフォルダパス。

.PARAMETER Organize
    【整理モード】 (スイッチ)
    タグ付けを行わず、フォルダ振り分けのみを行うモードじゃ。

.PARAMETER Tag
    【タグ付け有効化】 (スイッチ)
    -Organize と併用する際に、「整理もしつつタグ付けもしたい」場合に指定する。

.PARAMETER WallgenUnsorted
    【wallgen未整理モード】 (スイッチ)
    未整理内の対象フォルダ専用の整理を行う。末端フォルダ単位で全画像をスキャンし、移動下限（既定R-15_0）以上を含むフォルダは全画像を一括移動する。移動後に空になったフォルダは削除する。

.PARAMETER NoReport
    【レポートなし】 (スイッチ)
    HTMLレポートの作成をスキップする。

.PARAMETER Recursive
    【再帰検索】 (スイッチ)
    サブフォルダも検索対象にする。

.PARAMETER NoRecursive
    【再帰なし】 (スイッチ)
    サブフォルダを検索しない。

.PARAMETER Thresh
    【タグ採用閾値】 (数値)
    タグ付けを採用する確率の閾値。

.PARAMETER Gpu
    【GPU使用】 (スイッチ)
    GPUを使用して高速化する。

.PARAMETER BatchSize
    【バッチサイズ】 (数値)
    推論をまとめて行う枚数（デフォルト: 4）。モデル非対応時は自動で 1 になる。

.PARAMETER IoWorkers
    【前処理ワーカー数】 (数値)
    画像の読み込み・前処理を並列化するワーカー数（デフォルト: 自動）。

.PARAMETER LowMemory
    【低メモリモード】 (スイッチ)
    推論バッチ1枚、読込並列0、Server同時処理1に制限する。

.PARAMETER ModelProfile
    【DBV4モデルプロファイル】 (文字列)
    compact_manual / lightweight / medium_manual / balanced / high / ultra から選択する。

.PARAMETER ModelRepo
    【モデルリポジトリ】 (文字列)
    HuggingFaceのモデル/タグのリポジトリID。

.PARAMETER ModelFile
    【モデルファイル】 (文字列)
    モデルファイル名またはローカルパス。

.PARAMETER TagsFile
    【タグCSV】 (文字列)
    タグCSVファイル名またはローカルパス。

.PARAMETER Force
    【強制実行】 (スイッチ)
    既存タグがあっても強制的に再解析・上書きする。

.PARAMETER Server
    【サーバーモード】 (スイッチ)
    推論サーバーとして起動する。

.PARAMETER Client
    【クライアントモード】 (スイッチ)
    クライアントとして動作し、指定したサーバーへ画像を送信する。

.PARAMETER ForceIntel
    【Intel強制】 (スイッチ, 別名 -I)
    Intel(OpenVINO)バックエンドを明示指定する。

.PARAMETER ForceNvidia
    【NVIDIA強制】 (スイッチ, 別名 -N)
    NVIDIA(CUDA/TensorRT)バックエンドを明示指定する。

.PARAMETER ForceAmd
    【AMD強制】 (スイッチ, 別名 -A)
    LinuxのAMD(ROCm/MIGraphX)バックエンドを明示指定する。

.PARAMETER HostIP
    【ホストIP】 (文字列)
    サーバーのIPアドレス。

.PARAMETER Port
    【ポート】 (数値)
    ポート番号。

.PARAMETER SensitiveSplitMode
    【Sensitive分割モード】 (数値: 2, 4, 6)
    旧CLI互換用。DBV4ではR-15/R-17は5段階固定のため、指定時は非推奨警告を表示する。
    未指定時はconfig.jsonの設定を使用。

.PARAMETER RecordRatio
    【スコア記録】 (スイッチ)
    メタデータにRAWスコアおよび割合スコアを記録する。

.PARAMETER NoRecordRatio
    【スコア記録無効化】 (スイッチ)
    メタデータへのスコア記録を無効化する。

.PARAMETER RatingThresh
    【R指定閾値】 (数値)
    [旧機能] R指定タグ合計値による閾値判定。

.PARAMETER IgnoreSensitive
    【Sensitive無視】 (スイッチ)
    [旧機能] SensitiveをGeneralとして扱う。

.PARAMETER Help
    【ヘルプ表示】 (スイッチ)
    このヘルプを表示する。

.PARAMETER Login
    【Hugging Faceログイン】 (スイッチ)
    認証のみ実行して終了する。

.PARAMETER RemainingArgs
    未定義の引数（--helpなど）を捕捉するための内部パラメータ。

.PARAMETER Wsl
    WSL Linuxコンテナで同じ処理引数を実行する。setup_tagger_wsl.ps1で初回セットアップと起動を行う。
.PARAMETER WslAction
    Run（既定）またはBuild（コンテナイメージの再構築）。
.PARAMETER Mode
    Standalone / Server / Client / Login / Probe。既存のモードスイッチも使用できる。
.PARAMETER Probe
    選択したモデル・Providerの起動検証のみを行う。
.PARAMETER WslImage
    WSLコンテナのイメージ名（既定dbv4-tagger-wsl:local）。
.PARAMETER WslBaseImage
    構築時のベースイメージ（既定ubuntu:24.04）。
.PARAMETER WslWorkspaceVolume
    リポジトリ内のWSLディスクでLinux仮想環境と設定を保持するボリューム名。
.PARAMETER WslContainerName
    起動するコンテナ名。
.PARAMETER WslPublishAddress
    サーバーをWindowsへ公開するアドレス（既定127.0.0.1）。
.PARAMETER WslDataPath
    モデル・認証をWindowsと共有するリポジトリ内ディレクトリ（既定 .dbv4）。
.PARAMETER WslGpuRuntimePath
    追加GPUライブラリを読み取り専用で公開するWindowsディレクトリ。
.PARAMETER WslInteractive
    コンテナへ標準入力を接続する。Loginでは自動接続。

.EXAMPLE
    # 初回セットアップ (何もしない)
    .\run_tagger.ps1

    # Hugging Faceへログイン
    .\run_tagger.ps1 -Login

    # 通常実行 (タグ付け＋レポート)
    .\run_tagger.ps1 -Path "C:\Images" -Gpu

    # フォルダ整理のみ (タグ付けなし)
    .\run_tagger.ps1 -Path "C:\Images" -Organize

    # 全部入り (タグ付け＋整理＋レポート)
    .\run_tagger.ps1 -Path "C:\Images" -Tag -Organize -Gpu

    # highプロファイル＋RAWスコア記録有効
    .\run_tagger.ps1 -Path "C:\Images" -Gpu -ModelProfile high -RecordRatio

    # 推論スキップ高速再整理（DBV4 RAWスコアを利用）
    .\run_tagger.ps1 -Path "C:\Images" -Organize -ModelProfile balanced
#>

[CmdletBinding()]
param (
    [Alias('p')]
    [string]$Path,
    [Alias('um')]
    [ValidateSet('original', 'preprocessed', 'o', 'p')]
    [string]$ClientUploadMode,
    [Alias('o')]
    [switch]$Organize,
    [Alias('t')]
    [switch]$Tag,
    [Alias('z')]
    [switch]$NoReport,
    [Alias('r')]
    [switch]$Recursive,
    [switch]$NoRecursive,
    [Alias('q')]
    [Nullable[float]]$Thresh,
    [Alias('g')]
    [switch]$Gpu,
    [Alias('b')]
    [int]$BatchSize,
    [Alias('w')]
    [int]$IoWorkers,
    [Alias('lm')]
    [switch]$LowMemory,
    [Alias('m')]
    [string]$ModelProfile,
    [Alias('e')]
    [string]$ModelRepo,
    [Alias('l')]
    [string]$ModelFile,
    [Alias('y')]
    [string]$TagsFile,
    [Alias('f')]
    [switch]$Force,
    [Alias('s')]
    [switch]$Server,
    [Alias('c', 'K')]
    [switch]$Client,
    [Alias('I')]
    [switch]$ForceIntel,
    [Alias('N')]
    [switch]$ForceNvidia,
    [Alias('A')]
    [switch]$ForceAmd,
    [Alias('j', 'HostName')]
    [string]$HostIP,
    [Alias('u')]
    [int]$Port,
    [Alias('x', '-wallgen-unsorted')]
    [switch]$WallgenUnsorted,
    [Alias('wmm', '-wallgen-move-min-rating')]
    [string]$WallgenMoveMinRating,

    [ValidateSet(2, 4, 6)]
    [Alias('v')]
    [int]$SensitiveSplitMode,
    [switch]$RecordRatio,
    [switch]$NoRecordRatio,

    # Old params
    [Alias('d')]
    [float]$RatingThresh,
    [switch]$IgnoreSensitive,

    [Alias('h')]
    [switch]$Help,

    [Alias('lo')]
    [switch]$Login,

    [Alias('ep')]
    [ValidateSet('cpu','cuda','tensorrt','intel','directml','webgpu','ncnn','rocm','migraphx')]
    [string]$Provider,
    [Alias('np')]
    [ValidateSet('fp32','fp16-storage','fp16-packed','fp16-arithmetic')]
    [string]$NcnnPrecision = 'fp32',
    [Alias('ns')]
    [ValidateRange(0,2147483647)][int]$NcnnPartSizeMiB = 0,
    [Alias('wg')]
    [switch]$WebGpu,
    [Alias('gi')]
    [ValidateRange(0,2147483647)][int]$GpuIndex = 0,
    [Alias('di')]
    [ValidateRange(0,2147483647)][int]$DirectMlDeviceIndex = 0,
    [Alias('wi')]
    [ValidateRange(0,2147483647)][int]$WebGpuDeviceIndex,
    [Alias('tv')]
    [ValidateSet('nvidia','intel','amd')][string]$TargetVendor,
    [Alias('od')]
    [string]$OpenVinoDevice,
    [Alias('td')]
    [string]$TensorRtLibDir,

    [Alias('ws')]
    [switch]$Wsl,
    [Alias('ac', 'Action')]
    [ValidateSet('Build', 'Run', 'Help')]
    [string]$WslAction = 'Run',
    [Alias('md')]
    [ValidateSet('Standalone', 'Server', 'Client', 'Login', 'Probe')]
    [string]$Mode,
    [Alias('pr')]
    [switch]$Probe,
    [Alias('im', 'Image')]
    [string]$WslImage = 'dbv4-tagger-wsl:local',
    [Alias('bi', 'BaseImage')]
    [string]$WslBaseImage = 'ubuntu:24.04',
    [Alias('vol', 'WorkspaceVolume')]
    [string]$WslWorkspaceVolume = 'dbv4-tagger-wsl-workspace',
    [Alias('cn', 'ContainerName')]
    [string]$WslContainerName = 'dbv4-tagger-wsl',
    [Alias('pa', 'PublishAddress')]
    [ValidateSet('127.0.0.1', '0.0.0.0')]
    [string]$WslPublishAddress = '127.0.0.1',
    [Alias('dp', 'DataPath')]
    [string]$WslDataPath,
    [Alias('gr', 'GpuRuntimePath')]
    [string]$WslGpuRuntimePath,
    [Alias('it', 'Interactive')]
    [switch]$WslInteractive,

    [Parameter(ValueFromRemainingArguments = $true)]
    [Alias('ra', 'ta', 'TaggerArgs')]
    [string[]]$RemainingArgs
)

#region Help Function
function Show-Help {
    Write-Host "DBV4 Tagger Universal (日本語ヘルプ)" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "使い方: .\run_tagger.ps1 [スイッチ] [値付きオプション] -p <画像パス>" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  引数なしで実行すると「環境構築モード」となり、セットアップのみを行います。" -ForegroundColor Gray
    Write-Host ""
    Write-Host "処理時に必要な入力:" -ForegroundColor Yellow
    Write-Host "    -p <画像パス>  処理対象ファイル/フォルダ"
    Write-Host "    Client接続先は -j で指定。省略時は設定済み候補から選択"
    Write-Host ""
    Write-Host "値を指定するオプション（<>内の値が必要）:" -ForegroundColor Yellow
    Write-Host "  ★ -um <p|o>         p=前処理・可逆圧縮 / o=元画像送信（初期設定 p）"
    Write-Host "  ★ -b <枚数>         バッチサイズ（既定 4、モデル上限で調整）"
    Write-Host "  ★ -w <数>           読込ワーカー数（既定 -1=自動、Clientは0）"
    Write-Host "    -lm                 低メモリモード（バッチ1、読込並列0、Server同時処理1）"
    Write-Host "    -j <ホスト名/IP>           Client接続先（例: google-colab）"
    Write-Host "  ★ -u <ポート番号>            Server/Clientポート（既定 5000）"
    Write-Host "  ★ -m <プロファイル名>        compact_manual/lightweight/medium_manual/balanced/high/ultra（既定 ultra）"
    Write-Host "    -e <所有者/リポジトリ名>  HFリポジトリID（例: animetimm/caformer_b36.dbv4-full）"
    Write-Host "    -l <ファイル名/パス>       ONNXモデル（例: model.onnx）"
    Write-Host "    -y <ファイル名/パス>       タグCSV（例: selected_tags.csv）"
    Write-Host "    -q <0～1の数値>           タグ採用閾値（例: 0.35、未指定時はモデルの推奨値）"
    Write-Host "    -v <2|4|6>                旧センシティブ分割（DBV4では5段階固定）"
    Write-Host "    -d <0～1の数値>           旧rating閾値（例: 0.5）"
    Write-Host "    -ep <プロバイダ名>        cpu/cuda/tensorrt/intel/directml/webgpu/ncnn"
    Write-Host "    -np <形式>                fp32/fp16-storage/fp16-packed/fp16-arithmetic"
    Write-Host "    -ns <MiB>                 重み分割目安（省略時はメモリ量で自動、0=なし）"
    Write-Host "  ★ -gi <0以上の整数>         GPU番号（既定 0）"
    Write-Host "  ★ -di <0以上の整数>         DirectML番号（既定 0）"
    Write-Host "    -wi <0以上の整数>         WebGPU番号"
    Write-Host "    -tv <ベンダー名>          nvidia/intel/amd"
    Write-Host "    -od <GPU.N>               OpenVINOデバイス（例: GPU.0）"
    Write-Host "    -td <ディレクトリパス>    TensorRTライブラリの場所"
    Write-Host "    -wmm <rating>             wallgen未整理の移動下限（既定 R-15_0）"
    Write-Host "    -ra <追加引数の配列>       Pythonへ渡す追加引数"
    Write-Host "    -md <モード>              Standalone/Server/Client/Login/Probe"
    Write-Host ""
    Write-Host "値を指定しないスイッチ:" -ForegroundColor Yellow
    Write-Host "    -ws                 WSL Linuxコンテナで実行（初回は自動セットアップ）"
    Write-Host "    -pr                 モデル・Providerの起動検証のみ"
    Write-Host "    -s / -c / -K / -lo  Server / Client / Hugging Faceログイン"
    Write-Host "    -I / -N / -A        Intel / NVIDIA / AMDを強制"
    Write-Host "    -g / -wg            GPU自動判別 / WebGPU"
    Write-Host "    -o / -t / -x        整理 / タグ付け併用 / wallgen未整理"
    Write-Host "    -r                 再帰検索ON（OFFは -NoRecursive）"
    Write-Host "    -z / -f            レポートなし / 強制再解析"
    Write-Host "  ★ -RecordRatio / -NoRecordRatio  RAWスコア記録ON / OFF（既定 ON、config.jsonで変更可）"
    Write-Host "    -IgnoreSensitive / -h  旧センシティブ判定 / ヘルプ"
    Write-Host ""
    Write-Host "★ は初期設定。-um未指定時は既存config.jsonの設定を使用。"
    Write-Host "  ★ 通常解析ではタグ付けとレポート作成が有効（-oでタグ付けOFF、-zでレポートOFF）。"
    Write-Host "  前処理済み転送に失敗した場合は元画像送信で続行。"
    Write-Host ""
    Write-Host "実行例:" -ForegroundColor Yellow
    Write-Host "    .\run_tagger.ps1 -ws -p C:\Images -g"
    Write-Host "    .\run_tagger.ps1 -ws -s -ep intel -m ultra"
    Write-Host "    .\run_tagger.ps1 -ws -ac Build"
    if ($Wsl) {
        Write-Host ""
        Write-Host "WSLコンテナの設定（共通の処理引数は上記と同じ）:" -ForegroundColor Yellow
        Write-Host "    -ac <Run|Build>       起動／イメージ再構築（既定 Run）"
        Write-Host "    -im <名前>              イメージ名"
        Write-Host "    -bi <名前>              ベースイメージ（既定 ubuntu:24.04）"
        Write-Host "    -vol <名前>             Linux環境・設定の保存先"
        Write-Host "    -cn <名前>              コンテナ名"
        Write-Host "    -pa <IP>              Windows側待受（既定 127.0.0.1）"
        Write-Host "    -dp <パス>              モデル・認証の共有先（既定 .dbv4、リポジトリ内のみ）"
        Write-Host "    -gr <パス>              追加GPUライブラリ"
        Write-Host "    -it                   標準入力を接続"
        Write-Host "    引数なしの-wsはLinux環境のセットアップのみを行います。"
    }
    Write-Host "    # 初回セットアップ（何もしない）"
    Write-Host "    .\run_tagger.ps1"
    Write-Host ""
    Write-Host "    # Hugging Faceへログイン"
    Write-Host "    .\run_tagger.ps1 -lo"
    Write-Host ""
    Write-Host "    # 通常実行（タグ付け＋レポート＋GPU）"
    Write-Host "    .\run_tagger.ps1 -p C:\Images -g"
    Write-Host ""
    Write-Host "    # フォルダ整理のみ（タグ付けなし）"
    Write-Host "    .\run_tagger.ps1 -p C:\Images -o"
    Write-Host "    .\run_tagger.ps1 -c -j google-colab -p C:\Images -um p"
    Write-Host ""
    Write-Host "    # 全部入り（タグ付け＋整理＋レポート＋GPU）"
    Write-Host "    .\run_tagger.ps1 -p C:\Images -o -t -g"
    Write-Host ""
    Write-Host "    # highプロファイル＋RAWスコア記録有効"
    Write-Host "    .\run_tagger.ps1 -p C:\Images -g -m high -RecordRatio"
    Write-Host ""
    Write-Host "    # 推論スキップ高速再整理（DBV4 RAWスコアを利用）"
    Write-Host "    .\run_tagger.ps1 -p C:\Images -o -m balanced"
    Write-Host ""
}

if ($Help -or ($Wsl -and $WslAction -eq 'Help') -or ($RemainingArgs -contains '--help') -or ($RemainingArgs -contains '-h')) { Show-Help; exit }
#endregion

#region Shared paths and platform detection
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonScript = Join-Path $ScriptDir "embed_tags_universal.py"
$PortableDataDir = Join-Path $ScriptDir ".dbv4"
$IsWindowsOS = $true
if ($PSVersionTable.PSVersion.Major -ge 6) {
    if ([System.OperatingSystem]::IsLinux()) { $IsWindowsOS = $false }
}
#endregion

#region Shared application arguments
$TaggerParameters = $PSBoundParameters
function Get-TaggerArguments {
    # Python引数構築
    $PyArgs = @()

    # モード設定
    if ($Server) { $PyArgs += ("--mode", "server") }
    elseif ($Client) { $PyArgs += ("--mode", "client") }
    else { $PyArgs += ("--mode", "standalone") }

    if ($WallgenMoveMinRating) { $PyArgs += ("--wallgen-move-min-rating", $WallgenMoveMinRating) }

    # アクション設定
    # Organize指定時 -> デフォルトでNo-Tag扱いになる。Tag指定があればタグも有効。
    if ($Organize) {
        $PyArgs += "--organize"
        if (-not $Tag -and -not $WallgenUnsorted) { $PyArgs += "--no-tag" }
    }
    if ($WallgenUnsorted) {
        $PyArgs += "--wallgen-unsorted"
    }
    else {
        # 通常モード -> Tag指定は不要(デフォルトON)。No-Tag指定があれば...無いので実装不要
        # もし将来的に「タグなし・整理なし・レポートのみ」をするなら --no-tag 引数が必要だが
        # 今回のPSラッパーでは Organize がスイッチになっているため自動制御する
    }

    if ($NoReport) { $PyArgs += "--no-report" }

    # 再帰設定
    if ($Recursive) { $PyArgs += "--recursive" }
    if ($NoRecursive) { $PyArgs += "--no-recursive" }

    # その他パラメータ
    if ($TaggerParameters.ContainsKey("Thresh")) { $PyArgs += ("--thresh", $Thresh) }
    if ($Gpu) { $PyArgs += "--gpu" }
    if ($Provider) { $PyArgs += @('--provider', $Provider) }
    $PyArgs += @('--gpu-index', "$GpuIndex", '--directml-device-index', "$DirectMlDeviceIndex")
    $PyArgs += @('--ncnn-precision', $NcnnPrecision)
    if ($TaggerParameters.ContainsKey('NcnnPartSizeMiB')) { $PyArgs += @('--ncnn-part-size-mib', "$NcnnPartSizeMiB") }
    if ($TaggerParameters.ContainsKey('WebGpuDeviceIndex')) { $PyArgs += @('--webgpu-device-index', "$WebGpuDeviceIndex") }
    if ($TargetVendor) { $PyArgs += @('--target-vendor', $TargetVendor) }
    if ($OpenVinoDevice) { $PyArgs += @('--openvino-device', $OpenVinoDevice) }
    if ($TensorRtLibDir) { $PyArgs += @('--tensorrt-lib-dir', $TensorRtLibDir) }
    if ($TaggerParameters.ContainsKey('BatchSize')) { $PyArgs += ("--batch-size", $BatchSize) }
    if ($TaggerParameters.ContainsKey('IoWorkers')) { $PyArgs += ("--io-workers", $IoWorkers) }
    if ($LowMemory) { $PyArgs += '--low-memory' }
    if ($TaggerParameters.ContainsKey('ModelProfile')) { $PyArgs += ("--model-profile", $ModelProfile) }
    if ($TaggerParameters.ContainsKey('ModelRepo')) { $PyArgs += ("--model-repo", $ModelRepo) }
    if ($TaggerParameters.ContainsKey('ModelFile')) { $PyArgs += ("--model-file", $ModelFile) }
    if ($TaggerParameters.ContainsKey('TagsFile')) { $PyArgs += ("--tags-file", $TagsFile) }
    if ($Force) { $PyArgs += "--force" }
    if ($TaggerParameters.ContainsKey('SensitiveSplitMode')) { $PyArgs += ("--sensitive-split-mode", $SensitiveSplitMode) }
    if ($RecordRatio) { $PyArgs += "--record-ratio" }
    if ($NoRecordRatio) { $PyArgs += "--no-record-ratio" }

    if ($HostIP) { $PyArgs += ("--host", $HostIP) }
    if ($ClientUploadMode) { $PyArgs += @('--client-upload-mode', $ClientUploadMode) }
    if ($Port) { $PyArgs += ("--port", $Port) }

    # Old Params
    if ($TaggerParameters.ContainsKey('RatingThresh')) { $PyArgs += ("--rating-thresh", $RatingThresh) }
    if ($IgnoreSensitive) { $PyArgs += "--ignore-sensitive" }

    # 最後にパス
    if ($RemainingArgs) { $PyArgs += $RemainingArgs }
    if ($Probe) { $PyArgs += "--probe-provider" }
    if ($Path) { $PyArgs += $Path }

    return $PyArgs
}
#endregion

#region Execution mode
if ($Mode) {
    $SelectedModes = @()
    if ($Server) { $SelectedModes += 'Server' }
    if ($Client) { $SelectedModes += 'Client' }
    if ($Login) { $SelectedModes += 'Login' }
    if ($SelectedModes.Count -gt 1 -or ($SelectedModes.Count -eq 1 -and $Mode -ne $SelectedModes[0])) {
        throw '-Modeとモードスイッチの指定が矛盾しています。'
    }
    $Server = $Mode -eq 'Server'
    $Client = $Mode -eq 'Client'
    $Login = $Mode -eq 'Login'
    $Probe = $Mode -eq 'Probe'
}
    if (@($Server, $Client, $Login | Where-Object { $_ }).Count -gt 1) {
    throw '-Server / -Client / -Loginは同時に指定できません。'
}
if ($Wsl) {
    if ($WebGpu) {
        if ($Provider -and $Provider -ne 'webgpu') { throw '-WebGpu conflicts with -Provider' }
        $Provider = 'webgpu'
    }
    if ($Provider -eq 'directml' -or $PSBoundParameters.ContainsKey('DirectMlDeviceIndex')) {
        throw 'DirectMLはLinuxコンテナ非対応です。-Wslを付けずに実行してください。'
    }
    $SetupArgs = @{
        Action = $WslAction; Image = $WslImage; BaseImage = $WslBaseImage
        WorkspaceVolume = $WslWorkspaceVolume; ContainerName = $WslContainerName
        PublishAddress = $WslPublishAddress; DataPath = $WslDataPath
        GpuRuntimePath = $WslGpuRuntimePath; Interactive = $WslInteractive
    }
    $ApplicationArgs = @(Get-TaggerArguments)
    # DirectML index is a Windows-only default, not an application choice in WSL.
    $Index = [Array]::IndexOf($ApplicationArgs, '--directml-device-index')
    if ($Index -ge 0) {
        $ApplicationArgs = @($ApplicationArgs[0..($Index - 1)]) + @($ApplicationArgs[($Index + 2)..($ApplicationArgs.Count - 1)])
    }
    if (($Login) -or ($RemainingArgs -contains '--login')) { $ApplicationArgs = @('--login') }
    elseif (-not $Path -and -not $Server -and -not $Client -and -not $Probe) { $ApplicationArgs = @('--gen-config') }
    if ($Mode -eq 'Server' -or $Server -or $Client) {
        if (-not $Port) { $Port = 5000 }
    }
    $SetupArgs.ApplicationArgs = $ApplicationArgs
    $SetupArgs.Path = $Path
    $SetupArgs.Port = $Port
    $SetupArgs.Server = $Server
    $SetupArgs.Client = $Client
    $SetupArgs.HostIP = $HostIP
    & (Join-Path $PSScriptRoot 'setup_tagger_wsl.ps1') @SetupArgs
    exit $LASTEXITCODE
}
#endregion

#region Environment Setup
function Initialize-StoragePaths {
    if (-not $IsWindowsOS) {
        $TemporaryDirectory = '/tmp'
        if (-not (Test-Path -LiteralPath $TemporaryDirectory -PathType Container)) {
            throw '一時フォルダ /tmp を使用できません。'
        }
        $ProbeFile = Join-Path $TemporaryDirectory ('.dbv4-write-' + [guid]::NewGuid().ToString('N'))
        try {
            [IO.File]::WriteAllText($ProbeFile, '')
        }
        catch {
            throw '一時フォルダ /tmp を使用できません。'
        }
        finally {
            Remove-Item -LiteralPath $ProbeFile -Force -ErrorAction SilentlyContinue
        }
        $env:TMPDIR = $TemporaryDirectory
        $env:TMP = $TemporaryDirectory
        $env:TEMP = $TemporaryDirectory
    }

    $env:DBV4_DATA_DIR = $PortableDataDir
    $env:HF_HOME = Join-Path $PortableDataDir "huggingface"
    $env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
    $env:HF_XET_CACHE = Join-Path $env:HF_HOME "xet"
    $env:HF_TOKEN_PATH = Join-Path $env:HF_HOME "token"
    $env:PIP_CACHE_DIR = Join-Path $PortableDataDir "pip-cache"
    $env:TENSORRT_ENGINE_CACHE_DIR = Join-Path $PortableDataDir "tensorrt-engine-cache"
    foreach ($PortableDirectory in @(
        $env:HF_HOME,
        $env:HF_HUB_CACHE,
        $env:HF_XET_CACHE,
        $env:PIP_CACHE_DIR,
        $env:TENSORRT_ENGINE_CACHE_DIR,
        (Join-Path $PortableDataDir "runtime")
    )) {
        try {
            New-Item -ItemType Directory -Path $PortableDirectory -Force | Out-Null
        }
        catch {
            throw "リポジトリ内データディレクトリを作成できません: $PortableDataDir"
        }
    }
    Write-Host "[INFO] ポータブルデータ保存先: $PortableDataDir"
}
Initialize-StoragePaths

function Find-SupportedPython {
    param ([bool]$Windows)
    $Candidates = if ($Windows) {
        @('python', 'python3.13', 'python3.12', 'python3.11', 'python3.10')
    }
    else {
        @('python3', 'python3.13', 'python3.12', 'python3.11', 'python3.10')
    }
    foreach ($Candidate in $Candidates) {
        if (-not (Get-Command $Candidate -ErrorAction SilentlyContinue)) { continue }
        $Version = & $Candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $Version) { continue }
        $Parts = "$Version".Trim().Split('.')
        if ($Parts.Count -lt 2) { continue }
        if ([int]$Parts[0] -eq 3 -and [int]$Parts[1] -le 13) { return $Candidate }
    }
    return $null
}

function Get-BackendMode {
    param ([string]$SelectedProvider)
    switch ($SelectedProvider) {
        'tensorrt' { return 'nvidia' }
        'cuda' { return 'nvidia' }
        'intel' { return 'intel' }
        'migraphx' { return 'amd' }
        'rocm' { return 'amd' }
        'webgpu' { return 'webgpu' }
        'ncnn' { return 'ncnn' }
        'directml' { return 'directml' }
        default { return 'cpu' }
    }
}

function Get-VenvName {
    param ([string]$SelectedProvider, [string]$BackendMode, [bool]$IsClient, [bool]$Windows)
    if ($IsClient) { return 'venv_client' }
    if ($Windows) {
        if ($SelectedProvider) { return "venv_$SelectedProvider" }
        if ($BackendMode -eq 'directml') { return 'venv_directml' }
        return 'venv_std'
    }
    switch ($SelectedProvider) {
        'cpu' { return 'venv_std' }
        'cuda' { return 'venv_gpu' }
        'tensorrt' { return 'venv_gpu' }
        'intel' { return 'venv_intel' }
        'webgpu' { return 'venv_webgpu' }
        'ncnn' { return 'venv_ncnn' }
        'migraphx' { return 'venv_migraphx' }
        'rocm' { return 'venv_rocm' }
    }
    switch ($BackendMode) {
        'amd' { return 'venv_amd' }
        'nvidia' { return 'venv_gpu' }
        'intel' { return 'venv_intel' }
        'webgpu' { return 'venv_webgpu' }
        'ncnn' { return 'venv_ncnn' }
        default { return 'venv_std' }
    }
}

function Prepare-Environment {
    param ([bool]$UseGpu, [bool]$IsClient, [string]$SelectedProvider, [string]$BackendMode)
    if (-not $BackendMode) {
        $BackendMode = if ($IsClient) { 'client' } else { Get-BackendMode $SelectedProvider }
    }
    $VenvName = Get-VenvName -SelectedProvider $SelectedProvider -BackendMode $BackendMode -IsClient $IsClient -Windows $IsWindowsOS
    $TargetVenv = Join-Path $ScriptDir $VenvName
    $EnvName = if ($IsClient) { "Client (軽量)" } else { $VenvName }
    if ($IsWindowsOS -and -not $IsClient -and -not $SelectedProvider) {
        $EnvName = if ($BackendMode -eq 'directml' -and $UseGpu) { "GPU (DirectML)" } else { "Standard (CPU)" }
    }

    Write-Host "[INFO] 環境確認: $EnvName" -ForegroundColor Cyan
    if (Test-Path $TargetVenv) {
        $VenvPy = if ($IsWindowsOS) { Join-Path $TargetVenv "Scripts/python.exe" } else { Join-Path $TargetVenv "bin/python" }
        $verMinor = $null
        if (Test-Path -LiteralPath $VenvPy -PathType Leaf) {
            $verMinor = & $VenvPy -c "import sys; print(sys.version_info.minor)" 2>$null
        }
        if ($LASTEXITCODE -ne 0 -or "$verMinor" -notmatch '^\d+$' -or [int]$verMinor -ge 14) {
            Write-Host "  -> 既存環境が PyPI非対応の Python 3.$verMinor です。再作成します..." -ForegroundColor Yellow
            Remove-Item -Recurse -Force $TargetVenv
        }
    }
    if (-not (Test-Path $TargetVenv)) {
        Write-Host "  -> 仮想環境を作成中..." -ForegroundColor Yellow
        $PyCmd = Find-SupportedPython -Windows $IsWindowsOS
        if (-not $PyCmd) {
            Write-Host "[ERROR] onnxruntime 等のライブラリは Python 3.14 以降のビルド(wheel)がPyPI上に存在しません。"
            Write-Host "        Python 3.13 以下のバージョン (例: python3.13) をインストールしてください。"
            throw 'サポート対象のPythonが見つかりません。'
        }
        & $PyCmd -m venv $TargetVenv
        if ($LASTEXITCODE -ne 0) { throw "仮想環境の作成に失敗しました。" }
    }

    if ($IsWindowsOS) {
        $Bin = Join-Path $TargetVenv "Scripts"
        $PyEx = Join-Path $Bin "python.exe"
        $PipEx = Join-Path $Bin "pip.exe"
    }
    else {
        $Bin = Join-Path $TargetVenv "bin"
        $PyEx = Join-Path $Bin "python"
        $PipEx = Join-Path $Bin "pip"
    }

    if ($IsClient) {
        & $PyEx -c "import huggingface_hub, numpy, PIL, onnxruntime" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[INFO] Clientは既存の仮想環境を再利用します: $VenvName"
            return $PyEx
        }
    }

    Write-Host "  -> ライブラリの確認・インストールを行います..." -ForegroundColor Yellow
    & $PipEx install --upgrade pip -q 2>$null | Out-Null
    $ReqFile = Join-Path $ScriptDir "requirements.txt"

    if ($IsWindowsOS) {
        $ExtraPackages = @()
        if ($IsClient) {
            $OnnxPackage = 'onnxruntime'
        }
        else {
            switch ($SelectedProvider) {
                'cpu' { $OnnxPackage = 'onnxruntime' }
                'cuda' { $OnnxPackage = 'onnxruntime-gpu[cuda,cudnn]<1.27' }
                'tensorrt' {
                    $OnnxPackage = 'onnxruntime-gpu[cuda,cudnn]<1.27'
                    $ExtraPackages = @('tensorrt-cu12<11')
                }
                'intel' { $OnnxPackage = 'onnxruntime-openvino==1.24.1'; $ExtraPackages = @('openvino==2025.4.1') }
                'webgpu' { $OnnxPackage = 'onnxruntime'; $ExtraPackages = @('onnxruntime-ep-webgpu') }
                'ncnn' { $OnnxPackage = 'onnxruntime'; $ExtraPackages = @('ncnn') }
                'directml' { $OnnxPackage = 'onnxruntime-directml' }
                default {
                    $OnnxPackage = if ($UseGpu) { 'onnxruntime-directml' } else { 'onnxruntime' }
                }
            }
        }
        if ($OnnxPackage) {
            & $PipEx install -r $ReqFile $OnnxPackage @ExtraPackages -q | Out-Null
        }
        else {
            & $PipEx install -r $ReqFile -q | Out-Null
        }
        if ($LASTEXITCODE -ne 0) { throw "依存パッケージのインストールに失敗しました。" }
        return $PyEx
    }

    # Linux: 現行 run_tagger.sh のバックエンド別インストールを再現する
    switch ($BackendMode) {
        'client' {
            & $PipEx install -r $ReqFile onnxruntime -q | Out-Null
        }
        'nvidia' {
            $Architecture = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
            if ($Architecture -eq 'Arm64') {
                Write-Host "[INFO] ARM64 (Tegra / Jetson / Switch) 環境を検出しました。"
                & $PipEx install -r $ReqFile onnxruntime-gpu -q 2>$null | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    & $PipEx install -r $ReqFile onnxruntime -q | Out-Null
                }
            }
            else {
                $NvidiaPackages = @('onnxruntime-gpu[cuda,cudnn]<1.27')
                if ($SelectedProvider -eq 'tensorrt') {
                    $NvidiaPackages += 'tensorrt-cu12<11'
                }
                & $PipEx install -r $ReqFile @NvidiaPackages -q | Out-Null
            }
        }
        'intel' {
            & $PipEx install -r $ReqFile 'onnxruntime-openvino==1.24.1' 'openvino==2025.4.1' -q | Out-Null
        }
        'webgpu' {
            & $PipEx install -r $ReqFile onnxruntime onnxruntime-ep-webgpu -q | Out-Null
        }
        'ncnn' {
            & $PipEx install -r $ReqFile onnxruntime ncnn -q | Out-Null
        }
        'amd' {
            $FindLinks = @(
                '-f', 'https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4/',
                '-f', 'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/'
            )
            if ($SelectedProvider -eq 'migraphx') {
                & $PipEx install -r $ReqFile onnxruntime-migraphx @FindLinks -q | Out-Null
            }
            elseif ($SelectedProvider -eq 'rocm') {
                & $PipEx install -r $ReqFile onnxruntime-rocm @FindLinks -q | Out-Null
            }
            else {
                & $PipEx install -r $ReqFile onnxruntime-rocm @FindLinks -q 2>$null | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    & $PipEx install -r $ReqFile onnxruntime-migraphx @FindLinks -q | Out-Null
                }
            }
            if ($LASTEXITCODE -ne 0) { throw "AMDライブラリのインストールに失敗しました。" }
            # Ubuntu等の新しいLinux環境では実行可能スタックのフラグが原因でロードエラーになるため解除する
            $SoFile = Get-ChildItem -Path $TargetVenv -Recurse -Filter 'onnxruntime_pybind11_state.so' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($SoFile) {
                if (Get-Command execstack -ErrorAction SilentlyContinue) {
                    & execstack -c $SoFile.FullName
                }
                elseif (Get-Command patchelf -ErrorAction SilentlyContinue) {
                    & patchelf --clear-execstack $SoFile.FullName
                }
                else {
                    Write-Host "[ERROR] セキュリティ制約の回避に必要な execstack または patchelf が見つかりません。"
                    Write-Host "        sudo apt install patchelf を実行してから再度お試しください。"
                    throw "execstack/patchelf が見つかりません。"
                }
            }
        }
        default {
            & $PipEx install -r $ReqFile onnxruntime -q | Out-Null
        }
    }
    if ($LASTEXITCODE -ne 0) { throw "依存パッケージのインストールに失敗しました。" }
    return $PyEx
}

function Get-LinuxGpuVendor {
    try {
        if (Test-Path -LiteralPath '/proc/device-tree/model') {
            $Model = ([IO.File]::ReadAllText('/proc/device-tree/model')).Replace("`0", '')
            if ($Model -match 'Nintendo Switch') { return 'switch' }
        }
    }
    catch {}
    try {
        if (Test-Path -LiteralPath '/sys/devices/virtual/dmi/id/product_name') {
            $ProductName = [IO.File]::ReadAllText('/sys/devices/virtual/dmi/id/product_name')
            if ($ProductName -match 'PlayStation.?4|PS4') { return 'ps4' }
        }
    }
    catch {}
    # Tegra SoC (Jetson 等) の検出
    if ((Test-Path -LiteralPath '/dev/nvhost-gpu') -or (Test-Path -LiteralPath '/dev/nvhost-ctrl-gpu') -or
        (Test-Path -LiteralPath '/etc/nv_tegra_release') -or (Test-Path -LiteralPath '/usr/lib/aarch64-linux-gnu/tegra')) {
        return 'nvidia'
    }

    $LspciOutput = ''
    if (Get-Command lspci -ErrorAction SilentlyContinue) {
        $LspciOutput = (& lspci 2>$null | Select-String -Pattern 'VGA|3D|Display' | Out-String).ToLowerInvariant()
    }
    if ($LspciOutput -match 'nvidia') {
        return 'nvidia'
    }
    if ($LspciOutput -match 'intel') {
        return 'intel'
    }
    if ($LspciOutput -match 'amd|advanced micro devices|radeon') {
        if ((Get-Command lspci -ErrorAction SilentlyContinue) -and ((& lspci -nn 2>$null | Out-String) -match '1002:15e7')) {
            return 'amd_webgpu'
        }
        if (Get-Command rocminfo -ErrorAction SilentlyContinue) {
            $RocmInfo = (& rocminfo 2>$null | Out-String)
            $ArchMatch = [regex]::Match($RocmInfo, 'gfx[0-9a-f]+')
            if ($ArchMatch.Success -and $ArchMatch.Value -eq 'gfx90c') {
                return 'amd_unsupported'
            }
        }
        return 'amd'
    }
    return 'none'
}

function Test-RocmAvailable {
    if (Get-Command rocminfo -ErrorAction SilentlyContinue) { return $true }
    if (Test-Path -LiteralPath '/opt/rocm') { return $true }
    foreach ($Venv in @('venv_migraphx', 'venv_rocm', 'venv_amd')) {
        if (Test-Path -LiteralPath (Join-Path $ScriptDir "$Venv/bin/python")) { return $true }
    }
    if (Get-Command ldconfig -ErrorAction SilentlyContinue) {
        if ((& ldconfig -p 2>$null | Out-String) -match 'libamdhip64') { return $true }
    }
    return $false
}

function Get-AutoCandidates {
    param ([string]$Vendor, [bool]$IsWindowsOS, [bool]$RocmAvailable)
    if ($IsWindowsOS) {
        switch ($Vendor) {
            'nvidia' { return @('tensorrt', 'cuda', 'webgpu', 'ncnn', 'cpu') }
            'amd' { return @('directml', 'webgpu', 'ncnn', 'cpu') }
            'intel' { return @('intel', 'webgpu', 'ncnn', 'cpu') }
            default { return @('directml', 'webgpu', 'ncnn', 'cpu') }
        }
    }
    switch ($Vendor) {
        'nvidia' { return @('tensorrt', 'cuda', 'webgpu', 'ncnn', 'cpu') }
        'intel' { return @('intel', 'webgpu', 'ncnn', 'cpu') }
        'amd' {
            if ($RocmAvailable) { return @('migraphx', 'rocm', 'webgpu', 'ncnn', 'cpu') }
            return @('webgpu', 'ncnn', 'cpu')
        }
        default { return @('webgpu', 'ncnn', 'cpu') }
    }
}

function Resolve-AutoProvider {
    if (-not $IsWindowsOS) {
        $Vendor = Get-LinuxGpuVendor
        $RocmAvailable = $false
        if ($Vendor -eq 'amd') { $RocmAvailable = Test-RocmAvailable }
        Write-Host "[INFO] GPUベンダーを検出しました: $Vendor" -ForegroundColor Cyan
        return @{
            Candidates = @(Get-AutoCandidates -Vendor $Vendor -IsWindowsOS $false -RocmAvailable $RocmAvailable)
            Vendor = $Vendor
        }
    }

    $Names = @()
    try {
        $Names = @(Get-CimInstance Win32_VideoController -ErrorAction Stop | ForEach-Object { $_.Name })
    }
    catch {
        $Names = @(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Video\*\0000' `
            -ErrorAction SilentlyContinue | ForEach-Object { $_.DriverDesc } | Where-Object { $_ })
        if (-not $Names) {
            Write-Warning "GPU製造元を取得できないため、互換性を優先してDirectMLを使用します。"
            return @{ Candidates = @(Get-AutoCandidates -Vendor 'unknown' -IsWindowsOS $true -RocmAvailable $false); Vendor = $null }
        }
    }

    $JoinedNames = $Names -join ' / '
    if ($Names | Where-Object { $_ -match 'NVIDIA' }) {
        Write-Host "[INFO] NVIDIA GPUを検出しました。TensorRTを最優先で確認します: $JoinedNames" -ForegroundColor Cyan
        return @{ Candidates = @(Get-AutoCandidates -Vendor 'nvidia' -IsWindowsOS $true -RocmAvailable $false); Vendor = 'nvidia' }
    }
    if ($Names | Where-Object { $_ -match 'AMD|Radeon|Advanced Micro Devices' }) {
        Write-Host "[INFO] AMD GPUを検出しました。DirectMLを自動選択します: $JoinedNames" -ForegroundColor Cyan
        return @{ Candidates = @(Get-AutoCandidates -Vendor 'amd' -IsWindowsOS $true -RocmAvailable $false); Vendor = 'amd' }
    }
    if ($Names | Where-Object { $_ -match 'Intel' }) {
        Write-Host "[INFO] Intel GPUを検出しました。OpenVINOを自動選択します: $JoinedNames" -ForegroundColor Cyan
        return @{ Candidates = @(Get-AutoCandidates -Vendor 'intel' -IsWindowsOS $true -RocmAvailable $false); Vendor = 'intel' }
    }

    Write-Warning "対応GPUを識別できないため、互換性を優先してDirectMLを使用します: $JoinedNames"
    return @{ Candidates = @(Get-AutoCandidates -Vendor 'unknown' -IsWindowsOS $true -RocmAvailable $false); Vendor = $null }
}

function Add-LibrarySearchPath {
    param ([string]$PathToAdd)
    if (-not $PathToAdd) { return }
    if ($env:LD_LIBRARY_PATH) {
        $env:LD_LIBRARY_PATH = "${PathToAdd}:$env:LD_LIBRARY_PATH"
    }
    else {
        $env:LD_LIBRARY_PATH = $PathToAdd
    }
}

function Prepare-BackendEnvironment {
    param ([string]$BackendMode, [string]$VenvDir, [string]$TensorRtLibDirArg, [string]$DetectedVendor)
    if ($IsWindowsOS) { return }
    $VenvPy = Join-Path $VenvDir 'bin/python'

    if ($TensorRtLibDirArg) {
        $env:TENSORRT_LIB_DIR = $TensorRtLibDirArg
    }
    if ($BackendMode -eq 'intel') {
        $OpenVinoLibs = & $VenvPy -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("openvino").origin).parent / "libs")'
        if ($LASTEXITCODE -ne 0) { throw 'OpenVINOライブラリの場所を取得できません。' }
        Add-LibrarySearchPath "$OpenVinoLibs".Trim()
    }
    if ($BackendMode -eq 'nvidia') {
        if ($env:TENSORRT_LIB_DIR) {
            Add-LibrarySearchPath $env:TENSORRT_LIB_DIR
        }
        $NvidiaSiteScript = @'
import site, os
paths = ["/usr/local/cuda/lib64", "/usr/local/nvidia/lib64", "/usr/lib/aarch64-linux-gnu/tegra"]
[paths.append(root) for p in site.getsitepackages() if os.path.exists(p) for root, dirs, files in os.walk(p) if ("nvidia" in root or "tensorrt" in root) and any(f.endswith(".so") or ".so." in f for f in files)]
print(":".join(list(dict.fromkeys([p for p in paths if os.path.exists(p)]))))
'@
        $ExtraLdPaths = & $VenvPy -c $NvidiaSiteScript 2>$null
        if ($ExtraLdPaths) { Add-LibrarySearchPath "$ExtraLdPaths".Trim() }
    }
    elseif ($BackendMode -eq 'amd') {
        $RocmSiteScript = @'
import os, glob, site, sys
vdir = sys.argv[1]
cdir = os.path.join(vdir, "lib", "rocm_compat") if vdir else ""
if cdir:
    os.makedirs(cdir, exist_ok=True)
    sdirs = ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/lib", "/opt/rocm/lib", "/opt/rocm/lib64"]
    fallback_src = None
    for sdir in sdirs:
        m = glob.glob(os.path.join(sdir, "libamdhip64.so*")) or glob.glob(os.path.join(sdir, "libhsa-runtime64.so*"))
        if m:
            m.sort(key=len)
            fallback_src = m[0]
            break
    known_targets = [
        "librocm_smi64.so", "libroctracer64.so", "libroctx64.so", "libamdhip64.so",
        "librocblas.so", "libhsa-runtime64.so", "libMIOpen.so", "libmigraphx_c.so",
        "librocsolver.so", "librocsparse.so", "librocrand.so", "librccl.so", "libamd_comgr.so"
    ]
    prefixes = ("libroc", "libamd", "libhsa", "libMIOpen", "libmigraphx", "librccl", "libhip")
    bases = set(known_targets)
    for sdir in sdirs:
        if os.path.exists(sdir):
            try:
                for fname in os.listdir(sdir):
                    if fname.startswith(prefixes) and (".so" in fname):
                        base = fname.split(".so")[0] + ".so"
                        bases.add(base)
            except Exception:
                pass
    for lbase in bases:
        fsrc = None
        for sdir in sdirs:
            matches = glob.glob(os.path.join(sdir, lbase + "*"))
            if matches:
                matches.sort(key=len)
                fsrc = matches[0]
                break
        if not fsrc:
            fsrc = fallback_src
        if fsrc:
            lpath = os.path.join(cdir, lbase)
            if not os.path.exists(lpath):
                try:
                    os.symlink(fsrc, lpath)
                except Exception:
                    pass
            for ver in range(1, 8):
                vname = f"{lbase}.{ver}"
                lpath = os.path.join(cdir, vname)
                if not os.path.exists(lpath):
                    try:
                        os.symlink(fsrc, lpath)
                    except Exception:
                        pass
paths = [cdir] if cdir else []
paths.extend(["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/lib", "/opt/rocm/lib", "/opt/rocm/migraphx/lib", "/opt/rocm/lib64", "/opt/rocm/hsa/lib"])
for p in site.getsitepackages():
    if os.path.exists(p):
        for root, dirs, files in os.walk(p):
            if any(f.startswith(("libmigraphx", "libamd", "libhsa", "libroc", "libonnxruntime")) for f in files):
                paths.append(root)
print(":".join(list(dict.fromkeys([p for p in paths if p and os.path.exists(p)]))))
'@
        $ExtraLdPaths = & $VenvPy -c $RocmSiteScript $VenvDir 2>$null
        if ($ExtraLdPaths) { Add-LibrarySearchPath "$ExtraLdPaths".Trim() }
        if (-not $env:HSA_OVERRIDE_GFX_VERSION) {
            if (Get-Command rocminfo -ErrorAction SilentlyContinue) {
                $RocmInfo = (& rocminfo 2>$null | Out-String)
                $ArchMatch = [regex]::Match($RocmInfo, 'gfx90[0-9a-f]+')
                if ($ArchMatch.Success -and $ArchMatch.Value -eq 'gfx906') {
                    $env:HSA_OVERRIDE_GFX_VERSION = '9.0.6'
                }
                else {
                    $env:HSA_OVERRIDE_GFX_VERSION = '9.0.0'
                }
            }
            else {
                $env:HSA_OVERRIDE_GFX_VERSION = '9.0.0'
            }
            Write-Host "[INFO] AMD GPU用環境変数を自動設定しました: HSA_OVERRIDE_GFX_VERSION=$env:HSA_OVERRIDE_GFX_VERSION"
        }
        $env:HSA_ENABLE_SDMA = '0'
        Write-Host "[INFO] AMD iGPU/APU コアダンプ回避設定を適用しました: HSA_ENABLE_SDMA=0"
    }

    if (($BackendMode -in @('amd', 'webgpu', 'ncnn')) -and
        ($DetectedVendor -like 'amd*' -or $BackendMode -eq 'amd')) {
        $RadvFlags = @()
        if ($env:RADV_DEBUG) {
            $RadvFlags = @($env:RADV_DEBUG.Split(',') | Where-Object { $_ })
        }
        if ($RadvFlags -notcontains 'syncshaders') {
            $RadvFlags += 'syncshaders'
            $env:RADV_DEBUG = ($RadvFlags -join ',')
            Write-Host '[INFO] AMD Vulkan: RADV_DEBUG=syncshaders を設定しました。'
        }
    }
}

function Invoke-AutoProvider {
    param ([hashtable]$Selection, [string[]]$ApplicationArgs)
    $DetectedVendor = $Selection.Vendor
    foreach ($Candidate in $Selection.Candidates) {
        Write-Host "[INFO] 自動Provider候補を検証します: $Candidate" -ForegroundColor Cyan
        $Mode = Get-BackendMode $Candidate
        $VenvName = Get-VenvName -SelectedProvider $Candidate -BackendMode $Mode -IsClient $false -Windows $IsWindowsOS
        $VenvDir = Join-Path $ScriptDir $VenvName
        try {
            $CandidatePython = Prepare-Environment -UseGpu ($Candidate -ne 'cpu') -IsClient $false `
                -SelectedProvider $Candidate -BackendMode $Mode
        }
        catch {
            Write-Warning "${Candidate}の環境を準備できませんでした: $($_.Exception.Message)"
            continue
        }

        $ReadyFile = Join-Path ([IO.Path]::GetTempPath()) ('dbv4-provider-' + [guid]::NewGuid().ToString('N'))
        $ProbeArgs = @($PythonScript) + @($ApplicationArgs) +
            @('--provider', $Candidate, '--auto-provider-ready-file', $ReadyFile)
        if ($Candidate -ne 'cpu') {
            if ($ProbeArgs -notcontains '--gpu') { $ProbeArgs += '--gpu' }
        }
        else {
            $ProbeArgs += @('--io-workers', '0')
        }
        if ($Candidate -eq 'webgpu' -and $DetectedVendor -and $DetectedVendor -ne 'none') {
            $TargetVendor = $null
            if ($DetectedVendor -like 'amd*' -or $DetectedVendor -eq 'ps4') { $TargetVendor = 'amd' }
            elseif ($DetectedVendor -eq 'intel') { $TargetVendor = 'intel' }
            elseif ($DetectedVendor -eq 'nvidia' -or $DetectedVendor -eq 'switch') { $TargetVendor = 'nvidia' }
            if ($TargetVendor) { $ProbeArgs += @('--target-vendor', $TargetVendor) }
        }
        try {
            Prepare-BackendEnvironment -BackendMode $Mode -VenvDir $VenvDir `
                -TensorRtLibDirArg $TensorRtLibDir -DetectedVendor $DetectedVendor
        }
        catch {
            Write-Warning "${Candidate}の環境変数を準備できませんでした: $($_.Exception.Message)"
            continue
        }

        & $CandidatePython @ProbeArgs
        $Result = $LASTEXITCODE
        $Ready = Test-Path -LiteralPath $ReadyFile
        Remove-Item -LiteralPath $ReadyFile -Force -ErrorAction SilentlyContinue
        if ($Ready) {
            return $Result
        }
        if ($Result -ge 128) {
            return $Result
        }
        if ($Candidate -eq 'tensorrt' -and $IsWindowsOS -and
            (Test-ProviderAvailability -PythonExecutable $CandidatePython -SelectedProvider 'cuda' -Vendor $null)) {
            Show-TensorRtInstallInstructions
        }
        Write-Warning "${Candidate}の起動検証に失敗しました。"
    }
    Write-Warning '利用可能なProviderがありません。'
    return 1
}

function Test-ProviderAvailability {
    param ([string]$PythonExecutable, [string]$SelectedProvider, [string]$Vendor)

    switch ($SelectedProvider) {
        'cpu' { return $true }
        'cuda' {
            & $PythonExecutable -c "import onnxruntime as ort,sys; sys.exit(0 if 'CUDAExecutionProvider' in ort.get_available_providers() else 1)" 2>$null | Out-Null
        }
        'tensorrt' {
            $ProviderCheckOutput = & $PythonExecutable -c "import sys; sys.path.insert(0,sys.argv[1]); import gpu_runtime,onnxruntime as ort; gpu_runtime.prepare_tensorrt(); sys.exit(0 if 'TensorrtExecutionProvider' in ort.get_available_providers() else 1)" $ScriptDir 2>&1
            if ($LASTEXITCODE -ne 0 -and $ProviderCheckOutput) {
                $ProviderCheckOutput | ForEach-Object { Write-Warning "TensorRT確認エラー: $_" }
            }
        }
        'intel' {
            $Device = if ($OpenVinoDevice) { $OpenVinoDevice } else { 'GPU' }
            & $PythonExecutable -c "import sys; sys.path.insert(0,sys.argv[1]); import gpu_runtime; gpu_runtime.prepare_openvino(sys.argv[2])" $ScriptDir $Device 2>$null | Out-Null
        }
        'directml' {
            & $PythonExecutable -c "import onnxruntime as ort,sys; sys.exit(0 if 'DmlExecutionProvider' in ort.get_available_providers() else 1)" 2>$null | Out-Null
        }
        'webgpu' {
            & $PythonExecutable -c "import sys; sys.path.insert(0,sys.argv[1]); import gpu_runtime,onnxruntime as ort; gpu_runtime.configure_webgpu(ort.SessionOptions(),None,sys.argv[2] or None)" $ScriptDir $Vendor 2>$null | Out-Null
        }
        'ncnn' {
            # Let the full model probe report missing Vulkan support or driver errors.
            return $true
        }
        default { return $false }
    }
    return $LASTEXITCODE -eq 0
}

function Show-TensorRtInstallInstructions {
    $RuntimeDirectory = Join-Path $PortableDataDir 'runtime'
    Write-Warning 'TensorRT 10ランタイムを自動準備できませんでした。CUDAで処理を続行します。'
    Write-Host '[案内] TensorRTを使用するには、NVIDIA TensorRT 10のWindows CUDA 12版ZIPを取得してください。' -ForegroundColor Yellow
    Write-Host '       取得先: https://developer.nvidia.com/tensorrt/download/10x' -ForegroundColor Yellow
    Write-Host "       配置先: $RuntimeDirectory\TensorRT-10.x.x.x\bin\nvinfer_10.dll" -ForegroundColor Yellow
    Write-Host '       ZIP内のTensorRT-10.x.x.xフォルダを上記runtimeフォルダへ展開してください。' -ForegroundColor Yellow
    Write-Host '       任意の場所へ展開する場合は -TensorRtLibDir <TensorRTのbinフォルダ> を指定してください。' -ForegroundColor Yellow
}
#endregion

#region Main Logic

if ($Login -or ($RemainingArgs -contains '--login')) {
    $VenvPython = $null
    $RepairPython = $null
    $Candidates = @(Get-ChildItem -Path $ScriptDir -Directory -Force | Where-Object {
        $_.Name -like 'venv_*' -or $_.Name -eq '.venv'
    } | Sort-Object Name)
    foreach ($Directory in $Candidates) {
        $RelativePython = if ($IsWindowsOS) { 'Scripts/python.exe' } else { 'bin/python' }
        $Candidate = Join-Path $Directory.FullName $RelativePython
        if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { continue }
        try {
            & $Candidate -c 'import sys' 2>$null | Out-Null
            if ($LASTEXITCODE -ne 0) { continue }
            if (-not $RepairPython) { $RepairPython = $Candidate }
            & $Candidate -m huggingface_hub.cli.hf --help 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $VenvPython = $Candidate; break }
        }
        catch { Write-Warning "起動できない環境をスキップします: $($Directory.Name)" }
    }
    if (-not $VenvPython) {
        $VenvPython = $RepairPython
        if (-not $VenvPython) {
            $BasePython = $null
            foreach ($Command in @('python', 'python3', 'py')) {
                if (-not (Get-Command $Command -ErrorAction SilentlyContinue)) { continue }
                & $Command -c 'import sys' 2>$null | Out-Null
                if ($LASTEXITCODE -eq 0) { $BasePython = $Command; break }
            }
            if (-not $BasePython) { throw 'ログイン用Pythonが見つかりません。' }
            $LoginEnvironment = Join-Path $ScriptDir 'venv_login'
            & $BasePython -m venv $LoginEnvironment
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            $RelativePython = if ($IsWindowsOS) { 'Scripts/python.exe' } else { 'bin/python' }
            $VenvPython = Join-Path $LoginEnvironment $RelativePython
        }
        & $VenvPython -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            & $VenvPython -m ensurepip --upgrade
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        & $VenvPython -m pip install --upgrade huggingface_hub
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m huggingface_hub.cli.hf --help 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Hugging Face CLIを起動できません。' }
    }
    Write-Host "[INFO] ログイン用Python: $VenvPython" -ForegroundColor Cyan
    & $VenvPython -m huggingface_hub.cli.hf auth login
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "[INFO] Hugging Faceログインが完了しました。" -ForegroundColor Green
    exit 0
}

# 引数が一つもない場合はセットアップモード
if ($PSBoundParameters.Count -eq 0 -and (-not $RemainingArgs)) {
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host "   DBV4 Tagger Universal - Setup Mode" -ForegroundColor Cyan
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host "引数が指定されなかったため、環境構築のみを行いました。"
    Write-Host "画像処理を行うには -Path オプションなどを指定してください。"
    Write-Host "使い方がわからない場合は -Help を参照するのじゃ。"

    # Config生成のために一度CPU環境で実行
    $Py = Prepare-Environment -UseGpu $false -IsClient $false
    & $Py $PythonScript --gen-config
    exit
}

# Provider選択: フラグ無しはGPU自動選択、CPUは -Provider cpu 明示時のみ
if ($WebGpu) {
    if ($Provider -and $Provider -ne 'webgpu') { throw '-WebGpu conflicts with -Provider' }
    $Provider = 'webgpu'
}
$ForcedBackends = @()
if ($ForceIntel) { $ForcedBackends += 'intel' }
if ($ForceNvidia) { $ForcedBackends += 'nvidia' }
if ($ForceAmd) { $ForcedBackends += 'amd' }
if ($ForcedBackends.Count -gt 1) { throw '-I / -N / -A は同時に指定できません。' }
if ($Provider -and $ForcedBackends.Count -gt 0) { throw '-Provider と -I / -N / -A は同時に指定できません。' }

$AutoSelection = $null
$BackendMode = $null
$Gpu = $false
if ($Provider) {
    $BackendMode = Get-BackendMode $Provider
    if ($BackendMode -eq 'directml' -and -not $IsWindowsOS) {
        throw 'DirectMLはLinuxでは使用できません。'
    }
    if ($BackendMode -eq 'amd' -and $IsWindowsOS) {
        throw 'ROCm/MIGraphXは-WslまたはLinux版で使用してください。'
    }
    $Gpu = $BackendMode -notin @('cpu', 'client')
}
elseif ($ForcedBackends.Count -eq 1) {
    switch ($ForcedBackends[0]) {
        'intel' {
            $BackendMode = 'intel'
            $Provider = 'intel'
        }
        'nvidia' {
            $BackendMode = 'nvidia'
            if ($IsWindowsOS) { $Provider = 'cuda' }
        }
        'amd' {
            if ($IsWindowsOS) { throw 'ROCm/MIGraphXは-WslまたはLinux版で使用してください。' }
            $BackendMode = 'amd'
        }
    }
    $Gpu = $true
}
if ($Client) {
    $BackendMode = 'client'
    $Gpu = $false
}
elseif (-not $BackendMode) {
    $AutoSelection = Resolve-AutoProvider
}

if ($AutoSelection) {
    $ApplicationArgs = @(Get-TaggerArguments)
    $Result = Invoke-AutoProvider -Selection $AutoSelection -ApplicationArgs $ApplicationArgs
    exit $Result
}

$ApplicationArgs = @(Get-TaggerArguments)
if ($BackendMode -eq 'cpu' -or $BackendMode -eq 'client') {
    # CPU/Clientではスレッドプールのデッドロックを防ぐため並列前処理を無効化する
    $ApplicationArgs += @('--io-workers', '0')
}
$VenvName = Get-VenvName -SelectedProvider $Provider -BackendMode $BackendMode -IsClient $Client -Windows $IsWindowsOS
$VenvDir = Join-Path $ScriptDir $VenvName
$VenvPython = Prepare-Environment -UseGpu $Gpu -IsClient $Client -SelectedProvider $Provider -BackendMode $BackendMode
$DetectedVendor = if ($IsWindowsOS) { $null } else { Get-LinuxGpuVendor }
Prepare-BackendEnvironment -BackendMode $BackendMode -VenvDir $VenvDir `
    -TensorRtLibDirArg $TensorRtLibDir -DetectedVendor $DetectedVendor

if ($IsWindowsOS -and $BackendMode -eq 'directml' -and $TargetVendor -and -not $Client) {
    $null = Prepare-Environment -UseGpu $true -IsClient $false -SelectedProvider 'webgpu'
}
if (-not $IsWindowsOS -and $BackendMode -eq 'amd' -and -not $Client) {
    & $VenvPython -c 'import onnxruntime as ort, sys; p=ort.get_available_providers(); print("[INFO] AMD providers:", p); sys.exit(0 if any(x in p for x in ("MIGraphXExecutionProvider", "ROCMExecutionProvider")) else 1)'
    if ($LASTEXITCODE -ne 0) {
        throw 'AMD ONNX Runtimeをロードできません。GPU/ROCmに適合するwheelを確認してください。'
    }
}

$PyArgs = @($PythonScript) + $ApplicationArgs

# 実行
Write-Host "[INFO] Pythonスクリプトを実行..." -ForegroundColor Green
& $VenvPython @PyArgs
exit $LASTEXITCODE

#endregion
