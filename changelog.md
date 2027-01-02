# 実装履歴

## 2027-01-02

- Intel/OpenVINOのultra動的バッチ上限を、無条件の1枚からモデル読み込み前の空きRAMによる自動判定へ変更。Linuxは`MemAvailable`（cgroup上限がある場合はその残量との小さい方）、Windowsは利用可能物理メモリを使い、swapは含めない。Iris Xe実測ピーク（batch 1で8.20GiB、batch 4で15.66GiB）に基づく固定分約6GiB＋1枚あたり約2.5GiB＋余裕4GiBを必要量とし、2枚で15GiB、4枚で20GiBの空きRAMから許可、上限8枚。空きRAMを判定できない場合は従来どおり1枚。推論の直列化と固定バッチ入力の仕様維持はそのまま、起動検証は上限内でも1枚で行い、判定結果は起動時に表示する。

## 2026-12-31

- HFトークン期限切れ時にgated repoのアクセス確認が401の`RepositoryNotFoundError`となり、Provider起動検証失敗として自動選択候補を落としていく問題を修正。401/403はアクセス拒否として同意ページ表示・強制再ログイン・再確認へ回し（404は従来どおり）、再ログイン後も駄目な場合は専用終了コード77でランチャーを停止して候補連鎖に入らせない。

## 2026-12-14

- `ncnn_backend.py`: ncnn自動選択がPS4で常駐を選べなかった予算計算を修正。統合AMD GPUではRADV報告のvisible heap予算（VRAM+GTT合計の再配分2/3）ではなくsysfsのVRAM+GTT空き合計を使い、分割実行の予算照会を仮の第1区間ロード前へ移してBOキャッシュ残留による過小評価を避け、RAM必要量の推定を実測RSSピーク基準（重み＋1,024MiB）へ改め、PS4の128MiB上限は正の分割目安にだけ適用して常駐（0）を許可した。
- PS4 Liverpoolでonnx2ncnn版ultra FP32を実測。分割なし常駐は4,248.36ms/枚（RSSピーク1,388.93MiB、VRAMピーク3,121.90MiB）、修正後の自動選択でも常駐が有効になりb1 4,258.85ms/枚・b4 4,259.48ms/枚。精度は分割実行と完全一致（CPU参照比は2026-12-09測定で最大差4.35e-6・タグ差0）。`syncshaders`無効化は無効果のため既定を維持し、fp16-storageは非有限出力で停止。詳細は`BENCHMARKS.md`と`benchmarks/ps4_resident_20261214/`へ記録。通常テスト205件（skip 31）成功。

## 2026-10-16

- `ncnn_backend.py`: 分割ストリーミング実行（`StreamingNcnnRuntimeModel`）で、次区間のparam/binを専用スレッドがGPU推論と並行して事前構築する先読みを追加。
  - 常駐は現行区間と先読み1区間の最大2区間。要求が上書きされた場合は最新要求だけをビルドし、不要になった区間Netは即時解放する。
  - `get_heap_budget()`が最大区間×2＋512MiB以上を報告し区間数が2以上の場合だけ自動有効。予算を取得できない・不足する環境は従来どおりの同期ロードで動作し、先読みした区間の構築に失敗した場合は警告を出した上でその区間だけ同期ロードへフォールバックする。
  - 区間再利用の`batch_limit=4`と自動分割128MiB上限は据え置き。PS4実機で1024MiB級常駐がGPUリセットに至った実績を踏まえた保護を維持し、先読みによるVRAM増分が約1区間分（最大242.7MiB）に収まる。
  - 区間ごとの`ncnn.Mat(tensor).clone()`を廃止し、NumPyバッファの寿命をリストで担保して借用のままextractまで保持する。アプリ終了時の`close()`で先読みスレッドの停止と先読み済みNetの解放を追加。
- `tests/test_ncnn_backend.py`: `StreamingPrefetchTests`を追加し、予算閾値による有効/無効判定、推論中に次区間の先読みが完了すること、先読み失敗時の同期フォールバック、`close()`の停止と解放を確認。既存の区間共有2件を`_prepare_streaming_state`前提へ移行。
- PS4 Liverpool（ultra FP32・分割128MiB・`RADV_DEBUG=syncshaders`）で再測定。b1は2回測定の中央値96,508.23ms/枚（単回の旧測定98,919ms/枚より約2.4%短い）、b4は1回測定で88,170.40ms/枚（旧同期ロードの単回測定86,481ms/枚と同水準）。精度は両測定とも全12,476ラベルがCPU参照の`atol=1e-4, rtol=1e-3`内（最大差2.742e-6）、採用タグ差0。VRAMピークは1,014.51（b1）／1,107.45（b4）MiB（デバイス全体値）で、ring timeout・GPU reset・OOMなし。詳細は`BENCHMARKS.md`へ記録。
- `ncnn_backend.py`: 区間Netを使い終えたら破棄せずLRU常駐させ、全区間がGPU予算（＋512MiB）と空きRAM（＋512MiB）に収まるときだけ自動有効化する全区間キャッシュを追加。
  - 実機ラダー（512／1,024／1,536／2,048／全区間2,642MiB）で、部分常駐はビルド競合が残り利得ゼロ、全区間常駐だけがビルドをゼロにして69.9秒/サイクルへ到達することを確認。常駐は「全か無か」でゲートし、収まらない環境は第1弾の先読みのみで動く。
  - 常駐済み区間は先読み要求から除外して二重常駐を防ぎ、`close()`でLRUとスロットのNetを解放する。GPUリセット実績（Issue #27）の1024MiB想定について、デバイス全体VRAM 3,211MiBまで安定動作する実測を記録（1台・1条件のため保守ゲートは維持）。
  - `StreamingPrefetchTests`へ全か無かゲートの判定（PS4型予算・RAM不足・GPU不足・予算不明）とLRU再利用・追い出し、常駐スキップ、`close()`解放のテストを追加（計159件・skip 21）。
- PS4 Liverpool実測: 全区間常駐でb1中央値69,877.77ms/枚（第1弾比−27.6%）、b4中央値69,870.40ms/枚（第1弾比−20.8%）。精度は両測定とも全12,476ラベルが許容差内（最大差2.742e-6）、採用タグ差0。VRAMピーク3,214.33MiB（デバイス全体）でもring timeout・GPU reset・OOMなし、スワップアウトほぼゼロ。詳細は`BENCHMARKS.md`へ記録。
- デフォルトのモデルプロファイルを`ultra`へ変更。新規生成される`config.json`とプロファイル未指定時の既定を`ultra`とし、既存設定ファイルの値は上書きしない。READMEの設定表とServer応答例も合わせた。
- `ExifToolWrapper`: 破損した既存XMP（`x:xmpmeta`の閉じタグ欠落、空のXMPパケットなど）を検出したら、`-XMP:all=`でXMPを作り直してから`XMP:Subject`を書き込む自動修復を追加。修復時は`[INFO] 破損したXMPを再構築して書き込みました`を1行表示し、XMP以外のメタデータ（EXIFなど）は保持する。
  - 従来は書き込み結果の`"image files updated"`文字列一致が`0 image files updated`にもマッチし、実際にはXMP解析エラーで更新されていないファイルを成功と誤判定していた。更新数を確認する判定へ変更し、`1 files unchanged`は成功として扱う。
  - ExifToolのstderrは専用スレッドで読み続けてパイプ詰まりを防ぎ、既知のXMP破損診断（`XMP format error`・`Invalid XMP`・`[minor] Empty XMP`）だけを記録して自動修復に使う。それ以外の診断は`[exiftool]`接頭辞付きで表示する。
  - ExifTool 13.59でJPEG / PNGの破損XMPを再現し、閉じタグ欠落は書き込みが`weren't updated due to errors`、空パケットは無言の`unchanged`で失敗することを確認。修復書き込みでタグ付与と警告解消、EXIF保持、60ファイル連続処理で停止しないことを確認した。
- `tests/test_runtime_compat.py`: `ExifToolXmpRecoveryTests`を追加し、更新エラー後の再構築書き込み、`0 image files updated`の非成功判定、`unchanged`の成功扱い、破損診断の抑制とフラグ経由の初回再構築、`[exiftool]`接頭辞表示を確認。既存のstderrテストは`stderr=PIPE`前提へ更新（計165件・skip 21）。READMEのXMP節へ自動修復の挙動を追記。

## 2026-10-08

- Issue #29: Intel/OpenVINOのultraを動的バッチ1枚・推論直列化に変更し、ServerからClientへバッチ上限を通知。OpenVINO向けORTグラフ最適化・CPUアリーナ・メモリパターンの無効化とLATENCY・1ストリーム設定を追加。HD Graphics 530で4枚時のスワップ増加と1枚時の出力一致を記録し、再測定スクリプトを追加。
- a13mのWindowsネイティブとWSLCコンテナでもultraの4枚バッチによるメモリ圧迫・Windowsページファイル増加を再現。変更後1枚との出力一致とホスト／コンテナ別の計測値を保存。測定スクリプトにWindowsのプロセスツリー・working set・private commit計測、GPU初期化確認、失敗／timeout時の部分記録を追加。

## 2026-10-08

- ネイティブとWSLの入り口を`run_tagger.ps1`へ統一。`-Wsl`でセットアップ・起動用の`setup_tagger_wsl.ps1`を呼び出し、処理引数の生成は共通化。独立したWSLランチャーと重複した推論オプション定義を廃止した。初回はイメージを自動構築し、`-Wsl`のみではLinux環境のセットアップを行う。

- Issue #25向けにWSL LinuxコンテナのイメージとPowerShellランチャーを追加。全GPU公開、Provider固定、Standalone / Server / Client / Login / Probe、Windows画像パスの変換、Linux仮想環境の永続化、既存モデル・認証の共有、ベンダー別ランタイムの拡張を用意。Intel Iris XeでultraのOpenVINO起動とCPU参照との確率・タグ一致を確認。GPUごとの対応条件は`WSL_CONTAINER.md`へ記録。

## 2026-09-23

- ベンチマークで追加したCUDA/cuDNN・TensorRT・OpenVINOの初期化、WebGPUのデバイス選択、DirectMLの設定を`gpu_runtime.py`へ共通化し、通常推論とServerへ適用。明示したEPが利用不可の場合や起動検証でノードを実行しない場合は停止する。
- Bash／PowerShellへEP・GPU番号・TensorRTライブラリ場所の指定を追加。CUDA 12とOpenVINOの依存パッケージを測定時の構成に合わせ、MIGraphXのロード検証、Windowsの終了コード伝播と環境分離を追加。

## 2026-09-22

- AMD Barceloの専用VRAMを4 GiBへ変更して取得可能な5モデルを再測定。512 MiB時との速度・VRAM・GTT・RAM比較を`benchmarks/amd_barcelo_4gb.md`へ記録。再起動で消えていたHugging Face認証情報がtmpfsではなくディスクへ保存されるようLinux起動経路を修正。

- Ryzen 5 7530U内蔵 Radeon Graphicsの専用VRAM 512 MiB設定で、取得可能な5モデルのWebGPU推論速度、専用VRAM、GTT、プロセスRAMを測定。生データと4 GiB再測定用スクリプトを`benchmarks/`へ保存。承認待ち2モデルとONNX未公開1モデルは理由を記録。

- Linux AMD Barcelo向けにVulkan経由のWebGPU実行経路を追加。`--gpu`でPCI 1002:15e7を自動選択し、`--webgpu`でも明示指定可能。WD14 V3の実推論・XMP書き込みとONNX RuntimeプロファイルによるWebGPUノード実行を確認。

- Linux/Bashの一時ファイルを`/tmp`へ統一。`~/.cache`がtmpfsの場合、Hugging Faceのモデルキャッシュをディスク上の`~/.local/share/huggingface`へ自動配置し、容量不足を回避する。

## 2026-09-21

- mainで導入されたPixiv整理の末端フォルダ単位処理をDBV4経路へ統合。親フォルダに子フォルダがある場合は親の画像を対象外とし、各末端フォルダをまとめて判定・移動する。

- gated metadataへのアクセスが401になった場合、対象ページを開き、保存済み認証情報があっても再ログインを促して同じ実行内で再確認するよう変更。

- `ultra`のONNX取得後にメタデータ側のgated repositoryで401になる問題に対応。モデル本体の取得前に`selected_tags.csv`へのアクセスを確認し、未ログイン時の認証と利用条件ページの案内を行う。

- Linux Intel Iris Xeで`wd14_v3`のOpenVINO推論と合成PNGへのXMP書き込みを確認。GPU.0を要求し、OpenVINO EPがactive、debugログでモデル対応と推論成功を確認。通常ログの内部診断抑制、全30件の単体テストも確認。詳細と未検証項目をREADMEに記録。`lightweight`はHugging Faceの401でモデル取得前に停止した。コード変更なし。

- Serverの`/metadata`を使い、Clientが起動時にServerのmodel IDへ対応する既知profileを自動選択するよう変更。明示profileは尊重し、metadata versionとoutput sizeを推論前に検証する。ClientはONNX本体を取得しない。

- Linux実機検証でBashセットアップ経路を修正。
  - 引数なしのCPUセットアップが既存GPU仮想環境を再利用していたため、必ず`venv_std`を作成・使用するよう修正。
  - x86_64 NVIDIA環境で`TensorRT`のCUDA 13版と`TensorRT-CUDA 12`版を重複導入していたため、ONNX Runtime用のCUDA 12版だけを導入するよう修正。
  - ONNX RuntimeがTensorRT EPを列挙しても`libnvinfer`をロードできない環境では、TensorRTを候補から外してCUDAへ直接接続するよう修正。
  - `./run_tagger.sh --login`で既存のGPU／CPU仮想環境を再利用し、Hugging Face認証だけを実行して終了するログインモードを追加。
  - Clientモードも既存仮想環境をそのまま再利用し、不要なGPU依存関係の再導入を行わないよう修正。
  - Server/Clientのprotocol、model ID、output size、metadata version不一致は画像単位skipではなく、以後の処理を即時停止するよう修正。
  - Serverへ画像名・サイズ・受信時刻・処理時間・完了状態のリクエスト単位ログを復元し、推論後にClientが切断済みの場合は`BrokenPipeError` tracebackではなく簡潔な警告を表示して稼働を継続。
  - Serverを上限付き並列リクエスト処理へ変更。既定2件、`server_workers`で同時推論数を調整可能。
  - Ubuntu 26.04.1、Python 3.13 fallback、RTX 2070 MobileでCPU/CUDA推論、XMP書き込み、保存score再利用を確認。

- DBV4移行前の既定`SmilingWolf/wd-swinv2-tagger-v3`を`wd14_v3`互換プロファイルとして復元。
  - 公式実装と同じ白背景square padding、448角Bicubic、BGR、0～255 float32前処理を追加。
  - READMEへ新モデルの検索語、metadata・入出力・精度・計算量・ライセンスの採用チェック項目を追加。
  - high代替モデルを再調査したが、balancedより高精度でEVA02より十分軽い公開ONNXがないため、EVA02は互換用の非推奨profileとして維持。
  - RTX 2070 Max-Q・DirectML・batch-size=4で公開モデルを統一測定し、測定前VRAM、常駐、ピーク、差分、ms/imgをREADMEへ記録。
  - 1B級`vit_giantopt_patch16_siglip_384.dbv4-full`を`future_1b`として予約。ONNX未公開のため、理由付きで停止する将来profileとした。

- 管理者承認制モデルのうち、現行プロファイルに対してサイズ・精度面の追加価値がある`compact_manual`（RepViT M2.3）と`medium_manual`（ConvFormer S36）を追加。
  - 未承認時の実行警告、実ファイル容量、公式評価値、VRAM概算をREADMEへ記載。
  - 未ログイン時はHugging FaceのブラウザOAuthを開始し、未承認時は対象モデルの申請・同意ページを自動表示する認証フローを追加。
  - 現行モデルまたは追加候補より精度・サイズの両面で劣る承認制モデルはプリセット対象外とした。

- ultraプロファイルのONNX取得元を`itterative/convnextv2_huge.dbv4-full-onnx`へ修正。
  - 外部重み`model.onnx_data`も取得し、metadataは元の`animetimm/convnextv2_huge.dbv4-full`から読み込む構成へ分離。
  - WindowsのHugging FaceキャッシュリンクがONNX Runtimeの外部データ検証に拒否されるため、同一ディレクトリへハードリンク（非対応時はコピー）して読み込むよう修正。
  - 既存configに誤ったultra取得元が残っている場合は自動移行。
  - 全モデルの実際のONNXファイル名と容量をHugging Face上の実ファイルから調査しREADMEへ記載。
  - DirectML・batch-size=4のVRAM目安と、ultraでピーク6,583MiBを使用した実測警告をREADMEおよび実行時表示へ追加。
  - lightweight/balanced/high/ultra/wd14_v3の実測推論時間、常駐VRAM、ピークVRAM、測定前との差分を統一条件で記録。

- DBV4移行時に抜けた既存機能の互換性を復元。
  - ClientモードはONNXモデル本体を取得せず、metadataのみを読み込むよう修正。
  - ClientのHTTPエラーは対象画像だけをスキップし、接続断時のみ全体を中断する動作を復元。
  - 画像単位の例外継続、Ctrl+C中断、モデルのbatch上限警告を復元。
  - 初回バッチ外れ値の除外、img/s、ms/imgの詳細速度統計を復元。
  - 旧configのfolder mapping fallback、config更新保存失敗時の継続、Windows UTF-8出力を復元。
  - 既知の旧DBV4 profile定義を現行モデルへ自動移行し、configのカスタムprofile選択を復元。
  - レポート生成状態と既存CLIオプションのヘルプ表示を復元。
  - HTMLレポートのR-15/R-17各5段階badgeと対応rating score表示をDBV4形式へ移行。

- Pixiv整理モードを画像フォルダ単位の一括処理へ改修。
  - 画像を含む各フォルダの全画像を先にスキャン・レーティング判定し、移動処理はスキャン完了後に実行。
  - R17以上を1枚でも含む画像フォルダは、そのフォルダ内の全画像を代表レーティングの移動先へまとめて移動。
  - R17の段階判定に使う正規表現の二重エスケープを修正。
  - 子フォルダを持つフォルダ直下の画像もスキャン対象に含めるよう修正。
  - 進捗表示に推論数・スキップ数・各速度のpostfixを復元。
  - 全画像の移動に成功して元フォルダが空になった場合は、元フォルダを削除。
  - 全画像のスキャンが完了していないフォルダは移動せず、処理途中のフォルダ移動による競合を防止。

## 2026-09-20

- DBV4 fullモデルファミリーへの推論エンジン移行。
  - DBV4用 Model Profile を追加し、lightweight / balanced / high / ultra を共通インターフェースで切り替え可能にした。
  - 初期デフォルトを animetimm/convformer_s36.dbv4-full の balanced に設定。
  - model.onnx / selected_tags.csv / preprocess.json / categories.json / thresholds.csv をモデルmetadataとして一体管理。
  - selected_tags.csv の tag-specific best_threshold を標準thresholdとして使用し、--thresh は明示overrideとして分離。
  - General / Character / Rating をmetadataから解釈し、WD14 V3の固定rating位置依存を廃止。
  - preprocess.json に基づく PadToSize / Resize / CenterCrop / Tensor化 / ImageNet Normalize のモデル固有前処理を追加。
  - Server / Client間で model_id / metadata_version / output_size / protocol version を検証。
  - Client側はモデル本体をダウンロードせず、metadataのみを取得してサーバー推論結果を利用する構成に変更。

- R-00 / R-15 / R-17 / R-18体系をDBV4へ接続。
  - R-15_0〜R-15_4、R-17_0〜R-17_4 の5段階体系を維持。
  - R-15 / R-17のseverity計算をDBV4 rating scoreへ接続。
  - DBV4 scoreをWD14 V3 scoreと同一視せず、severity calibrationを独立レイヤーとして保持。

- XMP / 再整理 / reportをDBV4対応。
  - XMPへ dbv4_model marker と4 ratingのraw score / percentageを保存。
  - 同一DBV4 model markerと4 raw scoreが揃っている場合、再推論せずrating再計算・整理できるよう変更。
  - 旧WD14 scoreだけが存在する場合はDBV4推論へフォールバック。
  - HTML reportをR-15/R-17の5段階ラベルへ対応。

- Windows / Linux / Colabの実行経路をDBV4向けに更新。
  - --model-profile をPowerShell / Bash wrapperへ追加。
  - --thresh を明示指定した場合のみDBV4標準thresholdをoverride。
  - ColabサーバーをDBV4サーバーへ更新。

- DBV4 metadata / preprocessing / input layout / output probability変換の単体テストを追加。



## 2026-09-19

- GPU/OpenVINOの内部デバッグログを通常実行時には抑制し、`run_tagger.sh --debug` 指定時のみ有効化。
  - `Inference successful` や `Model is fully supported on OpenVINO` などのOpenVINO内部診断をデバッグ用途として保持。
  - 通常実行では関連するデバッグ環境変数を解除し、NVIDIA / Intel / AMD のGPUプロバイダ診断を不用意に消さない方針を維持。

- R-15 / R-17 5段階分類の実行時エラーを修正。
  - `rating_sublevel_thresholds_5way` は5段階を4つの境界で分割するため、必要なthreshold数を4へ修正。
  - 10段階時代のR-15 / R-17説明を5段階（`_0`〜`_4`）へ整理。
- Linux + Intel OpenVINO GPU実行を明示化。
  - Intel iGPU向けの既定OpenVINOデバイスを `GPU.0` に設定。
  - OpenVINOへの要求デバイスを起動時に表示。
  - `sess.get_provider_options()` の値を実効デバイス判定に使用しないよう修正。

## 2026-09-17

- Sensitive 分割デフォルトの変更およびタグ書き込み・再推論判定の改善
  - `embed_tags_universal.py` / `README.md`: `sensitive_split_mode` のデフォルト値を 6（6分割モード）に変更。
  - `embed_tags_universal.py`: 際どさ・レーティングに関する全4項目（`general`, `sensitive`, `questionable`, `explicit`）の RAWスコア（`<rating>_score:0.XXXX`）および割合タグ（`<rating>:XX.X%`）をメタデータに一括記録するよう拡張。
  - `embed_tags_universal.py`: 4分類すべてのRAWスコアがメタデータに揃っている場合、AI推論を完全スキップしながらモデル閾値・分割モード変更に応じた全レーティングの瞬時再判定を行うロジックを実装。
  - `embed_tags_universal.py`: RAWスコア未存在ファイルの推論判定を改善。旧タグによるスキップ・フォールバックを完全廃止し、RAWスコアが無いファイルは全件確実に再推論を実行するよう修正（ファイルごとのスキップ/推論の不整合を解消）。
  - `embed_tags_universal.py`: 推論実行時のメタデータタグ書き込みロジックを修正。既存タグの有無にかかわらず、推論によって生成された最新タグ（新レーティング、RAWスコア、割合タグ）を確実に書き込むように変更（XnView 等での RAW スコア視認性を確保し、再整理の推論スキップを保証）。
  - `embed_tags_universal.py`: 既存タグ更新時に、ユーザー定義の一般タグを破壊しないよう、旧レーティング・旧スコアタグのみを除外して既存タグをマージ保持する安全処理を追加。

## 2026-09-15

- Sensitive 2/4/6分割モードおよびRAWスコア記録機能の実装
  - `embed_tags_universal.py`: `determine_sensitive_level()` 関数を追加し、`sensitive_split_mode` 設定 (2/4/6) に応じて Sensitive 強度を `sensitive_mild`/`sensitive_high` (2分割) または `sensitive_lvl1`〜`lvl4` (4分割) または `sensitive_lvl1`〜`lvl6` (6分割) へ振り分けるロジックを実装。
  - `embed_tags_universal.py`: `format_score_tags()` 関数を追加。`sensitive_score:0.XXXX` 形式の RAW スコアタグと `sensitive:XX.X%` 形式の割合タグを XMP に記録する。
  - `embed_tags_universal.py`: `--organize` 時の再整理ロジックを改修。`sensitive_score:` タグが存在する場合は RAW スコアから再計算してスキップ（AI再推論なし）。旧形式タグ (`sensitive_lvlX`, `sensitive_mild`, `sensitive_high`) のみの場合は AI 推論を再実行（4分類への縮退を防止）。
  - `embed_tags_universal.py`: CLI 引数 `--sensitive-split-mode <2|4|6>`、`--record-ratio`、`--no-record-ratio` を追加。
  - `embed_tags_universal.py`: `RATING_TAGS` に `sensitive_lvl1`〜`lvl6` を追加。`DEFAULT_CONFIG` に `sensitive_split_mode`、`sensitive_split_thresholds_4way`、`sensitive_split_thresholds_6way`、`record_rating_percentages`、`record_raw_score` を追加。
  - `make_report.py`: Sensitive 分割レベル (lvl1〜lvl6, mild, high) に対応したバッジスタイルを追加。カードにスコア情報 (`sensitive:XX.X%`) を表示。
  - `run_tagger.ps1`: `SensitiveSplitMode`、`RecordRatio`、`NoRecordRatio` パラメータを追加し、PyArgs へのパススルーを実装。
  - `run_tagger.sh`: `--sensitive-split-mode`、`--record-ratio`、`--no-record-ratio` オプションを追加。
  - `README.md`: 新設定項目 (`sensitive_split_mode` 等) と `folder_names` の `sensitive_lvl1`〜`lvl6` を追記。

- Google Colab サーバーでの Google ドライブ Tailscale 接続情報永続化 & シークレット不要再接続モードの実装
  - `run_colab_server.ipynb`: 「すべてのセルを実行 (Run All)」による全自動起動に対応。
  - 最上部に設定用フォームセルを追加し、Google ドライブ保存、ホスト名、リセット設定等を一括管理可能に変更。
  - ノートブック内のすべてのコードセルをフォーム形式で折りたたみ、画面をすっきり整理。
  - 最後の完全ログアウトセルを見直し、Google ドライブ保存モード有効時はログアウトを安全に自動スキップするガード処理を追加（次回のシークレット不要再接続を保護）。
  - `embed_tags_universal.py` / `README.md`: ドキュメントおよび接続先リストの更新。

## 2026-08-15

- Nintendo Switch (Tegra X1 / Switchroot L4T) および ARM64 環境への対応
  - `run_tagger.sh`: Tegra SoC (`/dev/nvhost-gpu`, `/etc/nv_tegra_release`, `/usr/lib/aarch64-linux-gnu/tegra` 等) の自動検出を追加し、Nintendo Switch や Jetson 等の統合 GPU 環境で NVIDIA GPU を正しく認識するように改善。
  - `run_tagger.sh`: Tegra L4T ドライバからの CUDA バージョン判定ロジックを追加。
  - `run_tagger.sh`: ARM64 (aarch64) 環境下での依存ライブラリインストール処理を最適化し、x86_64 専用パッケージによるエラーを防止。
  - `run_tagger.sh`: Tegra ドライバ格納パス (`/usr/lib/aarch64-linux-gnu/tegra`) を `LD_LIBRARY_PATH` に自動追加。
  - `embed_tags_universal.py`: ARM64 / Tegra 等で利用可能な GPU プロバイダが存在しない場合に、分かりやすい案内を出力して CPU (ARM NEON) モードへフォールバックする機能を追加。
  - `README.md`: Switchroot Ubuntu 24.04 の仕様・制限事項（CUDA 10.0 ランタイムあり、CUDA コンパイラ・cuDNN なし）と、メイン PC と連携した高速 GPU クライアント/サーバー利用方法をドキュメント化。

## 2026-08-01

- NVIDIA GPU (CUDA / TensorRT) 高速化機能の追加および動作の最適化
  - `run_tagger.sh`: システムの CUDA バージョンに合わせた `nvidia-*` ランタイムパッケージおよび ONNX Runtime 互換の `tensorrt<11` (10.x系) パッケージの自動検出・自動インストールロジックを追加。
  - `run_tagger.sh`: `LD_LIBRARY_PATH` の動的生成ロジックを改善し、`site-packages` 内の NVIDIA / TensorRT ライブラリディレクトリを正確に追加して共有ライブラリのロードエラーを解決。
  - `embed_tags_universal.py`: コンパイルを伴う ExecutionProvider (`TensorrtExecutionProvider` 等) 使用時の注意事項出力機能を追加。
  - `embed_tags_universal.py`: 実効バッチサイズに対応したダミーテンソルによる事前ウォームアップ推論（エンジン自動構築）を追加し、ウォームアップ所要時間をログ出力。
  - `embed_tags_universal.py`: 1枚目（初回バッチ）の処理時間に関する外れ値判定ロジックを組み込み、コンパイルによる遅延を選択的に除外した実効推論速度の報告、および1枚目処理時間・全体の詳細サマリー出力を追加。

## 2026-05-15 (Update 2)

- デフォルトモデルを最新のV3系 (`SmilingWolf/wd-swinv2-tagger-v3`) に変更しました。
  - `embed_tags_universal.py` の `DEFAULT_CONFIG` を更新。
- `README.md` に現在利用可能な SmilingWolf 氏のモデル一覧（V3、Large V3、V2）とそれぞれの特徴を追加しました。
- READMEの推奨モデルの記述を、最新モデルに合わせて更新しました。

## 2026-05-15

- `avif` 画像フォーマットへの対応を追加しました。
  - `embed_tags_universal.py`: `VALID_EXTS` に `.avif` を追加。PillowがAVIFを読み込めるように `pillow_avif` のインポート処理を追記。
  - `run_tagger.ps1`, `run_tagger.sh`: 環境構築時のpipインストール対象に `pillow-avif-plugin` を追加。
- パッケージインストール処理をスマート化（リファクタリング）
  - 共通ライブラリを `requirements.txt` に分離。
  - カスタムインストールロジック（`pip list` との突き合わせなど）を廃止し、pip標準の依存関係解決と `-r requirements.txt` を活用する形に変更。
- GPUの遊休時間を減らすため、バッチ推論と前処理並列化を追加しました。
  - `embed_tags_universal.py`: `--batch-size` と `--io-workers` を追加し、ローカル推論時にまとめて処理できるように変更。デフォルトでバッチサイズ 4、IO ワーカー自動計算で並列化を有効化。モデルがバッチ非対応の場合は自動で 1 にフォールバック。
  - `run_tagger.ps1`, `run_tagger.sh`, `README.md`: 新しいオプションを追記し、デフォルト値とフォールバックの説明を追加。
- モデル/タグの切り替え機能を追加しました。
  - `embed_tags_universal.py`: `--model-repo`, `--model-file`, `--tags-file` を追加し、config.json と CLI から切り替え可能に変更。
  - `run_tagger.ps1`, `run_tagger.sh`, `README.md`, `config.json`: 新しい項目とヘルプを追記。
- README に推奨モデルを追記しました。
- README にバッチ推論対応モデル（swinv2）の推奨を追記しました。
- デフォルトモデルを `SmilingWolf/wd-v1-4-swinv2-tagger-v2` に変更しました。
