# MiniMax H3 First Latent Phase Lock

ComfyUIのMiniMax H3で、前段末尾の動きを次段の冒頭に引き継ぐ生成ノードです。登録名は `MiniMaxH3FirstLatentPhaseLock` です。サンプラーの `denoised_output` を次段の `first_latent` につなぎます。参照画像、終了画像、音声履歴と既存の `MiniMax H3 Trim AV Context` を利用できます。

## 統合版のインストール

このパックは既存の `MiniMax H3 First Latent Phase Lock` と `MiniMax H3 Trim AV Context` の2ノードを登録します。内部IDはそれぞれ `MiniMaxH3FirstLatentPhaseLock`、`H3TrimAVContext` のままです。生成処理、入出力、既定値、音声継承およびTrimの処理は変更していません。

1. ComfyUI を終了します。
2. 旧 `ComfyUI-H3-First-Latent-Phase-Lock` と `ComfyUI-H3-First-Latent-AV-Reference` を `custom_nodes` の外にバックアップします（旧版の中にある Trim と登録IDが重複するため）。
3. このフォルダを `ComfyUI/custom_nodes/` に配置して再起動します。
4. 既存の Phase Lock + Trim ワークフローは配線を変えずに使用できます。旧 AV Reference ノードそのものはこの統合版には含まれません。旧 Continuity フォルダは別の登録IDのため残しても構いません。

## Trim AV Context

各クリップの映像・音声の VAE Decode 出力を `images` と `audio` に接続します。Phase Lock の `trim_frames` は同じ段の Trim に、次段の `source_tail_trim` は前段の `tail_trim_frames` に接続します。初段の `trim_frames` と最終段の `tail_trim_frames` は 0 にします。`align_audio_to_video` は既定でオンです。24 fps のフレーム補間前に適用します。

| 入力 | 内容 |
| --- | --- |
| `trim_frames` | 冒頭の削除量（0 / 12 / 18 / 24、外部入力） |
| `tail_trim_frames` | 末尾の削除量（0以上、既定0） |
| `align_audio_to_video` | 映像の尺に音声を合わせる（既定true） |

統合版は構文・クラス定義の同一性・登録およびTrimの簡易テストを確認しています。ComfyUI本体での読み込みや実モデル生成は未実施です。

## 4段ワークフロー

元の開発環境で作成された `examples/H3_FirstLatent_PhaseLock_4Clips.json`（この統合ZIPには未収録）は保存済みの `H3_FirstLatent_AV_4Clips.json` のコピーです。サンプラーのサブグラフ、モデル、LoRA強度、プロンプト、参照画像、各段のSeedを引き継ぎました。出力名は `MMH3_PhaseLock_4Clips` です。

- `source_index=-1`、`lock_window=through_selected`。H3の時間位相は `1,4,4,4,4` の繰り返しです。124Fでは末尾の2トークンが119番と120〜123番を表します（0始まり）。前段のこの2個を次段の先頭2個に直接コピーし、Noise Maskで固定します。同じ2個を時刻0からのDiT Keyframeにも渡します。出力には元の末尾位置までの動きが含まれます。
- `qwen_image=source_token`。Qwenの開始画像は119番に対応する先頭位相トークンを旧版と同じVAE処理でデコードします。この画像は元の動画全体から取り出した119番とは多少異なります。`source_frame` は元の時間文脈でデコードした119番を使います。後者では `source_frames` に未Trimのデコード済み全フレームを接続しても同じ位置を選択できます。
- `source_tail_trim` は**前段のTrimの `tail_trim_frames`** につなぎます。標準の124Fで末尾を選ぶと5です。前段の表示は0〜118番、次段の表示は元の119番相当から始まります。最終段の末尾Trimは0です。既存の `trim_frames` 出力は**同じ段のTrimの `trim_frames`** に接続します。
- `past_context=18` は未Trimの前段の音声末尾30トークンを従来どおり引き継ぎます。前段の表示と音声を5F短くするため、実際に連結した音声の切り口と履歴の終端は約208msずれます。旧設定の4Fでは約167msでした。`source_tail_trim` は提示する映像区間を決める出力です。音声履歴の範囲を移動する機能はありません。
- `opening_only / source_token` は同じ先頭位相の1個だけを固定します。標準クリップで `source_index=-1` のとき、旧AV Referenceノードの `source_index=-2` と同じ開始画像・映像条件・マスク・音声条件になります。自動Trimを外して以前と同じ末尾Trim値にすれば、旧方式と比較できます。

固定対象はサンプリング前後の**潜在値**です。別の動画としてデコードすると周辺トークンが変わるため、重複区間のRGB画素には差が生じます。任意の `source_index` は、そのトークンを含む時間グループの開始位相まで遡ります。途中を選べば `source_tail_trim` は5より大きくなる場合があります。コピーする区間より長い生成先が必要です。静止画のみを開始に使う場合は音声継承を0にし、前段動画を連結する場合だけ `source_tail_trim` を使います。

前段全体が重複する短い入力では、既存のTrimに空の動画を渡さないように前段を最低1枚残します。`locked_overlap` を選ぶと、既存の音声処理が要求する同じ段の冒頭Trim分を、前段の推奨末尾Trimから差し引きます。例えば5Fの映像重複に対して冒頭Trimが18Fなら、前段の末尾Trimは0ですが、次段の新規映像も13F省かれます。サンプルWFは `past_context` を使用します。

## インストール版の検証範囲

実ワークフローと同じHybridモデル、LoRA強度1、32B Qwen、Euler 6ステップを使用しました。192×288・39Fの固定Seed比較では、旧Continuityの開始1トークン固定・Qwenに未Trim末尾を入力した設定に対し、新方式の冒頭23フレーム間の最大隣接RGB差は10.48から6.02になりました。

832×1248・124Fの1→2段でも、サンプリング後の先頭2トークンと継承元が完全一致しました。前段の末尾5枚と次段の先頭5枚を同じ時刻同士で比べたRGB平均絶対差は1.12〜1.30（0〜255、100×144面積縮小）です。一方、2段目18番フレームで大きな画面転換が残りました。4段での赤みの改善は未確認です。音声履歴30トークンは元の値と完全一致しました。音声の聴感は未評価です。
