# MiniMax H3 FL2VA First Latent + References & Audio

生成済み H3 latent の映像トークンを次のクリップの先頭に固定する ComfyUI ノードです。参照画像を最大9枚追加でき、前のクリップの音声も latent のまま引き継げます。

## 配線

1. H3 用の CLIP と **映像用** VAE を接続します。`first_latent` には前段のサンプラーが出した完全な H3 AV latent を接続します。音声継承を使わない場合は、H3 Video VAE でエンコードした映像だけの latent も使えます。
2. `source_index` で先頭に使う**映像 latent の時間インデックス**を選びます。既定の `-1` は入力の末尾、`0` は先頭です。H3 の映像トークンは時間方向に圧縮されるため、前の動画の最終 RGB フレームと、末尾トークンを単独でデコードした画像は異なる場合があります。
3. `positive` を `BasicGuider` に、`latent` を `SamplerCustomAdvanced.latent_image` に接続します。先頭トークンを厳密に引き継ぐときは、Euler を σ=0 まで回して `denoised_output` を使います。次のクリップにも、この AV latent を直接渡せます。
4. `length` は生成するフレーム数です。H3 標準の 24 fps、5・22・39・56…フレームのグリッドに切り上げます。`locked_overlap` では、この長さに重複区間も含まれます。

## Reference Image

参照画像を1枚ずつ `ref_image_0` 以降のソケットに接続します。Qwen の `<Picture 1>` は常に First Latent のデコード画像です。例として、参照画像を2枚接続したときの番号は次のとおりです。

| 入力 | 終了画像なし | 終了画像あり |
| --- | --- | --- |
| First Latent の画像 | `<Picture 1>` | `<Picture 1>` |
| `last_frame` | — | `<Picture 2>` |
| 1枚目の参照 | `<Picture 2>` | `<Picture 3>` |
| 2枚目の参照 | `<Picture 3>` | `<Picture 4>` |

参照の順序は接続済みソケットの番号順です。`match` は生成キャンバスの面積を、`max` は短辺 2048 px を縮小の目安にします。どちらもアスペクト比を基に 32 px 単位へ丸める標準 Ref2VA の処理です。`last_frame` は FL2VA の終了キーフレームとして扱います。

標準 tokenizer と ClipProj は、空でない `minimax_ref_items` を受けると `images` を読み飛ばします。参照があるときは開始画像・任意の終了画像・参照画像を一つのリストで Qwen に渡します。DiT には開始・終了を `minimax_keyframes`、参照画像だけを `minimax_refs` として渡します。参照未接続なら旧版と同じ `images` 経路を使います。[検証した tokenizer](https://github.com/Comfy-Org/ComfyUI/blob/bc5f880dbdd43e426077f42ccec53bb577ffee9f/comfy/text_encoders/minimax.py#L169) / [DiT の条件組み立て](https://github.com/Comfy-Org/ComfyUI/blob/bc5f880dbdd43e426077f42ccec53bb577ffee9f/comfy/model_base.py#L2236) / [モデル内の配置](https://github.com/Comfy-Org/ComfyUI/blob/bc5f880dbdd43e426077f42ccec53bb577ffee9f/comfy/ldm/minimax/model.py#L370)

## 音声継承とクリップの連結

`audio_context_frames` の既定値は `0` です。値を選ぶと、前段 AV latent の**末尾**から、左右両チャンネルを一緒に取り出します。音声はデコード・再エンコードせずに引き継ぎます。`source_index` が指すのは映像だけです。

| 24 fps 換算のフレーム数 | 音声の長さ | 40 Hz の音声トークン数 |
| --- | --- | --- |
| 0 | 無効 | 0 |
| 12 | 0.50 秒 | 20 |
| 18 | 0.75 秒 | 30 |
| 24 | 1.00 秒 | 40 |

- **`locked_overlap`（既定）** は前段の末尾音声を新しい AV latent の冒頭にコピーし、その区間の音声マスクを 0 にします。例えば 39 フレーム生成・12 フレーム継承なら、サンプリングとデコードの後で映像12枚と音声0.5秒を取り除き、残り27フレーム分を前段に連結します。Trim はこの区間に生成された映像も取り除くため、固定した開始画は連結用の出力から外れます。継承区間に前段と同じ動きが必要なら、開始画の `source_index` を前段の重複区間の開始時点に合わせてください。映像の固定範囲は先頭1トークンです。
- **`past_context`** は同じ音声 latent を、新クリップの開始直前に置く音声専用キーフレームとして DiT に渡します。新しい音声は時刻0から生成され、`trim_frames` は 0 です。前段の末尾映像を `source_index=-1` で引き継ぎ、新しい動きを冒頭から使いたい場合はこちらが適しています。以前の音声をどう引き継いで鳴らすかはモデルの予測に依存します。

**MiniMax H3 Trim AV Context** には、新クリップをデコードした `images` と `audio`、生成ノードの `trim_frames` を接続します。連結用には Trim の出力を使い、次の生成用にはサンプラーの AV latent を使います。Trim は 24 fps のタイムライン上で行うので、フレーム補間や速度変更の前に接続してください。

`align_audio_to_video` は既定でオンです。H3 のクリップ全体には 40 Hz への丸めで最大約 8.33 ms の長さの差が生じます。Trim は残った映像の尺に合わせ、音声の末尾で余剰サンプルを切るか、不足分に無音を足します。最初のクリップにも `trim_frames=0` で適用すると、複数クリップをつないだときの累積ずれを抑えられます。ネイティブの音声末尾をそのまま使う場合はこの設定をオフにします。

## 動作確認

検証環境は ComfyUI `bc5f880d`、H3 映像・音声 VAE、標準 H3 tokenizer および Qwen3-VL 4B FP8 + ClipProj v3.1 です。

- 同じ `source_index`、参照なし、音声継承 0 のとき、旧版と新規版の conditioning・キーフレーム・映像と音声の latent・マスクは要素単位で一致しました。
- 96×64・39フレームで、開始・終了・参照2枚の4画像が Qwen に届きました。`match` と `max` の参照サイズと入力画像を標準 Ref2VA と比較し、一致を確認しました。
- RTX 3090、実重み `minimax_h3_hybrid_pruned_BF16`、Euler 2ステップで、12フレーム分を `locked_overlap` にしました。`denoised_output` の先頭映像と固定音声は入力に完全一致しました。通常の `output` での最大絶対差は映像が約 2.4×10⁻⁷、音声が約 1.2×10⁻⁷ です。同じ seed で参照の有無だけを切り替えると、後続映像と生成音声に変化が出ました。
- 同じ実重みで `past_context` もサンプリングし、継承音声20トークンが新クリップの音声時刻 −20 から −1 に配置されること、開始映像の固定が保たれることを確認しました。
- `minimax_h3_fl2va_pruned_f32curve.safetensors` と `minimax_h3_ref2va_bf16.safetensors` でも、同じ開始・終了・参照2枚・固定音声の条件で Euler 2ステップを完走し、`denoised_output` の固定箇所の最大絶対差はいずれも 0 でした。

この検証の対象は条件の伝達と latent の固定です。通常解像度での参照再現度、継ぎ目の画質・音質、口の動きとの自然さは未評価です。公式配布では FL2VA と Ref2VA に個別のチェックポイントが用意されています。[MiniMax H3 公式実装](https://github.com/MiniMax-AI/MiniMax-H3#local-deployment-of-h3-base)
