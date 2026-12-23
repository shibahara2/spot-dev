# 段階4: 仕上げ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 1コマンドで始まる通しのデモを、仕組みが分かる画面つきで5回中4回以上成功させ（R11、R12）、3〜5分の録画と実行手順書を付ける。

**Architecture:** 画面はブラウザの1ページにする。ROSコンテナの中の小さなサーバーが、ROSのトピックとミッションの記録（`results/<名前>_mission.jsonl`）を読み、状態を1つのJSONにまとめて配る。画面は「JSONと画像から描くだけ」にするので、保存した状態を同じページに流せば、そのまま録画の素材になる。画面はロボットに何も送らず、止まってもデモは続く。

**Tech Stack:** 段階3の構成に、ブラウザ（導入済みのGoogle Chrome）と、動画の書き出し専用のコンテナ（ffmpeg）を足す。Pythonの依存は増やさない（サーバーは標準ライブラリ、Chromeの操作は`.venv`にある`websockets`）

**Spec:** `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（対象はR11、R12、R9、5.6、5.7、6章）

## 計画前に確かめたこと（2026-12-23）

**ボタンの力。** 記録を見ると、跳ね上がりは毎回、ばねが底に着く6 N（600 N/m×10 mm）の直前で起きる。5 Nを検出してから指が止まるまで2コマ（40 ms）かかり、底に当たっている。

| 押し方 | 試した回数 | 最大の力 | 結果 |
|---|---|---|---|
| 今（0.03 m/s、5 Nで止める） | 段階3の31回の昇降 | 91.9 N | 8回で30 N超え |
| 力だけ下げる（0.03 m/s、3.5 N） | 3 | 69.3 N | 使えない |
| **遅くして下げる（0.015 m/s、4.0 N）** | 6 | **5.5 N** | 6回とも1回で点灯。1回あたり約3秒延びる |

**計器。** 「文字盤を見やすくする」という方針を先に試したが、効かなかった。48回ずつの比較:

| 変えたもの | 読み取り不可 | 採用した値の誤差 |
|---|---|---|
| 今の文字盤（描いた絵） | 9 | 最大3.2% |
| 針を太く、数字を大きく、数字を外側に、など4案（描いた絵） | 6〜10 | 最大3.2〜5.3% |
| 目盛りを粗くする、画像も大きくする、など4案（描いた絵） | 3〜7 | **最大10.3%の誤りを採用する案がある** |
| 今の写真（640×480、シミュレーター） | 9 | 平均1.28%、最大5.5% |
| 同じ写真を1024画素に拡大 | 10 | 平均0.77%、最大2.2% |
| フルHDの写真、1024画素で渡す | 7 | 平均1.08%、最大7.0% |
| 上と同じ写真で、目盛りの範囲と刻みを質問に書く（2通り） | 6〜7 | 最大7.0% |

- 読めないのは**目盛りの両端**に集中する（3 °C、4.5 A、97 °Cなど）。どの方法でも同じ値を読み違えるので、画素数ではなくVLMの読み方の限界と見る。
- 範囲の28〜80%にある28回だけを見ると、読み取り不可は今の写真で2回、フルHDで**0回**。デモの4つの値（62 °C、80 A、6.6 kV、45 °C）はすべてこの範囲に入る。
- フルHDの最大7.0%は、4.5 Aを2枚とも15 Aと読んだ1件。両端では誤った値を採用することもある。

このため、文字盤は変えず、写真をフルHDにする（依頼者の指摘: 実機の手先カメラは4Kで撮れるので、フルHDは不自然ではない）。

**そのほか**

| 確かめたこと | 結果 |
|---|---|
| 3D映像（1280×720、毎秒10枚、シミュレーション時刻）をJPEGで取り出す | 1枚88 KB。速さは実時間の0.39〜0.47倍から0.30〜0.33倍に下がる（VLMの試験と同時に測ったので参考値） |
| 今の上からのカメラ | ロボットが小さすぎる。寄りのカメラが要る |
| Chromeで画面を1枚ずつ撮る | 1920×1080で毎秒19枚。4分の動画（25枚/秒）なら約5分 |
| H.264で書き出す手段 | PCにはない。Ubuntu 24.04の`ffmpeg` 6.1をコンテナに入れる |
| `stage2/dials.py --floor 2` | **壊れている。** 2階を3.5 m上に置いた変更に追従せず、計器が写らない。Task 2で直す |

## Global Constraints

- 作業は`/home/naoki/spot`の中だけ。`~/go2-lab`と`~/robot-offload`は参照だけで、変更しない。動作中のVLMサーバー（コンテナ`llm`、ポート8080）を止めない。
- ロボット側（`nav/`、`vlm/`、`mission/`、`screen/`、`stage2/{tour,instruct}.py`、`stage3/ride.py`）に、真値もエレベーターの内部状態も渡さない。画面の自己位置は、ロボット自身の推定を出す。
- 画面には常に「シミュレーション」と表示する。VLMが同じPCにあるときは「同一PC」と出し、オフロードしたとは言わない。熱画像には「擬似」と書く。
- 画面のサーバーは`127.0.0.1`だけで待つ。APIキーを画面、ログ、結果、録画に出さない。
- VLMから応答がないときは、その場で停止して画面にエラーを出す。自動復旧や自動帰還は作らない。
- 読み取りの決まり（2枚の差が2%以内で採用、やり直しは近づいて1回）は変えない。不合格を合格に見せるためにしきい値を変えない。必要なら依頼者に相談する。
- 早送りの録画には、その間ずっと倍率を表示する。
- Isaac Sim 6.3.0.0、Python 3.12、`spotdemo-ros`のイメージを変えない。段階1〜3のコマンドは、同じ引数で動くままにする。
- シミュレーターは同時に3本まで（ドメイン43〜45）。独立した試験は並列に動かす。**R12の5回だけは、発表と同じ条件にするため1本ずつ。**

## Review Focus

1. 画面のサーバーやブラウザが途中で落ちる、開き直す → デモは続き、開き直した画面は今の状態から始まる（Task 5）
2. VLMが途中で止まる → 画面に「VLMが応答しない」と停止したことが出る。「判断中」のまま残らない（Task 4）
3. 前回の記録が残っているところで新しいデモを始める → 前回のtool履歴や報告書を出さない（Task 4、5）
4. シミュレーターが起動中に落ちる、固まる → 起動は合わせて3回まで試し、回数を結果に残す。歩き出したあとの失敗はやり直さない（Task 6）
5. 発表の途中でCtrl+Cを押す → 自分が始めたものだけを止め、`llm`と開いていたChromeには触らない（Task 6）

## 決めたこと

**画面（1920×1080、暗い背景、文字は離れて読める大きさ）**

| 場所 | 出すもの |
|---|---|
| 上の帯 | 指示文、階、シミュレーション時刻と速さ（実時間の何倍か）、「シミュレーション」 |
| 左上 | 3D映像。アームを使う間は、右下に手先カメラの映像（熱を調べる間は擬似熱画像） |
| 右上 | 地図、LiDARの点、自己位置、計画した経路、点検地点の日本語名 |
| 左下 | VLMの判断とtoolの一覧。新しいものが下。例: `検針 開閉装置1 電圧計 → 6.6 kV 正常` |
| 右下 | 推論の場所、モデル名、直前と中央値の応答時間、呼び出し回数、送信と受信の合計、トークン数 |
| 下の帯 | 今の処理と、それがどこで動いているか。右端に「VLA: 不使用」 |
| 終わったあと | 報告書を大きく表示する |

GPUの消費電力は、今のサーバー（llama.cpp）から取れないので出さない。

**今の処理**は、toolと昇降の段階から決まる文で、VLMには作らせない。

| 状態 | 文 | 場所 |
|---|---|---|
| toolの結果を受け取り、次の指示を待つ | 次の作業を判断 | VLM（推論の場所） |
| `go_to`、`return_home` | 自己位置推定、経路計画、障害物の回避 | ロボット側 |
| `read_meter` | 手先カメラで撮影し、VLMが値を読む | ロボット側 ＋ VLM |
| `check_thermal` | 熱画像の最高温度をしきい値と比べる | ロボット側 |
| `change_floor`の`call` / `board` / `choose` / `ride` / `leave` | 呼びボタンの位置を求めて押す / 扉が開いたことをLiDARで確かめて乗る / 行き先のボタンを押す / 昇降中（移動の指令を止める） / 降りて、その階の地図に切り替える | ロボット側 |
| 地図作成 | LiDARで地図を作る（SLAM）。操縦は人の代わりのプログラム | ロボット側 |

**3D映像のカメラ。** 歩くときは斜め上（水平に1.8 m、床から3.6 m）から追う。8方位のうち、ロボットまで遮る物がない方位を選び、今の方位が使える間は変えない。アームを使うときは、右横1.6 m、高さ1.5 mから寄る。かごの中では今の上からのカメラを使う。

**デモの条件（R12もこれで行う）:** 両階、`switchgear_2=92`の過熱、通路の箱（`aisle 6.5 2.5 0.8 0.8 0.8 transformer_1`）、指示は「1階と2階の計器を確認して、異常があれば報告して」。計器は通常の値。

## File Structure

| ファイル | 役割 |
|---|---|
| `spotdemo/press.py`（変更） | 押す速さと、止める力 |
| `spotdemo/camera.py`、`spotdemo/sim/{sensors,ros_io}.py`、`mission/{hand,robot}.py`（変更） | フルHDの静止画 |
| `spotdemo/viewpoint.py` | 3D映像のカメラの位置（計算だけ） |
| `screen/story.py` | ミッションの記録から、画面に出す状態を作る（ROSなし） |
| `screen/node.py` | ROSを聞き、状態と画像を配り、必要なら保存する |
| `screen/page.html` | 描くだけのページ |
| `screen/film.py`、`screen/video.py` | 早送りの区間を決める（計算だけ）、Chromeとffmpegで動画にする |
| `stage4/run.py` | `check`、`demo`、`series`、`video` |
| `docker/Dockerfile.video` | ffmpeg |
| `docs/demo-guide.md`、`docs/stage4-report.md` | 実行手順書、結果 |

### Task 1: ボタンをゆっくり押す

**Files:** Modify `spotdemo/press.py`。Test `tests/test_press.py`

**Interfaces (Produces):** `PressConfig(push_speed=0.015, force_threshold_n=4.0, timeout_s=20.0)`。ほかの値は同じ

- [ ] **Step 1: 失敗するテストを書く。** 段階3で起きたことの再現: ばねは600 N/mで、10 mmで底に着き、その先は200 kN/m。指は目標に2コマ遅れて従う

```python
def test_the_push_ends_before_the_button_reaches_its_stop():
    out = run_late(PressController(B, N), delay=2)
    assert out.max_force < 6.0 and out.deepest_m >= 0.005   # 底に当たらず、点灯する深さまで押す
```

- [ ] **Step 2:** `uv run --no-sync pytest tests/test_press.py` → 新しい1件だけが不合格 → 3つの値を変える → 全件合格。このテストが元の値でも合格するなら、テストのモデルが実際と合っていないので、先にモデルを直す
- [ ] **Step 3:** ボタン押し4通り（`hall_1`、`car_2`と、段階3の`pr1`〜`pr4`のずれ）を種301〜304で、段階0の`stage0/press.py`も並列に実行 → 全件合格、最大の力は6 N未満
- [ ] **Step 4:** `stage3/run.py ride`を種305、306、307で並列に実行 → 6回の昇降がすべて合格し、最大の力はすべて10 N未満。`press --dead-button hall_1 --expect button_failed`も合格（前回は66.2 Nで不合格）
- [ ] **Step 5:** コミット `fix: push slowly enough to stop before the button does`

### Task 2: 検針の写真をフルHDで撮る

**Files:** Modify `spotdemo/camera.py`、`spotdemo/dial.py`、`spotdemo/sim/{sensors,ros_io}.py`、`stage1/sim.py`、`mission/{hand,robot}.py`、`stage2/dials.py`。Test `tests/{test_camera,test_dial,test_robot_aim}.py`

**Interfaces (Produces):**
- `PHOTO = Camera(1920, 1080, 1649.1)`。`HAND`と同じ位置と横の画角。探す、狙う、パネル、熱、深度は`HAND`（640×480）のまま
- トピック `hand/photo/request`（`std_msgs/Empty`）と `hand/photo`（`sensor_msgs/CompressedImage`、JPEG品質95、撮った時刻つき）。シミュレーターは**頼まれたときだけ**描画する（普段はレンダープロダクトの更新を止める）
- `Hand.photo() -> tuple[np.ndarray, np.ndarray] | None`: 頼んだあとに撮られたRGB画像と、そのときの関節角。5秒来なければ`None`
- `SpotRobot.dial_photo()`は`photo()`の画像から文字盤を切り出す。`crop_dial(..., size=1024)`
- `STANDS_M = (0.42, 0.38)`。フルHDは縦の画角が狭く、0.34 mより近いと文字盤がはみ出す

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_the_photo_sees_the_same_way_as_the_hand_camera(): ...   # 同じ点への向きが両方のカメラで一致する
def test_the_whole_dial_fits_the_photo_from_every_stand(): ...   # 狙いが2 cmずれても、余白を含めて収まる
def test_a_reading_uses_two_different_full_hd_photos(): ...
def test_an_old_photo_is_not_taken_for_a_new_one(): ...          # 依頼より前の時刻の写真は使わない
def test_no_photo_gives_no_value(): ...                          # 値を作らず、理由つきで終わる
```

- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** `stage2/dials.py`を直す（2階の高さを足す、`PHOTO`を使う、`--seed`を足す）。種11で1階と2階を並列に実行。Expected: 範囲の28〜80%にある28回のうち27回以上が読め、読めた値はすべて誤差5%以内。両端の結果も記録する
- [ ] **Step 4:** `stage2/run.py meters`を種31、32、33（調整に未使用）で並列に実行 → 読めた値はすべて5%以内。読み取り不可は、中央域と両端に分けて段階2の24回と並べる。送信量も比べる
- [ ] **Step 5:** Step 3か4が満たされなければ、値や決まりを動かさず、結果を見せて相談する。満たせばコミット `feat: photograph dials in Full HD, only when asked`

### Task 3: 見せるための3D映像

**Files:** Create `spotdemo/viewpoint.py`、`tests/test_viewpoint.py`。Modify `stage1/sim.py`、`spotdemo/sim/shot.py`、`spotdemo/sim/ros_io.py`

**Interfaces (Produces):**
- `viewpoint(pose: Pose2D, boxes, arm_out: bool, in_car: bool, last: int | None) -> tuple[eye, target, int]`（座標は階の床から。最後の値は選んだ方位で、次の呼び出しの`last`に渡す）
- `sim.py --view`: `demo/view`（`CompressedImage`、1280×720、品質80）をシミュレーション時刻で毎秒10枚。`--gui`の窓も同じカメラを使う。`--view`なしのときの動きと速さは今のまま
- `Observer.jpeg(quality=80) -> bytes | None`

- [ ] **Step 1: 失敗するテストを書く。** すべての点検地点とエレベーター前で、アームを使うときのカメラが箱の中になく、ロボットまで遮る物がない。両階の地図作成の経路を10 cmごとにたどり、遮られる地点が全体の2%以下。方位は使える間は変わらない。かごの中では上からのカメラになる
- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** `--view`のあり、なしで40秒ずつを1本ずつ実行し、速さを比べる。歩行、検針、呼びボタン、かごの中の画像を目で確かめる → ロボットが画面の高さの4分の1以上に写る。速さの低下が3割を超えたら毎秒5枚にする
- [ ] **Step 4:** コミット `feat: a camera for the audience`

### Task 4: 画面に出す状態

**Files:** Create `screen/__init__.py`、`screen/story.py`、`tests/test_story.py`。Modify `mission/lift.py`、`stage2/instruct.py`、`tests/{test_lift,test_no_truth}.py`

**Interfaces (Produces):**
- `Lift(robot, press=None, fits=None, on_step=lambda step: None)`。`on_step`には`call`、`board`、`choose`、`ride`、`leave`が、その段階に入ったときに渡る。`instruct.py`が`{"event": "step", "step": ..., "t": ...}`として記録に書く
- `class Story`: `feed(event: dict)`、`state() -> dict`。キーは`instruction`、`tools`（`text`、`result`、`style`）、`doing`、`where`、`vlm`、`ended`、`error`。表示の名前と判定の文は`mission/report.py`と`mission/tools.py`の既存のものを使う

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_a_tool_shows_its_label_while_it_runs_and_its_result_after(): ...
def test_between_two_tools_the_vlm_is_deciding(): ...
def test_every_tool_and_every_step_of_a_ride_has_a_sentence(): ...      # schema((1, 2))の全tool
def test_a_silent_vlm_is_shown_as_an_error_not_as_deciding(): ...       # vlm_down
def test_a_model_on_this_pc_is_never_called_offloaded(): ...
def test_a_new_start_forgets_the_mission_before(): ...
def test_every_event_of_a_recorded_mission_can_be_told(): ...           # gui3の記録を短くしたtests/data/mission.jsonl
def test_the_lift_tells_its_steps_in_order(): ...                       # やり直しと、かごの中からの再開も
```

`tests/test_no_truth.py`の対象に`screen/`を足す。

- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** コミット `feat: tell what the robot does and where it is computed`

### Task 5: 画面

**Files:** Create `screen/node.py`、`screen/page.html`、`tests/test_screen.py`。Modify `stage2/run.py`、`stage1/run.py`

**Interfaces (Produces):**
- `screen/node.py --name NAME [--port 8765] [--record] [--mapping]`。配るもの: `/`、`/state`（JSON）、`/image/<名前>`（`view`、`hand`、`map`）、`/report`。それ以外のパスは404
- `/state`は`Story.state()`に`t`、`speed`、`floor`、`pose`、`scan`、`path`、`points`、各画像の番号を足したもの。位置は地図の座標（m）
- ページは毎秒10回`/state`を読み、`window.show(state, urls)`で描く。`?replay`を付けると読みに行かず、外から`show`を呼ばれるのを待つ
- `--record`: `results/<名前>_screen/states.jsonl`と画像を、シミュレーション時刻0.1秒ごとに保存する
- 手先カメラの映像（毎秒最大50枚、1枚0.9 MB）は、アームを使うtoolの間だけ購読する
- `stage2/run.py mission --screen [--record]`、`stage1/run.py map --screen [--record]`（どちらも`sim.py --view`を付ける）

- [ ] **Step 1: 失敗するテストを書く（サーバーの部分はROSなしで動かす）。** 前回の記録が残っていても、新しい記録が始まるまで古い内容を出さない。`..`を含むパスは404。報告書は出来るまで404。記録の最後の行が途中まででも壊れない。`127.0.0.1`以外では待たない
- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** 1階だけの巡視（種311、変圧器2が過熱）を`--screen --record`で実行し、並行して地図作成（種312）も`--screen --record`で実行する（ポートを分ける）。途中で画面のコンテナを止めて起動し直す → 巡視は合格し、開き直した画面は今の状態を出す
- [ ] **Step 4: R11の確認。** 検針中、歩行中、終了後の3場面をChromeで撮り、地図、自己位置、経路、使用中のtool、推論の場所と時間、「シミュレーション」、「VLA: 不使用」が読めることを目で確かめる。`--cut-vlm-at check_thermal`でも1回実行し、エラーが画面に出ることを確かめる
- [ ] **Step 5:** コミット `feat: one screen for the whole demo`

### Task 6: 1コマンドで始める

**Files:** Create `stage4/run.py`、`tests/test_stage4.py`。Modify `stage1/run.py`、`stage2/run.py`、`tests/test_run.py`

**Interfaces (Produces):**
- `class StartError(SessionError)`: `start_simulator`が「準備完了」の前に失敗したとき。`with_fresh_starts(run, tries=3)`が、コンテナも含めて最初からやり直す。結果に`starts`（起動した回数）を残す
- `stage4/run.py check`: 歩き出す前の確認。Isaac Simの環境、ROSのイメージ、Chrome、ポート8765、空きメモリ40 GB以上、空きディスク5 GB以上、`vlm.check`（応答、画像、tool）。だめなものを日本語の1行ずつで出し、終了コード1
- `stage4/run.py demo [--floors 1] [--say TEXT] [--seed N] [--record] [--no-browser]`: `check`のあと、「決めたこと」の条件で実行する。Chromeは専用の一時プロファイルで全画面に開く。終わっても報告書を表示し続け、Ctrl+Cで全部を片付ける
- `stage4/run.py series --seeds A B C D E`: `demo --record --no-browser`を1本ずつ続けて実行し、`results/series_<最初の種>.json`に全回の合否、理由、時間、`starts`を書く。4回以上の成功で合格。途中で失敗しても5回とも行う

- [ ] **Step 1: 失敗するテストを書く。** 起動は合わせて3回まで試し、4回目はしない。歩き出したあとの失敗はやり直さない。5回中4回で合格、3回で不合格、途中で壊れた回は失敗に数える。Ctrl+Cで、自分が始めたプロセスとコンテナだけが止まる
- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** `demo`をブラウザつきで1回（種313）実行する → 合格し、全画面に出て、最後に報告書が表示される。Ctrl+Cのあと、残ったコンテナは`llm`だけ
- [ ] **Step 4:** コミット `feat: start the demo with one command`

### Task 7: 録画

**Files:** Create `screen/film.py`、`screen/video.py`、`docker/Dockerfile.video`、`tests/test_film.py`。Modify `stage4/run.py`

**Interfaces (Produces):**
- `@dataclass Cut(begin: float, end: float, speed: int, caption: str)`、`cuts(events: list[dict], hot: set[str]) -> list[Cut]`
- `stage4/run.py video --map-run NAME --run NAME [--out results/demo.mp4]`: 地図作成（20倍）、通しの1回、報告書の表示（10秒）をつなぐ。1920×1080、25枚/秒、H.264（`yuv420p`）、音なし。Chromeを3つ並べて書き出す

| 区間 | 倍率 |
|---|---|
| 指示、VLMの判断、最初の`read_meter` | 1 |
| 最初の`check_thermal`、異常が見つかる`check_thermal`、最初の`change_floor` | 2 |
| 2回目以降の`read_meter`、箱を迂回する`go_to` | 4 |
| ほかの`go_to`と`check_thermal` | 8 |
| `return_home` | 16 |

- [ ] **Step 1: 失敗するテストを書く。** 区間は重ならず、隙間もない。1倍でない区間には必ず倍率が出る。`tests/data/mission.jsonl`から作ると3〜5分に収まる。失敗した回の記録は拒む
- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** Task 5の地図作成とTask 6のデモの記録から試しに作る → 長さが3〜5分、`ffprobe`でH.264。10秒ごとの静止画を並べて、字が読めること、倍率の表示、映像の欠けがないことを目で確かめる
- [ ] **Step 4:** コミット `feat: make the film from a recorded run`

### Task 8: 5回続けて通す（R12）

**Files:** 結果だけ。不具合があれば該当するファイルとテスト

- [ ] **Step 1:** ほかに重い処理を動かさず、`stage4/run.py series --seeds 321 322 323 324 325`を実行する。Expected: 5回中4回以上が成功。段階3では画面つきの1回が実時間で22分だったので、5回で2時間前後と見る
- [ ] **Step 2:** 不合格なら、全回の原因を調べて直し、**新しい種**（331〜335、次は341〜345）で5回を最初からやり直す。前の5回も報告書に載せる。成功した回だけを選んで数えない。3組目も不合格なら、結果を見せて相談する
- [ ] **Step 3:** 合格した組の、成功した最初の1回から`results/demo.mp4`を作り、最初から最後まで確かめる
- [ ] **Step 4:** 直したものがあれば、原因ごとにコミットする

### Task 9: 手順書、別のサーバー、報告

**Files:** Create `docs/demo-guide.md`、`docs/stage4-report.md`、`docs/images/stage4-*.png`。Modify 設計書（5.1の手先カメラ、8章の力、検針、起動、10章の画面）

- [ ] **Step 1: 実行手順書を書く。** 発表の前日と直前にすること、始め方、進行の目安（各場面で何を言うか）、時間が短いとき（録画だけ、または`--floors 1`の実演）、うまくいかないときの見分け方と録画への切り替え、別のGPUサーバーのつなぎ方（`VLM_URL`、`VLM_MODEL`、`VLM_API_KEY`、`VLM_PLACE`）、実機との違い（設計書9章）、よくある質問
- [ ] **Step 2:** 手順書のとおりに、書いてあるコマンドだけで`demo`を1回始める → 手順書にない操作が要らない
- [ ] **Step 3: R9。** 依頼者からサーバーの指定があれば、`scripts/vlm_server.sh`と環境変数だけで`demo`を1回通し、画面の「推論の場所」がそのサーバーになることを確かめる。**指定がなければ行わず、「未確認」と報告する**
- [ ] **Step 4:** 段階1〜3の再確認を並列に実行する: `patrol`（種11）、1階のVLM巡視（種42）、`ride`（種86） → 前回と同じ判定か、違いを記録する
- [ ] **Step 5:** 報告書を書く。R11の画面、R12の全回（不合格の組も）、押す力の前後、検針の前後（中央域と両端）、録画、制限（両端の読み取り、擬似熱画像、同じPCでの推論など）、R9の状態
- [ ] **Step 6:** 全テスト → 合格。残ったコンテナは`llm`だけ、APIキーが`results/`と録画の素材にないことを確認 → コミット `docs: the demo guide and stage 4 results`

## 判定

- R11: Task 5 Step 4の項目がすべて画面で読める
- R12: 5回続けて4回以上成功
- R9: 別のGPUサーバーで1回通るまで「未確認」。段階4のほかの判定とは分ける
- 録画（3〜5分）と手順書がそろい、手順書だけでデモを始められる
