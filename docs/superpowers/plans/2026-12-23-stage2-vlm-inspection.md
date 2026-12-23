# 段階2: VLMと検針 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 日本語の指示1文から、VLMがtoolsだけを使って1階を巡視し、検針と過熱検知をして報告書を出す（要件R5、R6、R8、R9。1フロア）。

**Architecture:** ミッション実行はROS 2コンテナの中で動き、段階1の`Navigator`と手先カメラをtoolsとしてVLMに見せる。VLMにはHTTP（OpenAI互換）だけでつなぎ、接続先は環境変数で替える。計器を探す、寄る、切り出す、過熱を判定する、報告書に数値を入れる処理はすべてロボット側の計算で行い、VLMは「次に何をするか」「針の値」「所見の文章」だけを受け持つ。

**Tech Stack:** 段階1の構成のまま。追加の依存はない。コンテナとuv環境の両方にcv2、Pillow、numpyがあることは確認済み。HTTPは標準ライブラリの`urllib`を使う（コンテナに`requests`がない）

**Spec:** `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（段階2の対象は5.1の計器と熱画像、5.5、5.6）

## 計画前に確かめたこと（2026-12-23）

合成した文字盤と計算だけの確認で、Isaac Simの映像ではまだ測っていない。

- **文字盤は、数字の間隔で精度が決まる。** Qwen3.6-35Bの読みがフルスケールの5%以内だったのは、数字が3〜8間隔の文字盤で20枚中15〜16枚、8〜15間隔の文字盤で20枚中20枚（3条件とも）。計器は後者にする。
- 「どの数字の間か」を順に答えさせる指示は逆効果だった（24枚中11枚。直接読ませると19枚）。直接読ませる。
- 文字盤が160画素で写っていれば読める。ただし、まれに自信を持って外す（48枚中2枚が5%超。8%と35%）。写真を変えて2回読んだ別の試験では、26組すべてが4%以内で一致し、誤差は最大2.8%だった。
- 強くぼけた画像と、針が隠れた画像は、8枚とも「読めない」と答えた。
- toolsだけの巡視（偽のtools）は3回中3回、報告書まで進んだ。ただし所見の文に数値を書いた。設計書では数値を記録から入れるので、所見に数字があれば断る。
- 手先カメラを水平に保つ逆運動学で、到着ずれ±17cm・±13度の900通りすべてで計器を見られる。既存の`ik_step`は手先が回ってしまい、別に試した360通りのうち99通りで届かなかった。
- 設備の正面は、3列×2段の向きで89%以上見える。
- `robot-offload`のクラウド用イメージは、画像用モデル（`mmproj`）を渡さずに起動するので、**そのままでは画像を扱えない**。別の起動スクリプトを用意する。

## Global Constraints

- 作業は`/home/naoki/spot`の中だけ。`~/go2-lab`と`~/robot-offload`は参照だけで、変更しない。
- 動作中のVLMサーバー（コンテナ`llm`、ポート8080）を止めない。止めてよいのは自分で起動したものだけ。
- 真値は評価にだけ使う。`nav/`、`vlm/`、`mission/`には渡さない。
- toolsには登録済みの名前だけを渡せる。座標・速度・関節角は受け付けない。同時に動かすtoolは1つだけ。
- 過熱と計器の上限の判定は計算で行う。報告書の数値はtoolの記録から直接入れる。
- 読めない計器は推測させず「読み取り不可」とし、近づいて1回だけ撮り直す。
- VLMから応答がないときは、その場で停止してエラーを出す。自動復旧や自動帰還は作らない。
- 接続先は`VLM_URL`、`VLM_MODEL`、`VLM_API_KEY`、`VLM_PLACE`（表示名、任意）で指定する。APIキーをログ、結果、例外の文、画面に出さない。
- 同じPC内のサーバーを使うときは「同一PC」と表示する。熱画像には「擬似」、画面と報告書には「シミュレーション」と書く。
- Isaac Sim 6.3.0.0、Python 3.12、torch 2.11.0（cu130）を変えない。ROS 2のノードは`use_sim_time: true`。toolの制限時間はシミュレーション時刻で数える。
- スクリプトは`write_result`で`results/<名前>.json`を書き、合格なら終了コード0、不合格なら1を返す。
- 不合格を合格に見せるためにしきい値や文字盤を変えない。変える必要があれば依頼者に相談する。
- 互いに依存しない試験は並列で動かす。シミュレーターは同時に3本まで（ドメイン43〜45）。
- `press_button`と`change_floor`は段階3で足す。段階2ではVLMに見せない。

## Review Focus

1. VLMが自信を持って間違った値を返す → 別々の写真の2回の読みが一致したときだけ採用し、合わなければ「読み取り不可」（Task 2）
2. VLMのサーバーが黙る、画像を扱えない、キーが違う → 歩き出す前か、その場で止まって理由を出す。キーは漏らさない（Task 1、7）
3. 計器が隠れている、別の丸い物が写っている → 登録位置から外れた物は読まずに`not_found`（Task 3、5）
4. VLMが一部を点検せずに終える、異常を所見に書かない → 報告書は記録から「未点検」と「異常」を出す（Task 7）
5. VLMがtoolを同時に2つ呼ぶ、壊れた引数や未登録の名前を渡す、別の地点の計器を読もうとする → 動かずに理由を返し、続けられる（Task 7）

## ファイル構成

```
vlm/client.py             OpenAI互換サーバーとの通信と記録
vlm/reader.py             計器の読み取り、2回の突き合わせ
vlm/check.py              接続先の確認（応答、画像、tool呼び出し）
scripts/vlm_server.sh     画像対応のVLMサーバーを起動（別のGPUサーバーでも使う）
spotdemo/meters.py        計器の登録、文字盤の絵、針の角度（計算だけ）
spotdemo/camera.py        手先カメラの寸法と投影（計算だけ）
spotdemo/dial.py          画像から文字盤を探して切り出す（cv2）
spotdemo/gaze.py          カメラをどこへ向けるか（計算だけ）
spotdemo/arm_guard.py     アームを動かしてよい条件と速さ（計算だけ）
spotdemo/thermal.py       設備の温度、擬似熱画像、最高温度（計算だけ）
spotdemo/inspect_eval.py  検針、過熱、ミッションの採点（計算だけ）
spotdemo/sim/meters.py    計器をステージに置き、針を回す
mission/robot.py          Navigatorと手先カメラをまとめたロボット（コンテナ側）
mission/tools.py          toolの定義と実行、点検の記録
mission/report.py         HTMLの報告書
mission/loop.py           VLMとtoolsのやり取り
stage2/dials.py           Isaac Simの映像で検針を試す（歩かない）
stage2/tour.py            決めた順に点検する（コンテナ側。R5とR6の測定用）
stage2/instruct.py        指示1文から報告書まで（コンテナ側）
stage2/run.py             まとめて起動、採点、終了
```

既存で変えるもの: `stage1/sim.py`（計器、温度、手先カメラ、アーム）、`spotdemo/sim/ros_io.py`、`spotdemo/sim/drive.py`、`spotdemo/sim/sensors.py`、`spotdemo/arm_kin.py`、`nav/navigator.py`、`scripts/ros.sh`。シミュレーターは段階1と同じ1本を使い、引数がなければ段階1と同じ動きにする。

## 点検の対象（座標はm、段階1の建物と同じ）

| 計器 | 表示名 | 地点 | 文字盤の中心 | 向き | 範囲 | 数字／目盛り | 上限 | 既定の値 |
|---|---|---|---|---|---|---|---|---|
| `transformer_1_temp` | 変圧器1 温度計 | `transformer_1` | (3.5, 4.17, 1.2) | -90° | 0〜100 °C | 10／2 | 80 | 62 |
| `switchboard_current` | 配電盤 電流計 | `switchboard` | (4.0, 9.27, 1.2) | -90° | 0〜150 A | 10／5 | 120 | 80 |

文字盤は直径0.20m、設備の面から3cm手前。針は左下225°から右回りに270°。

| 設備 | 表示名 | 地点 | 表面温度 | 過熱のしきい値 |
|---|---|---|---|---|
| `transformer_1` | 変圧器1 | `transformer_1` | 45 °C | 75 °C |
| `transformer_2` | 変圧器2 | `transformer_2` | 48 °C | 75 °C |
| `switchboard` | 配電盤 | `switchboard` | 35 °C | 75 °C |

それ以外の表面は22 °C。仕込む過熱は`transformer_2`の正面、(7.3, 5.8, 1.5)を中心に92 °C、半径の目安（標準偏差）0.08m。

---

### Task 1: VLMとの通信

**Files:** Create `vlm/__init__.py`、`vlm/client.py`、`vlm/check.py`、`scripts/vlm_server.sh`。Modify `scripts/ros.sh`（`-e VLM_URL -e VLM_MODEL -e VLM_API_KEY -e VLM_PLACE`を足す）。Test `tests/test_vlm_client.py`

**Interfaces (Produces):**
- `VlmClient(url, model, key=None, place=None, timeout_s=60.0, on_call=None)`、`VlmClient.from_env(on_call=None)`（既定はURLが`http://localhost:8080/v1`、モデルが`qwen3.6-35b-a3b`）
- `.chat(messages, purpose: str, tools=None, schema=None, max_tokens=600) -> dict`。`choices[0].message`を返す。`temperature`は0。`schema`は`response_format`の`json_schema`（strict）で送る
- `.place -> str`。`VLM_PLACE`があればそれ、なければURLの宛先がこのPCのアドレスなら「同一PC」、それ以外はホスト名。SSHトンネル経由ではlocalhostに見えるので`VLM_PLACE`で指定する
- `VlmDown(Exception)`。接続不可、時間切れ、HTTPエラー（本文の先頭200字を含める）、JSONでない応答、`choices`がない応答のすべて
- `on_call(Call)`。`Call(purpose, place, model, seconds, sent_bytes, received_bytes, prompt_tokens, completion_tokens, error)`。失敗した呼び出しも記録する。トークン数がなければ`None`
- `image_part(png: bytes) -> dict`（`image_url`のdata URL）

- [ ] **Step 1: 失敗するテストを書く**（`http.server`で偽のサーバーを立てる）

```python
def test_a_reply_and_its_cost_are_recorded(): ...   # message、sent_bytes > 0、トークン数が一致
@pytest.mark.parametrize("fault", ["refused", "silent", "http_500", "not_json", "no_choices"])
def test_every_fault_is_vlm_down(fault): ...        # silentはtimeout_s=0.3で1秒以内に例外。Call.errorも残る
def test_the_key_is_sent_but_never_shown():         # サーバーが401の本文でキーをそのまま返しても
    assert server.headers["Authorization"] == "Bearer s3cret"
    assert "s3cret" not in str(error.value) and "s3cret" not in repr(client) + repr(calls)
def test_place(): ...                               # localhost →「同一PC」、gpu.example.com → そのまま、VLM_PLACE優先
```

- [ ] **Step 2:** `uv run --no-sync pytest -q tests/test_vlm_client.py` → ImportErrorで失敗
- [ ] **Step 3:** 実装 → 8 passed
- [ ] **Step 4:** `vlm/check.py`を書く。`check(client) -> str | None`は、合成した丸い画像に大きく「42」と書いて読ませ、続けて引数なしのtoolを1つ呼ばせる。問題があれば`vlm_down: ...`、`no_vision`、`no_tools`のどれかを返す。`python -m vlm.check`は結果と`place`、応答時間を表示し、問題があれば終了コード1
- [ ] **Step 5:** `scripts/vlm_server.sh [port] [name]`を書く。`ghcr.io/ggml-org/llama.cpp:server-cuda13`を、動作中の`llm`と同じ引数（`-hf unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M --alias qwen3.6-35b-a3b -ngl 999 -c 32768 --jinja --reasoning off`）で起動する。`-hf`は`mmproj`も一緒に取得する。`VLM_API_KEY`があれば環境変数`LLAMA_API_KEY`で渡し、コマンド行には出さない。既定は8090番と`spotdemo-vlm`。同じ名前のコンテナがあれば、止めずにエラーで終わる
- [ ] **Step 6:** `python3 -m vlm.check`をホストと`scripts/ros.sh`の中で実行 → 両方とも合格し「同一PC」と出る。`VLM_URL=http://localhost:1/v1`では`vlm_down`で終了コード1
- [ ] **Step 7:** コミット `feat: talk to any OpenAI-compatible VLM`

### Task 2: 文字盤と検針

**Files:** Create `spotdemo/meters.py`、`vlm/reader.py`。Test `tests/test_meters.py`、`tests/test_reader.py`

**Interfaces:**
- Consumes: `VlmClient.chat`、`image_part`
- Produces:
  - `Meter(name, label, point, centre: Triple, yaw: float, low, high, major, minor, unit, limit, usual)`（frozen）、`METERS: dict[str, Meter]`（上の表）、`DIAL_M = 0.20`
  - `needle_angle(meter, value) -> float`（rad、右が0、反時計回りが正）、`draw_face(meter, size=1024) -> Image`（針なし）、`draw_dial(meter, value, size=1024) -> Image`（針つき。試験用）
  - `Reading(ok: bool, value: float | None, unit: str, answers: list, reason: str | None)`。`reason`は`unreadable | disagree`
  - `read_meter(client, meter, take: Callable[[], bytes | None]) -> Reading`

文字盤は白地に黒の目盛りと数字、黒い縁、中心の下に単位。大きさの比は、縁の外径0.46、数字の高さ0.05、単位の高さ0.07（いずれも画像の一辺に対して）、大目盛りは半径の0.82〜0.95、小目盛りは0.89〜0.95、数字の位置は0.68。針は赤で、先端は半径の0.86。

VLMへの指示文は次のとおりに固定する。応答は`{readable: bool, value: number|null, unit: string|null}`。

> この計器の針が指す値を読んでください。針や目盛りがはっきり見えないときは、推測せずreadableをfalse、valueをnullにしてください。

突き合わせの規則: `take()`は呼ぶたびに新しい写真を返す。1つの答えは、`readable`で、値が範囲（両端に2%の余裕）に入り、単位が登録と同じ（`℃`は`°C`とみなす）ときだけ有効。まず2枚読み、有効な2つの差がフルスケールの4%以内なら平均を採用する。そうでなければ3枚目を読み、4%以内の組があればその平均、なければ`disagree`。有効な答えが2つに満たなければ`unreadable`。登録の範囲や前回の値はVLMに教えない。

- [ ] **Step 1: 失敗するテストを書く**（VLMは答えの列を返す偽物）

```python
def test_needle_ends():
    m = METERS["transformer_1_temp"]
    assert np.degrees(needle_angle(m, 0)) == pytest.approx(225)
    assert np.degrees(needle_angle(m, 100)) == pytest.approx(-45)

def test_every_meter_is_on_its_equipment_and_in_front_of_its_point(): ...  # 面から3cm、地点から見て正面±1cm
def test_two_that_agree():      assert read(62, 63).value == pytest.approx(62.5)
def test_a_wild_first_answer_is_outvoted():  assert read(97, 62, 63).value == pytest.approx(62.5)
def test_three_that_differ():   assert read(20, 50, 80).reason == "disagree"
def test_unreadable_twice():    assert read(None, None, 62).reason == "unreadable"
def test_wrong_unit_or_out_of_range_does_not_count(): ...   # 62 A、140 °C はどちらも無効
def test_agreement_costs_two_calls_only(): ...
def test_no_photo_is_unreadable_not_a_crash(): ...          # take()がNone
```

- [ ] **Step 2:** 実行して失敗を確認 → **Step 3:** 実装 → 9 passed
- [ ] **Step 4:** `draw_dial`の絵で実際のVLMを試す。各計器12値（範囲の3〜97%に均等）の24件を、画像ごとに±2度の傾きと270〜330画素への縮小を加え、4件ずつ並列で読む（1分ほど）。Expected: 24件とも5%以内。結果の数を記録する
- [ ] **Step 5:** コミット `feat: meters and a reading that must agree with itself`

### Task 3: Isaac Simの計器と、文字盤の切り出し

**Files:** Create `spotdemo/camera.py`、`spotdemo/dial.py`、`spotdemo/sim/meters.py`、`stage2/dials.py`。Modify `spotdemo/sim/sensors.py`（カメラの寸法を`camera.py`から取る）。Test `tests/test_camera.py`、`tests/test_dial.py`

**Interfaces (Produces):**
- `Camera(width, height, focal_px)`、`HAND = Camera(640, 480, 549.7)`。カメラ座標はx前、y左、z上。`.project(p) -> (u, v)`、`.points(depth) -> (h, w, 3)`（深度はx方向の距離）
- `CAMERA_IN_WRIST = (0.10, 0.0, 0.06)`（今の`CAMERA_POSITION`を移す）
- `find_dial(rgb, near: tuple[float, float], radius_px: float) -> Dial | None`。`Dial(u, v, radius_px)`。`cv2.HoughCircles`の候補のうち、半径が予想の0.6〜1.5倍で、`near`から予想の直径2つ分以内にある最も近い円
- `crop_dial(rgb, dial, size=512) -> bytes`（PNG）。半径の1.1倍の正方形を切り出して拡大する。円が画像からはみ出していれば`None`
- `spotdemo.sim.meters.Dials(meters)`、`.set(name, value)`、`.values() -> dict[str, float]`。`draw_face`を貼った円板と、軸まわりに回る針。衝突形状は付けない（LiDARの地図を変えない）

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_project_and_points_are_inverse(): ...
def test_a_point_to_the_left_and_above_is_left_and_above_in_the_picture(): ...
def test_finds_the_dial(): ...                 # 灰色の背景に直径200pxの文字盤 → 中心±4px、半径±5%
def test_ignores_a_circle_somewhere_else(): ... # nearから400px離れた円だけ → None
def test_blank_picture(): ...                  # None
def test_a_dial_cut_by_the_edge_is_not_cropped(): ...
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 純粋な部分を実装 → 6 passed
- [ ] **Step 4:** `sim/meters.py`と`stage2/dials.py`を書く。`Observer(size=(640, 480))`を計器の正面0.35mに置き、2つの計器を各12値（範囲の3〜97%に均等）に変えて24枚撮る。カメラは値ごとに左右±8度と前後±5cmずらす。切り出しから`read_meter`まで通し、読み取りは4件ずつ並列にする
- [ ] **Step 5:** `source scripts/env.sh && uv run --no-sync python stage2/dials.py --headless`。Expected: 24件とも切り出せて、5%以内。画像を2枚開き、文字が裏返っていないこと、針の角度が値と合うことを目で確かめる
- [ ] **Step 6:** コミット `feat: dials in the simulator, found and cropped`

**関門:** 5%以内が24件中22件に満たなければ、Task 4へ進まずに結果を依頼者に見せる。設計書の代案は、針の角度を画像処理で求め、そのことを画面と報告書に明記すること。

### Task 4: アームと手先カメラ

**Files:** Create `spotdemo/gaze.py`、`spotdemo/arm_guard.py`。Modify `spotdemo/arm_kin.py`、`spotdemo/sim/drive.py`、`spotdemo/sim/ros_io.py`、`stage1/sim.py`（`--camera`、`--meter NAME=VALUE`、`--meter-sweep SEED`）。Test `tests/test_gaze.py`、`tests/test_arm_guard.py`、`tests/test_arm_kin.py`に追加

**Interfaces (Produces):**
- `arm_kin.LOOK = [0.0, -2.716, 2.035, 0.0, 0.681, 0.0]`（カメラが胴体座標の(0.35, 0, 0.70)で前を向く）
- `ArmKinematics.camera(q) -> 4×4`（胴体座標でのカメラ。`CAMERA_IN_WRIST`と指先の位置の差から求める）
- `ArmKinematics.look(position, direction, start=LOOK) -> np.ndarray | None`。カメラの上を上に保つ6自由度の減衰最小二乗。最大300回。位置2cm、向き3度に届かなければ`None`
- `gaze.view(dial_in_base, normal_in_base, stand_m) -> (position, direction)`。文字盤から法線方向へ`stand_m`離れた点を、x 0.30〜0.60、y ±0.20に収め、文字盤の中心へ向ける
- `ArmGuard(max_speed=1.0)`。`.ask(goal)`、`.update(q, planted: bool, fallen: bool, dt) -> np.ndarray`（各関節1.0rad/s以下で動く目標値）、`.busy -> bool`（目標か実際の角度が`STOW`から0.10rad以上離れている）
- topic: `/arm/goal`（`JointState`、6関節、受信側）、`/joint_states`（50Hz）。関節の数や名前が違う、または範囲外の目標は捨てる
- `truth.npz`に`meter_names`と`meters`（時刻×計器）を足す

歩行との取り決め: アームは四本足で踏ん張っている間だけ動く。`busy`の間は`/cmd_vel`を無視し、`Drive`は踏ん張りを解かない。したがって、Nav2が指令を出し続けても、アームを出したままでは歩かない。

`--meter-sweep`は、アームが`STOW`へ戻るたびに全計器の値を変える。値は範囲の3〜97%を8等分し、種で決めた順に1回ずつ使う。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_look_reaches_the_dial_from_wherever_the_robot_stops():
    # ずれ±0.17m、±13度を種0で100通り、stand 0.35と0.25。すべてNoneでなく、指先が文字盤から0.05m以上手前
def test_the_picture_stays_upright(): ...        # 上の解でカメラの上方向のz成分 > 0.97
def test_look_says_when_it_cannot(): ...         # 2m先 → None
def test_the_arm_waits_until_the_feet_are_planted(): ...
def test_the_arm_is_never_faster_than_its_limit(): ...
def test_busy_until_stowed_again(): ...
def test_a_fallen_robot_does_not_move_its_arm(): ...
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 純粋な部分を実装 → 7 passed
- [ ] **Step 4:** `drive.py`、`ros_io.py`、`sim.py`をつなぐ。`/joint_states`は真の関節角でよい（実機でも関節の角度は測れる）
- [ ] **Step 5:** `home`に立たせ、コンテナから`LOOK`を送り、`/cmd_vel`に0.3m/sを5秒流し、`STOW`へ戻してからもう一度0.3m/sを流す。Expected: アームが10秒以内に届く。1回目は胴体の移動が5cm未満、2回目は歩く。転倒なし
- [ ] **Step 6:** 段階1が壊れていないことを確かめる。`stage1/run.py patrol`を種11（箱なし）と種12（`aisle`の箱）で並列に実行 → 2回ともPASS
- [ ] **Step 7:** コミット `feat: aim the hand camera while standing`

### Task 5: 歩いて検針する（R5）

**Files:** Create `mission/__init__.py`、`mission/robot.py`、`spotdemo/inspect_eval.py`、`stage2/tour.py`、`stage2/run.py`。Modify `nav/navigator.py`、`tests/test_no_truth.py`。Test `tests/test_inspect_eval.py`、`tests/test_robot_aim.py`

**Interfaces:**
- Consumes: `Navigator.go_to`、`find_dial`、`crop_dial`、`look`、`view`、`read_meter`、`stage1.run`の`Session`、`start_simulator`、`SessionError`
- Produces:
  - `Navigator.body_in_building() -> np.ndarray | None`（自己位置推定とTFから作る`base_link`の4×4行列）
  - `SpotRobot(navigator)`: `.at: str | None`、`.go_to(point) -> GoResult`、`.aim(meter, stand_m) -> str | None`（失敗の理由）、`.dial_photo() -> bytes | None`、`.stow() -> bool`、`.now() -> float`、`.picture() -> bytes`
  - `Shot(t, meter, ok, value, reason)`、`evaluate_meters(truth, shots) -> dict`（`readings`、`within_5pct`、`unreadable`、`mean_pct`、`worst_pct`、`passed`）

動きの決まり:
- `go_to`は、アームが出ていれば先に`STOW`へ戻す。戻らなければ歩かずに`arm_failed`。前の地点を出るときに`demo/event`へ`leaving:<地点>`を出す（段階1の箱の合図）。起動直後の`at`は`home`。成功したときだけ`at`を更新し、失敗したら`None`にする
- `aim`は、登録位置と自己位置から文字盤の方向を求めてアームを向け、止まってから撮った写真で`find_dial`を呼ぶ。写っていなければ、左右25度の順に探す。見つけた円の深度から位置を求め、登録位置から0.30m以上離れていれば別の物として扱う。見つけた位置でもう一度`view`を計算して向け直す。返す理由は`not_found | arm_failed | fell`
- 写真と深度は、アームが目標から0.03rad以内で0.3秒静まったあとの時刻のものだけを使う。5秒待っても来なければ`camera_down`
- アームの移動は15秒、`aim`全体は60秒（シミュレーション時刻）で打ち切る
- `/hand/camera_info`の焦点距離が`HAND`と1%以上違えば、起動時にエラーで終わる

`stage2/tour.py`は、`transformer_1`と`switchboard`で4回ずつ`read_meter`を行う。1回ごとに`aim`から始めて`STOW`で終える。`unreadable`か`disagree`なら0.25mまで寄って1回だけやり直す（最初は0.35m）。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_error_is_measured_against_the_value_at_that_moment(): ...  # 途中で値が変わる真値
def test_one_bad_reading_fails(): ...              # 7件が正しく1件が6% → 不合格
def test_unreadable_is_counted_not_hidden(): ...   # unreadable=1、8件中1件までは合格、2件で不合格
def test_nothing_read_fails(): ...
def test_a_round_thing_in_the_wrong_place_is_not_the_meter(): ...  # 深度から求めた位置が0.5m違う → not_found
def test_the_truth_stays_out(): ...                # nav/ に加えて vlm/、mission/、stage2/tour.py、stage2/instruct.py を調べる
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 6 passed
- [ ] **Step 4:** `stage2/run.py meters --name NAME --seed N --domain D [--gui]`を書く。`--camera --meter-sweep N`でシミュレーターを起動し、転倒、接触、停止位置（R3）も採点する。前回の結果は、始める前に消す
- [ ] **Step 5:** 種21、22、23をドメイン43〜45で並列に実行。Expected: 3回ともPASS（合計24件の検針、転倒0、接触0）。`within_5pct`、平均、最大、読み取り不可の数をそのまま記録する
- [ ] **Step 6:** 計器の前に板を置く（`--box`で(3.5, 4.12)、0.6 × 0.05 × 1.6。`home`を出たときに出す）→ `not_found`か`unreadable`を返し、値を返さない
- [ ] **Step 7:** コミット `feat: Spot reads meters`

### Task 6: 過熱を見つける（R6）

**Files:** Create `spotdemo/thermal.py`。Modify `spotdemo/sim/ros_io.py`、`stage1/sim.py`（`--hot EQUIPMENT=TEMP`）、`mission/robot.py`、`stage2/tour.py`（`--thermal`で3つの設備を回る）、`stage2/run.py`、`spotdemo/inspect_eval.py`。Test `tests/test_thermal.py`

**Interfaces (Produces):**
- `Equipment(name, label, point, surface_c, limit_c)`、`EQUIPMENT: dict[str, Equipment]`（上の表）、`HOT_SPOTS: dict[str, HotSpot]`（`HotSpot(centre, sigma_m)`。`transformer_2`以外は正面の中央）
- `thermal_image(camera_in_building, boxes, hot: dict[str, float], rng) -> np.ndarray`。160×120、`HAND`と同じ画角、°C。光線と箱の交差で求め、標準偏差0.5 °Cの雑音を足す。壁の向こうの物は写らない
- `Scan(max_c, at: Triple | None, seen_fraction, image: np.ndarray)`、`scan_result(equipment, views: list[tuple[thermal, points_in_building]]) -> Scan`
- `/hand/thermal`（`Image`、`32FC1`、2Hz）。`SpotRobot.scan_thermal(equipment) -> Scan | str`（失敗の理由）、`thermal_png(image, limit_c) -> bytes`（「擬似熱画像」の文字と最高温度を焼き込む）
- `overheated(scan, equipment) -> bool`（`max_c >= limit_c`）

カメラは胴体座標の(0.35, 0, 0.70)に置いたまま、設備の正面を横3つ（1/6、1/2、5/6）、縦2つ（高さの0.30と0.75）の向きで撮る。最高温度は、深度から求めた位置が設備の箱から0.15m以内の画素だけで求める。1画素の雑音を拾わないよう、3×3の中央値を通す。正面を10cm角に分け、見えた割合が0.80未満なら判定せず`not_seen`を返す。報告書には「正面のみ」と書く。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_hot_spot_is_seen_where_it_is(): ...               # 最高92±3 °C、位置の誤差0.10m以内
def test_a_hot_neighbour_is_not_blamed_on_this_equipment(): ...  # 後ろに見える別の設備が92 °C → 48±2 °C
def test_a_wall_hides_heat(): ...
def test_normal_equipment_is_below_the_limit(): ...        # 種0〜19すべて
def test_too_little_seen_is_no_verdict(): ...              # 1枚だけ → seen_fraction < 0.8
def test_six_views_cover_the_front_wherever_the_robot_stops(): ...  # 3設備、ずれ±0.17m・±13度で6通りずつ → 0.8以上
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 6 passed
- [ ] **Step 4:** ROSとロボットにつなぎ、`stage2/run.py thermal`（3つの設備を回る）を書く。採点は、過熱と判定した設備の集合が`--hot`と一致し、3つとも判定できていること
- [ ] **Step 5:** 3条件を並列で実行: 過熱なし（種31）、`transformer_2=92`（種32）、`transformer_2=92`（種33）。Expected: 3回ともPASS。過熱なしで誤報0、過熱ありで`transformer_2`だけを検出
- [ ] **Step 6:** コミット `feat: find the overheated spot`

### Task 7: tools、記録、報告書

**Files:** Create `mission/tools.py`、`mission/report.py`、`mission/loop.py`。Test `tests/test_tools.py`、`tests/test_report.py`、`tests/test_loop.py`

**Interfaces:**
- Consumes: `SpotRobot`のメソッド（試験では同じ名前の偽物）、`read_meter`、`overheated`、`VlmClient.chat`、`VlmDown`、`check`
- Produces:
  - `Record(t, kind, target, ok, value, unit, limit, abnormal, reason, picture: bytes | None)`。`kind`は`meter | thermal | photo`
  - `Toolbox(robot, client, log)`。`.schema -> list[dict]`、`.call(name: str, arguments: str) -> dict`（必ず`ok`を持ち、失敗なら`reason`）、`.records`、`.findings: str | None`、`.reported: bool`
  - `render(records, findings, note, calls, place) -> str`（単独で開けるHTML。画像は埋め込む）
  - `run(instruction, client, toolbox, log, max_calls=40) -> str`。返り値は`reported | tool_limit | no_report | vlm_down | no_vision | no_tools`
  - `log(event: dict)`。1行1件のJSONで`results/<name>_mission.jsonl`に書く。段階4の画面はこれを読む

| tool | 引数 | 成功時の戻り値（`ok`以外） |
|---|---|---|
| `list_points` | なし | `points`: 地点、階、そこで点検できる計器と設備の名前と表示名 |
| `go_to` | `point` | なし |
| `read_meter` | `target`（計器名） | `value, unit, readable, limit, over_limit`。読めなければ`ok: true, readable: false, value: null` |
| `check_thermal` | `target`（設備名） | `max_c, limit_c, overheated` |
| `capture` | `target, kind`（`photo`か`thermal`） | なし。画像は報告書に載る |
| `report` | `findings` | なし |
| `return_home` | なし | なし |

引数の名前はすべて`enum`で渡す。共通の`reason`: `bad_arguments`（未知のtool、壊れたJSON、余分な引数、未登録の名前）、`not_here`（その地点にいない）、`one_at_a_time`（1回の応答に2つ以上のtool。最初の1つだけ実行する）、`robot_down`（転倒後の`report`以外）、`Navigator`と`SpotRobot`が返す理由。

`report`は次の2つで断り、VLMに書き直させる。
- `no_numbers`: NFKCで正規化し、登録した表示名と「1階」「2階」を除いたあとに数字が残る
- `abnormal_not_mentioned`: 記録で異常の対象の表示名が、所見に出てこない（計器は、表示名のうち設備名の部分だけでもよい）

3回目も断る内容なら、所見を載せずに「所見は条件を満たさなかったため省略」と書いて報告書を作る。

報告書の並び: 見出し（「シミュレーション」と明記）、異常の件数、全対象の表（計器2、設備3。記録がなければ「未点検」、読めなければ「読み取り不可」、失敗なら理由の日本語）、写真、VLMの所見（VLMが書いたと明記）、推論の場所と回数と応答時間（GPUの消費電力はこの形式のサーバーから取得できないので載せない）。同じ対象を2回点検したら後の記録を使う。VLMの文章はHTMLとして解釈させない。

ループの決まり: 始めに`check`を呼び、問題があれば歩かずに終える。toolを呼ばない応答には「報告書がまだです。toolsで続けてください」と1回だけ返し、2回目は`no_report`。`tool_limit`と`no_report`では、`return_home`してから所見なしの報告書を作る。`vlm_down`では何も動かさず、アームだけを収めて止まる。

システム指示は次のとおり。

> あなたは変電所の巡視ロボットです。必ずtoolsだけで作業します。最初にlist_pointsで対象を確かめ、指示された範囲のすべての計器と設備を点検します。toolが失敗したら理由を見て、続けられる点検を続けます。値を推測しません。終わったら出発地点へ戻り、reportで所見を書きます。所見には数値を書かず、異常のあった対象と、点検できなかった対象を名前で挙げます。

- [ ] **Step 1: 失敗するテストを書く**

```python
@pytest.mark.parametrize("name, arguments", [
    ("fly", "{}"), ("go_to", "{broken"), ("go_to", '{"point": "roof"}'),
    ("go_to", '{"point": "home", "speed": 2}'), ("go_to", "[]")])
def test_bad_calls_move_nothing(name, arguments): ...      # reason == "bad_arguments"、ロボットの呼び出し0
def test_a_meter_elsewhere_is_not_read(): ...               # not_here
def test_an_unreadable_meter_is_tried_once_more_from_closer(): ...  # standが[0.35, 0.25]、その後readable: false
def test_the_arm_is_stowed_even_when_the_vlm_goes_silent(): ...
def test_findings_with_numbers_are_sent_back(): ...         # 「変圧器2が９２度」→ no_numbers、「変圧器2が過熱」→ ok
def test_findings_must_name_what_is_abnormal(): ...
def test_after_three_bad_findings_the_report_is_made_without(): ...
def test_a_skipped_target_is_shown_as_not_inspected(): ...
def test_numbers_come_from_the_records(): ...               # 62.5 °C、上限80 °Cが表に出る
def test_the_vlm_cannot_inject_html(): ...                  # <script> が &lt;script&gt; になる
def test_two_calls_at_once_run_one(): ...                   # 2つ目は one_at_a_time。tool_call_idごとに応答がある
def test_text_without_a_report_is_nudged_once(): ...
def test_endless_calls_end_at_home(): ...                   # 40回で tool_limit、最後に home
def test_silence_stops_where_it_stands(): ...               # vlm_down、その後のgo_toなし
def test_no_vision_never_sets_off(): ...                    # no_vision、ロボットの呼び出し0
def test_a_fallen_robot_can_only_report(): ...
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 20 passed
- [ ] **Step 4:** 偽のロボットと実際のVLMで`run`を3条件、並列で試す: 正常、`transformer_2`が過熱、`transformer_2`が`unreachable`。Expected: 3回とも`reported`。過熱の回は異常1件、到達できない回は表に理由が出る。報告書のHTMLを1つブラウザで開いて目で確かめる
- [ ] **Step 5:** コミット `feat: the VLM inspects through tools and writes a report`

### Task 8: 指示1文から報告書まで（R8）

**Files:** Create `stage2/instruct.py`。Modify `stage2/run.py`、`spotdemo/inspect_eval.py`。Test `tests/test_inspect_eval.py`に追加

**Interfaces:**
- Consumes: `run`、`Toolbox`、`render`、`SpotRobot`、`evaluate_meters`
- Produces:
  - `python stage2/run.py mission [--say 指示文] [--hot ...] [--meter ...] [--box ...] [--gui] [--seed N] [--domain D] [--name NAME]`。既定の指示は「1階の計器と設備を確認して、異常があれば報告して」
  - 出力: `results/<name>_report.html`、`_mission.jsonl`、`_records.json`（画像を除いた記録）、`_calls.json`（VLMの呼び出しごとの時間、送受信量、トークン数）
  - `evaluate_mission(truth, ended, records, hot) -> dict`。合格は、`reported`で終わる、5つの対象がすべて判定済み、計器の誤差が5%以内、異常の集合が真値と一致、最後に`home`から0.20m以内、転倒0、接触0

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_a_good_mission_passes(): ...
@pytest.mark.parametrize("fault", ["no_report", "missing_target", "missed_heat", "false_alarm", "wrong_value",
                                   "not_home", "fell"])
def test_each_fault_fails(fault): ...
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 8 passed
- [ ] **Step 4:** 3条件を並列で実行: 種41で異常なし、種42で`--hot transformer_2=92`、種43で`--hot transformer_2=92 --meter transformer_1_temp=91`に通路の箱（段階1の`aisle`）。Expected: 3回ともPASS。種43は異常2件
- [ ] **Step 5:** 失敗時の3条件を並列で確認。(a) 巡視の途中でVLMへの中継を切る（中継は試験用に`stage2/run.py`が立てるTCPの転送。`llm`には触れない）→ `vlm_down`、その場で停止、転倒なし。(b) 歩行中に突き飛ばす（`--push-after`）→ 報告書に転倒と書かれる。(c) `transformer_2`の前をふさぎ、残りを点検して`transformer_2`だけ「到達できない」と報告する。箱は(7.0, 6.9)、2.4 × 0.8 × 0.8で、`home`を出たときに出す
- [ ] **Step 6:** コミット `feat: one sentence to a finished report`

### Task 9: 接続先の切り替え（R9）と報告

**Files:** Create `docs/stage2-report.md`。Modify `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（8章のVLMの2行、10章）

- [ ] **Step 1:** 空きメモリが40GB以上あることを確認し、`VLM_API_KEY=<仮のキー> scripts/vlm_server.sh`で2つ目のサーバーを8090番に起動する。`VLM_URL`と`VLM_API_KEY`だけを変えて`vlm.check` → 合格。キーを間違えると`vlm_down`
- [ ] **Step 2:** 同じ環境変数で`stage2/run.py mission --hot transformer_2=92 --seed 44`を実行 → PASS。`git status`でコードの変更がないことを確認。自分で起動したサーバーを止める
- [ ] **Step 3:** 依頼者が別のGPUサーバーのURLを用意していれば、そこでもStep 2を実行する。なければ、報告書に「別のポートと別の認証では確認済み。別のGPUサーバーでは未確認」と書く。同じPCの結果をオフロードの実績とは書かない
- [ ] **Step 4:** `--gui`で`mission`を1回実行 → PASS。検針中のIsaac Simの画面と報告書の画面を保存する
- [ ] **Step 5:** 報告書を書く。R5、R6、R8、R9の合否と実測値、検針の全件の一覧（真値、読み、誤差）、読み取り不可の数、VLMの応答時間と送受信量、失敗した試行、制限（文字盤はVLMが読みやすい目盛りを選んだ、熱画像は擬似、過熱は正面だけ、照明は一定）、段階3への引き継ぎ
- [ ] **Step 6:** `uv run --no-sync pytest -q` → 全件合格。APIキーが`results/`とログにないことを`grep`で確認。`docker ps`で自分のコンテナが残っていないことを確認
- [ ] **Step 7:** コミット `docs: stage 2 results and decision`

## 判定

- R5、R6、R8、R9がすべて合格 → 段階3（エレベーター）の計画へ進む
- R9が同じPC内でしか確認できていない → 「条件つき合格」とし、発表までに別のGPUサーバーで1回通すことを残作業にする
- R5が届かない → Task 3の関門と同じく、結果を見せて代案を相談する。しきい値と文字盤は変えない
