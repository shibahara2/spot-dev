# 段階3: エレベーター Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Spotが自分でエレベーターのボタンを押して1階と2階を行き来し（要件R7）、指示1文で両方の階を点検して戻る。

**Architecture:** シミュレーターに2階と、独立して動くエレベーター（扉、かご、押すと光るボタン）を足す。ロボット側は「パネルを探して押す」「扉を見て乗る」「地図を切り替えて降りる」を計算で行い、VLMには`change_floor`などのtoolとして見せる。エレベーターとロボットは、ボタンの接触、光、扉の見え方だけでつながり、通信はしない。

**Tech Stack:** 段階2の構成のまま。追加の依存はない（コンテナとuv環境のcv2にSIFTがあることは確認済み）

**Spec:** `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（対象はR7、5.1の2階とエレベーター、5.4、5.5の`change_floor`と`press_button`）

## 計画前に確かめたこと（2026-12-23）

| 確かめたこと | 結果 |
|---|---|
| 動く床に乗る | かごを**駆動するスライド軸**で動かすと、加速0.3と0.6 m/s²の両方で、昇降中のずれ0mm、転倒なし。**位置を直接書き換える方式は、床をすり抜けたので使わない** |
| 後ろ向きに降りる | 0.3 m/sで約3.1m下がり、横ずれは3〜7cm、転倒なし（各1回） |
| 指先の力 | 手首リンクの接触センサーの値が、ボタン側の値と一致（最大5.2N、差0.00N）。触れていないときは0N |
| ボタンに届く範囲 | 停止位置±17cm、向き±13度のずれを含む27通りで、壁から0.85〜0.95m、高さ0.9〜1.1mなら全通り届く |
| パネルの照合（合成画像） | SIFTと射影変換で、ボタンの位置の誤差は最大1.1mm。**単独の照合では別のパネルも受け入れる**が、3種類を比べて最も似たものを選ぶと150回とも正しい |
| 階の見分け（理想のLiDAR） | 点の一致率は、正しい階の地図で1.00、違う階で最大0.77 |

歩行と接触はIsaac Simで、ほかは計算と合成画像で確かめた。扉の開閉、実際の映像でのパネル照合、乗車はまだ試していない。

## Global Constraints

- 作業は`/home/naoki/spot`の中だけ。`~/go2-lab`と`~/robot-offload`は参照だけで、変更しない。動作中のVLMサーバー（コンテナ`llm`、ポート8080）を止めない。
- 移動やボタン押しを作り物のアニメーションで済ませない。ボタンは**実際の接触で反応**し、点灯する。かごはロボットを物理的に載せて運ぶ。
- ロボット側（`nav/`、`vlm/`、`mission/`、`stage3/ride.py`）には、真値も、エレベーターの内部状態（かごの位置、扉の開度、点灯の有無）も渡さない。
- ボタンの位置は、登録済みのパネル画像との照合と深度で求める。VLMには座標を出させない。
- 押し損ねたら3回まで再試行し、だめなら失敗として返す。扉が閉まり始めたら乗らずに待つ。昇降中は移動指令を止める。
- toolsには登録済みの名前だけを渡せる。同時に動かすtoolは1つ。制限時間はシミュレーション時刻で数え、失敗は理由つきで返す。
- VLMから応答がないときは、その場で停止する。自動復旧や自動帰還は作らない。APIキーを出力しない。
- Isaac Sim 6.3.0.0、Python 3.12を変えない。段階1と2のコマンドは、同じ引数で同じ動きのままにする。
- 不合格を合格に見せるためにしきい値を変えない。変える必要があれば依頼者に相談する。
- シミュレーターは同時に3本まで（ドメイン43〜45）。独立した試験は並列に動かす。

## Review Focus

1. 乗る途中で扉が閉まり始める、または扉が開いているのにかごがない → 敷居の手前で止まり、呼び直す（Task 5、7）
2. ボタンを押したのに光らない、押す前から光っている → 光を見て判定し、3回で`button_failed`。すでに光っていれば押さない（Task 6）
3. 着いた階が指示と違う、途中の階で扉が開く → 降りたあとに両方の地図と比べ、違えば`wrong_floor`。以後の移動を断る（Task 7、8）
4. かごの中に物がある → 乗らずに`car_blocked`（Task 5、7）
5. かごの中で失敗したあと、VLMが別の地点へ行こうとする、または`change_floor`をやり直す → 前者は`in_car`で断り、後者はかご内のボタンから再開する（Task 7、8）

## 決めたこと

**2階は1階の真上、床の差は3.5m。** 扉は両階とも東の壁の同じ位置。前を向いて乗り、**向きを変えず後ろ向きに降りる**。かご内の旋回は最大13cmずれるので避ける。そのため、かご内の操作盤は扉の反対側、奥の壁に付ける（報告書に書く）。

**座標**は階ごとの床を0とし、x、yは両階で共通。

| 物 | 位置と寸法（m） |
|---|---|
| 開口 | 東の壁、y 4.4〜5.6、高さ2.1 |
| 扉 | 1枚。中心(15.95, 5.0)、0.1×1.2×2.1。南へ1.2滑る。開くのに2.0秒、閉じるのに3.0秒 |
| かご | 内寸 x 16.25〜18.15、y 4.2〜5.8。床の上面は建物の床と同じ高さ（段差0） |
| 呼びパネル（各階） | 中心(16.0, 6.0, 1.0)、西向き |
| かごのパネル | 中心(18.15, 5.0, 1.0)、西向き |
| パネル | 0.20×0.30。ボタンは半径0.02、厚さ0.03、可動10mm、5mmで点灯、ばね600N/m（段階0と同じ） |
| `elevator` | (14.6, 5.0, 0°)。両階（1階は既存） |
| `elevator_call` | (15.05, 6.0, 0°)。両階。VLMには見せない |
| かごの中の立ち位置 | (17.22, 5.0, 0°) |

**エレベーターの動き:** 速さ0.5m/s、加速0.3m/s²。扉は30秒開けておき、かご内のボタンが押されたら残りを3秒にする。戸口（x 15.9〜16.25）にロボットがいる間は閉じず、閉じる途中なら開き直す（実物の光電センサーにあたる）。ボタンの光は、その階で扉が閉じ始めたときに消える。

**2階（開閉装置室）**

| 箱 | 中心 x, y | 寸法 |
|---|---|---|
| `partition_south` / `partition_north` | (9.0, 2.0) / (9.0, 8.75) | 0.2×4.0×2.5 / 0.2×2.5×2.5 |
| `switchgear_1` / `switchgear_2` | (2.6, 9.65) / (6.8, 9.65) | 3.0×0.7×2.2 |
| `battery_rack` | (4.5, 3.0) | 3.0×1.0×1.6 |
| `pillar` / `locker` | (12.0, 2.5) / (13.5, 9.7) | 0.5×0.5×2.5 / 1.2×0.6×1.9 |

外壁は1階と同じ。地点は`switchgear_1` (2.6, 8.2, 90°)、`switchgear_2` (6.8, 8.2, 90°)、`battery_rack` (4.5, 4.5, -90°)。

地図作成の順路: (14.6,5) (14.4,7.6) (11.5,7.6) (10.8,5.75) (7.2,5.75) (6.8,7.6) (1.4,7.6) (1.4,5.5) (1.4,1.2) (7.2,1.2) (7.3,5.75) (10.8,5.75) (10.6,1.4) (13.8,1.3) (14.6,3.2) (14.6,5)。計算上の壁との間隔は最小0.44m。

| 計器 | 表示名 | 中心 | 範囲 | 数字／目盛り | 上限 | 既定 |
|---|---|---|---|---|---|---|
| `switchgear_1_voltage` | 開閉装置1 電圧計 | (2.6, 9.27, 1.2)、-90° | 0〜10 kV | 1／0.2 | 7.5 | 6.6 |
| `switchgear_2_temp` | 開閉装置2 温度計 | (6.8, 9.27, 1.2)、-90° | 0〜100 °C | 10／2 | 80 | 45 |

設備の表面温度は`switchgear_1` 38、`switchgear_2` 40、`battery_rack`（蓄電池）30 °C。しきい値は75 °C。

**見え方:** 2階の床が1階を暗くし、画面も隠すので、ロボットがいない階は**描画だけ**を消す（接触は残す）。昇降中は両方を描く。

## ファイル構成

```
spotdemo/building.py       Floor、FLOORS、2階（既存に追加）
spotdemo/elevator.py       寸法、扉・かご・点灯の状態遷移（計算だけ）
spotdemo/panel.py          パネルの登録、絵、照合、点灯の判定（計算だけ、cv2）
spotdemo/boarding.py       LiDARから扉とかごを見る、乗り降りの速度指令（計算だけ）
spotdemo/floor_match.py    LiDARの点と地図の一致率（計算だけ）
spotdemo/lift_eval.py      R7の採点（計算だけ）
spotdemo/sim/elevator.py   かご、扉、ボタンをステージに置いて動かす
mission/press.py           パネルを探して押し、光を確かめる
mission/lift.py            change_floorの手順
stage3/ride.py             VLMなしで階を往復する（コンテナ側。R7の測定用）
stage3/run.py              まとめて起動、採点、終了
```

既存で変えるもの: `stage1/sim.py`、`stage1/run.py`、`spotdemo/{meters,thermal,nav_eval,inspect_eval}.py`、`spotdemo/sim/{rig,ros_io,drive}.py`、`nav/navigator.py`、`mission/{hand,robot,tools,report,loop}.py`、`stage2/{instruct,run}.py`。`stage1/sim.py`は`--elevator`を付けたときだけ2階とエレベーターを置く。

---

### Task 1: 2階の登録

**Files:** Modify `spotdemo/{building,meters,thermal,nav_eval,inspect_eval}.py`、`mission/tools.py`、`nav/navigator.py`。Test `tests/test_building.py`、`tests/test_meters.py`、`tests/test_thermal.py`

**Interfaces (Produces):**
- `Floor(number: int, z: float, boxes: tuple[Box, ...], points: dict[str, Pose2D], mapping_route: tuple)`（frozen）、`FLOORS: dict[int, Floor]`、`FLOOR_HEIGHT_M = 3.5`
- `FLOOR1`、`POINTS`、`MAPPING_ROUTE`は`FLOORS[1]`の別名として残す。`FLOOR1`の`wall_east`は、開口をはさむ`wall_east_south`、`wall_east_north`、`elevator_lintel`（高さ2.1〜2.5）に分ける。`elevator_door`は残す（閉じた扉）
- `SERVICE_POINTS = {"elevator_call"}`。`mission/tools.py`の選択肢と`list_points`から除く
- `Meter`と`Equipment`に`floor: int = 1`。`METERS`と`EQUIPMENT`は両階を持つ
- `meters_on(floors) -> dict[str, Meter]`、`equipment_on(floors) -> dict[str, Equipment]`。段階2の経路（`list_points`、報告書、採点、`--meter-sweep`、`--hot`）は`floors=(1,)`を既定にする

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_both_floors_can_be_walked():
    for floor in FLOORS.values():
        assert all(clearance(p, floor.boxes) > 0.25 for p in floor.points.values())
        # mapping_routeの各区間を進行方向の向きでたどる → clearance > 0.2
def test_the_elevator_is_at_the_same_place_on_both_floors():
    for name in ("elevator", "elevator_call"):
        assert FLOORS[1].points[name] == FLOORS[2].points[name]
def test_the_closed_door_leaves_no_gap_in_floor_1():
    # 既存の地図と同じ見え方: homeとelevatorでのideal_scanが、変更前のFLOOR1と1cm以内
def test_every_meter_hangs_on_its_equipment_and_is_seen_from_its_point(): ...  # 既存の試験を両階に広げる
def test_stage_2_still_offers_floor_1_only():
    assert {m for m in meters_on((1,))} == {"transformer_1_temp", "switchboard_current"}
```

3つ目の「変更前」は、`wall_east`を1枚に戻した箱の列をテストの中で作る。`PATROL`が全地点を含むという既存の試験は、`SERVICE_POINTS`を除いた比較に直す。

- [ ] **Step 2:** `uv run --no-sync pytest -q tests/test_building.py` → `FLOORS`がなく失敗
- [ ] **Step 3:** 実装 → 全テストが合格
- [ ] **Step 4:** 新しい電圧計が読めるかを`stage2/dials.py`で12枚確かめる（値は範囲の3〜97%を12等分）。Expected: 読めた値がすべて5%以内、読み取り不可は2枚まで。届かなければ文字盤を変えず、結果を記録して相談する
- [ ] **Step 5:** コミット `feat: a second floor with switchgear`

### Task 2: エレベーターの論理

**Files:** Create `spotdemo/elevator.py`。Test `tests/test_elevator.py`

**Interfaces (Produces):**
- 定数 `CAR_X = (16.25, 18.15)`、`CAR_Y = (4.2, 5.8)`、`DOOR_X = 15.9`、`DOOR_Y = (4.4, 5.6)`、`DOORWAY_X = (15.9, 16.25)`、`IN_CAR = Pose2D(17.22, 5.0, 0.0)`、`CAR_WALLS: tuple[Box, ...]`
- `Elevator(floor: int = 1, dwell_s: float = 30.0)`。`.press(button: str)`（`hall_1`、`hall_2`、`car_1`、`car_2`）、`.step(dt, doorway_busy: bool)`
- 読み取り: `.z -> float`、`.vz -> float`、`.opening -> dict[int, float]`（各階の扉、0〜1.2m）、`.lit -> set[str]`

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_a_call_brings_the_car_and_then_opens(): ...      # 1階にいて2階から呼ぶ → 着く前は2階の扉が0
def test_a_door_is_only_open_where_the_car_stands():
    # 乱数の押し順100通り×200秒: 扉が開いているなら必ず |z - 階の高さ| < 1mm、かつ vz == 0
def test_the_car_never_moves_with_a_door_open(): ...       # 同上
def test_speed_and_acceleration_are_kept(): ...            # |vz| <= 0.5、|Δvz| <= 0.3*dt（+1e-9）
def test_the_door_waits_thirty_seconds_or_three_after_a_car_button(): ...
def test_a_busy_doorway_keeps_or_reopens_the_door(): ...
def test_the_light_stays_until_the_door_begins_to_close(): ...
def test_pressing_the_present_floor_reopens_the_door(): ...
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装（状態は`closed`、`opening`、`open`、`closing`、`moving`。`z`は台形の速度で求める）→ 8 passed
- [ ] **Step 4:** コミット `feat: how the elevator behaves`

### Task 3: パネルを見分ける

**Files:** Create `spotdemo/panel.py`。Test `tests/test_panel.py`

**Interfaces (Produces):**
- `Panel(name, title, mark, centre: Triple, buttons: dict[str, tuple[float, float]])`。`PANELS`は`hall_1`（HALL、大きな1）、`hall_2`（HALL、大きな2）、`car`（CAR）。ボタンはパネル中心から見て右と上へのずれで、呼びボタンが(-0.03, 0)、かごの2Fが(-0.03, 0.05)、1Fが(-0.03, -0.05)
- `draw_panel(panel) -> Image`（2000px/m）
- `locate(rgb, panel: Panel) -> dict[str, tuple[float, float]] | None`。ボタンごとの画素位置
- `is_lit(rgb, at: tuple[float, float], radius_px: float) -> bool`。中心の円の緑の平均が、赤と青の1.3倍を超える

照合の規則: SIFTと比0.75の対応付け、RANSAC（3px）。一致12点以上のパネルだけを候補にし、元の絵へ写し戻した画像との正規化相関を求める。**登録した3枚すべてで比べ、求めるパネルが最も高く、かつ0.6以上のときだけ受け入れる。** 深度から求めた位置が、登録位置から0.30mを超えて離れていれば別の物とみなす。

- [ ] **Step 1: 失敗するテストを書く**（`test_panel.py`。絵を斜めから見た画像を作る。距離0.35〜0.65m、向き±20度、明るさ0.5〜1.2倍、点灯あり・なし、種0で60枚）

```python
def test_every_button_is_found_to_two_millimetres(): ...
def test_no_panel_is_taken_for_another(): ...        # 60枚 × 残り2種 → すべてNone
def test_a_bare_wall_has_no_panel(): ...
def test_light_is_told_from_dark(): ...
def test_a_covered_panel_is_not_found(): ...         # 6割を箱の色で隠す → None
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** `panel.py`を実装 → 5 passed。コミット `feat: find a registered panel and its lights`

### Task 4: シミュレーターのエレベーター

**Files:** Create `spotdemo/sim/elevator.py`。Modify `stage1/sim.py`、`spotdemo/sim/{rig,ros_io,drive}.py`、`stage1/run.py`（`map --floor N`）、`stage1/drive_map.py`の呼び出し。Create `maps/floor2.{pgm,yaml}`、`maps/floor2_origin.json`

**Interfaces:**
- Consumes: Task 1の`FLOORS`、Task 2の`Elevator`、Task 3の`PANELS`と`draw_panel`
- Produces: `SimElevator(logic: Elevator, dead: set[str])`、`.step(dt, robot: Pose2D, robot_z: float)`（論理を進め、かごと扉を動かし、ボタンの押し込みを`press`へ渡す。`dead`のボタンは押しても反応しない）
- `sim.py`の引数: `--elevator`、`--car-at FLOOR`、`--dwell S`、`--dead-button NAME`、`--start-floor N`、`--in-car-box`（かごの中に0.5m角の箱）
- topic `/hand/force`（`std_msgs/Float32`、50Hz。手首リンクの接触センサー。標準偏差0.2Nの雑音を足し、0未満は0）
- `truth.npz`に`floor`（足元の階。昇降中は0）、`z`、`car_z`、`doors`（時刻×2）、`pressed`（ボタン名と時刻）を足す

作り方:
- かごは剛体（800kg）と、世界につないだ上下のスライド軸。剛性4e6、減衰2e5、目標の位置と速度を毎フレーム渡す
- 扉は運動学的な剛体。ボタンは`stage0/press.py`の`Button`と同じ寸法とばねで、呼びボタンは世界、かごのボタンはかごにつなぐ
- `base_link`の高さと転倒の判定は、足元の床からの高さで求める。足元は、体の中心がかごの内側なら`car_z`、そうでなければ近い方の階
- `thermal_image`と`Dials`は、その階のz を足して扱う
- アームの前腕と手先に接触形状（カプセル）を付け、胴体、脚、アームどうしとの接触は除く（段階0の引き継ぎ）

- [ ] **Step 1:** 全テストと、アームの接触形状を付けた`stage2/run.py arm`、`stage1/run.py patrol`（種11、箱なし。種12、`aisle`の箱）を並列に実行 → 3本ともPASS。段階1と2が壊れていないことの確認を兼ねる。歩行が崩れる場合は接触形状を外し、Task 7の採点でアームとかごの間隔を計算して代える（台帳に記録）
- [ ] **Step 2:** `--elevator`で1階の`IN_CAR`に置き、`car_2`を押したことにして2階へ運び、0.3m/sで後ろへ2.6m歩かせる。かごの初期位置と加速は設計値。種を変えて3本並列。Expected: 3本とも転倒0、昇降中の横ずれ1cm以下、2階の床に立つ
- [ ] **Step 3:** 手先カメラの映像を保存し、パネルの向き、文字、点灯前後の色を目で確かめる（文字が鏡像でないこと）
- [ ] **Step 4:** `stage1/run.py map --floor 2 --name map2 --seed 1`と種2を並列に実行し、`elevator`から始めて2階の地図を作る。Expected: `evaluate_map`が2本ともPASS。誤差の小さい方を`maps/floor2.*`にする
- [ ] **Step 5:** コミット `feat: an elevator that carries the robot`

### Task 5: 扉とかごを見る、乗り降りする

**Files:** Create `spotdemo/boarding.py`、`spotdemo/floor_match.py`。Test `tests/test_boarding.py`、`tests/test_floor_match.py`

**Interfaces (Produces):**
- `door_gap(scan: np.ndarray, pose: Pose2D) -> float`。開口（y 4.4〜5.6）のうち、`DOOR_X`より0.3m以上奥まで見通せる連続した幅（m）。`scan`は720本、`pose`は建物座標
- `DoorWatch().update(t, gap) -> str`: `closed`、`moving`、`open`。`open`は、幅1.1m以上が0.5秒続いたとき。幅が0.05m以上狭まれば直ちに`moving`
- `car_is_free(scan, pose) -> bool`。かごの内側（壁から0.10m以上離れた所）に点が3つ以上あれば`False`
- `pose_in_car(scan, guess: Pose2D) -> Pose2D | None`。奥と左右の壁に合わせた位置。`CAR_WALLS`への`fit_pose`を使い、一致した点が60%未満なら`None`
- `steer(at: Pose2D, goal: Pose2D, backwards: bool) -> tuple[float, float, float] | None`。前後は0.3m/s、横は±0.15m/s以下、旋回は±0.3rad/s以下。前後の残りが0.08m以下で`None`（滑る分を見込んで手前で止める）
- `floor_match.share(points: np.ndarray, pose: Pose2D, grid, resolution, origin) -> float`。地図の占有セルから0.15m以内にある点の割合

- [ ] **Step 1: 失敗するテストを書く**（`ideal_scan`に標準偏差1cmの雑音を足す）

```python
def test_the_gap_is_measured_from_wherever_the_robot_waits():
    # 扉0、0.4、0.8、1.2m × 位置ずれ±0.2m、±8度 → 誤差0.10m以内
def test_a_door_that_begins_to_close_is_not_open(): ...
def test_a_box_in_the_car_is_seen_and_the_walls_are_not_a_box(): ...
def test_an_empty_shaft_is_not_a_car():
    # 扉は開き、かごの壁がない → pose_in_carはNone、car_is_freeに関係なく乗らない
def test_the_place_in_the_car_is_known_to_three_centimetres(): ...     # ±0.15m、±8度の初期値
def test_steering_ends_near_the_goal_without_touching():
    # 1階のelevatorからIN_CAR、IN_CARから2階のelevatorへ。始点±0.12m、±5度の100通りを
    # 速度指令どおりに積分 → 終点0.10m以内、CAR_WALLSと開いた扉との間隔 > 0.08m
def test_the_right_floor_matches_better_than_the_other():
    # 両階のelevator付近60通り → 正しい階 >= 0.85、かつもう一方より0.1以上高い
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 7 passed
- [ ] **Step 4:** コミット `feat: see the door and the car, and steer through`

### Task 6: ボタンを押す

**Files:** Create `mission/press.py`。Modify `mission/hand.py`。Test `tests/test_press_panel.py`

**Interfaces:**
- Consumes: Task 3の`PANELS`、`locate`、`is_lit`
- Produces:
- `Hand.force() -> float`、`Hand.follow(q)`（待たずに目標を送る）
- `press_button(robot: SpotRobot, button: str) -> str | None`。`None`は点灯を確かめたとき。理由は`panel_not_found`、`button_failed`、`arm_failed`、`camera_down`、`fell`、`localization_lost`

押し方: 見る姿勢はパネルから0.40m（`gaze.view`）。押す前に光っていれば、押さずに成功を返す。押すのは既存の`PressController`を胴体座標で使い、指先は`joint_states`の角度から、力は`/hand/force`から得る。1回ごとに見直し、点灯していなければ探すところから繰り返す（合計3回）。終わったら必ずアームを`STOW`へ戻す。

- [ ] **Step 1: 失敗するテストを書く**（`test_press_panel.py`。`tests/test_robot_aim.py`と同じやり方で、絵と力を返す偽の手を使う）

```python
def test_a_press_that_lights_the_button_succeeds(): ...
def test_a_lit_button_is_not_pressed_again(): ...
def test_a_dead_button_is_tried_three_times():       # 理由はbutton_failed、押した回数は3
def test_something_in_front_of_the_button_ends_the_push(): ...   # early_contact → 押し込まない
def test_the_arm_is_stowed_whatever_happens(): ...   # 各理由と例外で確かめる
```

- [ ] **Step 2:** 失敗を確認 → 実装 → 5 passed
- [ ] **Step 3:** Isaac Simで、`elevator_call`とかごの中から押す。初期位置を(±0.12m, ±8度)ずらした4通りを、呼びボタン2通り、かごの2Fと1Fに割り当てる。Expected: 4通りとも点灯。最大の力は40N未満。`--dead-button hall_1`では`button_failed`でアームを戻す
- [ ] **Step 4:** コミット `feat: press a button found by the camera`

### Task 7: 階を移動する（R7）

**Files:** Create `mission/lift.py`、`spotdemo/lift_eval.py`、`stage3/ride.py`、`stage3/run.py`。Modify `nav/navigator.py`、`mission/robot.py`。Test `tests/test_lift.py`、`tests/test_lift_eval.py`、`tests/test_no_truth.py`

**Interfaces:**
- Consumes: Task 3、5、6のすべて
- Produces（`Navigator`）: `.floor: int`、`.pose() -> Pose2D | None`（建物座標）、`.scan() -> tuple[np.ndarray, Pose2D] | None`（呼び出し後に届いた720本と、そのときのオドメトリ）、`.drive(vx, vy, wz)`（`/cmd_vel`へ直接。Nav2の目標がないときだけ）、`.use_floor(floor: int, believed: Pose2D) -> str | None`（`map_server/load_map`、両方のコストマップの消去、初期位置、LiDARでの位置合わせ5秒）
- `Lift(robot, clock).change_floor(floor: int) -> str | None`。成功は`None`
- `SpotRobot.at`はかごの中で`"car"`。`SpotRobot.floor`を足す
- `evaluate_rides(truth, claims) -> dict`

手順（`change_floor`、制限240秒）:

1. `elevator_call`へ`go_to`し、`hall_N`を押す
2. `elevator`へ`go_to`し、扉が`open`になるまで待つ（最大60秒）。`car_is_free`でなければ`car_blocked`
3. `steer`で`IN_CAR`へ進む。**戸口に入る前（体の前端がx 15.8より手前）に`open`でなくなれば止まり、`elevator`へ下がって2へ戻る。** 戸口に入ったあとは進み切る。扉が閉じたら1からやり直し、合計3回で`door_missed`
4. 止まって`pose_in_car`で確かめ、位置0.15m、向き8度を超えていれば直す（2回まで）。直らなければ`off_target`
5. `car_N`を押す。扉が`closed`になり、次に`open`になるまで動かない（最大60秒、超えれば`door_timeout`）
6. `pose_in_car`の位置を基準に、オドメトリで`elevator`まで後ろへ下がる
7. `use_floor(N, 今の位置)`のあと、両方の地図で`share`を比べる。指示した階が高く、かつ0.7以上なら終わり。そうでなければ`wrong_floor`

どの段階でも、転倒は`fell`、押せない理由はTask 6のまま返し、制限時間を超えたら`timeout`とする。かごの中で失敗したら`at = "car"`のまま止まり、次の`change_floor`は4から始める。

- [ ] **Step 1: 失敗するテストを書く**（偽のロボットと、Task 2の`Elevator`を時計で動かす）

```python
def test_up_and_down_again(): ...                         # 2回ともNone、floorは2、1
def test_it_does_not_enter_while_the_door_closes(): ...   # dwell_s=6 → 戸口に入らず、呼び直して乗る
def test_after_three_missed_doors_it_gives_up(): ...      # door_missed、at == "elevator"
def test_it_stands_still_from_the_button_to_the_open_door():
    # 5の間に送った速度はすべて0
def test_a_box_in_the_car_keeps_it_out(): ...             # car_blocked
def test_the_wrong_floor_is_noticed(): ...                # かごが1階で開き直す → wrong_floor
def test_a_failure_in_the_car_can_be_resumed(): ...       # 1回目button_failed、at == "car"、2回目None
def test_a_fall_ends_it_at_once(): ...
```

`tests/test_no_truth.py`の対象に`stage3/ride.py`を足し、`car_z`、`doors`、`SimElevator`という語も禁じる。

- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3: 採点のテストを書いて実装する。** `evaluate_rides`は、1回ごとに次をすべて満たせば合格とする: 申告どおりの階に真値でもいる。`hall`と`car`のボタンが接触で押された。**昇降中（`vz`≠0）の体の移動が1cm以下で、速度指令が0**。降りたあとの自己位置の誤差が0.20m以下。転倒なし。その時刻の扉の位置を含む壁との間隔が正。テストは、良い記録が合格し、各条件を1つずつ壊すと不合格になること、乗車の記録が0件なら不合格になること
- [ ] **Step 4:** `stage3/run.py ride`を種71、72、73で並列に実行する。`home`から始め、2階の`switchgear_1`まで行って`home`へ戻る（1本で昇降2回）。かごの初期位置は1階、2階、1階。Expected: 6回の昇降がすべて合格し、`go_to`もすべて到着
- [ ] **Step 5:** 失敗時の動きを並列に確かめる。(a) `--dwell 8` → 乗り遅れても呼び直して到着するか、`door_missed`で戸口の外に立つ。挟まれない (b) `--dead-button car_2` → `button_failed`、かごの中で立ったまま (c) `--in-car-box` → `car_blocked`、かごに入らない
- [ ] **Step 6:** コミット `feat: ride the elevator without help`

### Task 8: VLMに2つの階を任せる

**Files:** Modify `mission/{tools,report,loop}.py`、`stage2/{instruct,run}.py`、`spotdemo/inspect_eval.py`。Test `tests/{test_tools,test_report,test_loop,test_inspect_eval}.py`、`tests/fakes.py`

**Interfaces (Produces):**
- `Toolbox(robot, client, log, floors: tuple[int, ...] = (1,))`、`schema(floors)`。`floors=(1,)`では段階2と同じ7つのtool、`(1, 2)`では次の2つを足す
- `change_floor(floor)`: `"1F"`、`"2F"`。同じ階なら何もせず`ok`。失敗は`Lift`の理由
- `press_button(button)`: `hall_call`、`car_1F`、`car_2F`。`elevator_call`かかごの中にいなければ`not_here`。説明に「階の移動には`change_floor`を使う」と書く
- `go_to`: 別の階の地点は`other_floor`、かごの中では`in_car`、`wrong_floor`のあとは`localization_lost`
- `return_home`: 2階かかごの中にいれば、先に`change_floor(1)`を行う
- `render(..., floors=(1,))`: 階ごとの見出しで全項目を並べる。行けなかった階は「未点検」か、記録された理由
- `instruct.py --floors 1 2`、`stage2/run.py mission --floors 1 2`（`sim.py`に`--elevator`を付ける）。tool呼び出しの上限は1階だけなら40、両階なら70

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_one_floor_offers_the_same_tools_as_before(): ...
def test_a_point_on_the_other_floor_is_refused_without_moving(): ...
def test_nothing_but_the_elevator_moves_it_out_of_the_car(): ...
def test_going_home_from_above_takes_the_elevator(): ...
def test_a_failed_ride_leaves_the_upper_floor_not_inspected_with_the_reason(): ...
def test_the_report_lists_both_floors(): ...
def test_a_two_floor_mission_fails_when_the_upper_floor_was_left_out(): ...   # evaluate_mission
```

- [ ] **Step 2:** 失敗を確認 → 実装 → 全テストが合格
- [ ] **Step 3:** 偽のロボットと実際のVLMで、「1階と2階の計器を確認して、異常があれば報告して」を3回並列に実行 → 3回とも両階を点検して`reported`。`change_floor`の失敗を1回返す場合も試し、続けるか、理由を書いて終わることを確かめる
- [ ] **Step 4:** 通しの巡視を種81、82、83で並列に実行する。81は異常なし、82は`switchgear_2=92`の過熱、83は過熱と通路の箱。Expected: 3本とも昇降2回が合格し、報告書まで到達して`home`に戻る。項目ごとの正否はそのまま記録する（段階2で、検針は約6回に1回が読み取り不可）
- [ ] **Step 5:** コミット `feat: the VLM inspects both floors`

### Task 9: 確認と報告

**Files:** Create `docs/stage3-report.md`。Modify 設計書（8章の「昇降中や敷居で転ぶ」、10章）

- [ ] **Step 1:** 段階1と2の再確認を並列に実行する: `stage1/run.py patrol`（種11）、`stage2/run.py mission --hot transformer_2=92`（種42）、`stage2/run.py meters`（種28）→ 前回と同じ判定か、違いを記録
- [ ] **Step 2:** 両階の巡視を`--gui`で1回実行し、呼びボタン、乗車、2階での検針、報告書の画面を保存する。Isaac Simのウィンドウだけを撮り、RVizが重ならないようにする
- [ ] **Step 3:** 報告書を書く。R7の全昇降の一覧（種、向き、かかった時間、押した回数、最大の力、停止位置の誤差、最小の間隔、合否）、失敗時の動き、見つかった問題、制限（かごの操作盤は奥の壁、後ろ向きに降りる、扉を開けておく時間は30秒、ほかの利用者はいない、エレベーターは自作）、段階4への引き継ぎ（通しの所要時間、R12の見込み）
- [ ] **Step 4:** 全テスト → 合格。自分のコンテナが残っていないこと、APIキーが`results/`にないことを確認 → コミット `docs: stage 3 results and decision`

## 判定

- R7: 6回の昇降がすべて合格 → 段階4（画面、通し運転、録画、手順書）の計画へ進む
- 6回のうち失敗が出た場合は、原因を直して**新しい種で6回**やり直し、前の失敗も報告書に載せる。直らなければ結果を見せて相談する
- 両階の巡視が報告書まで届かない → R7とは分けて報告し、段階4の前に直すかを相談する
