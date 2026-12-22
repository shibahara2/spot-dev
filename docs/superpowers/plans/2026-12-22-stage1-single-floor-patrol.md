# 段階1: 1フロア巡回 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** アーム付きSpotが屋内変電所の1階の地図を作り、その地図で自己位置を推定しながら点検地点を1周し、地図にない箱を迂回する（要件R1〜R4）。

**Architecture:** シミュレーター（ホスト）は点群・オドメトリ・TF・時刻を出し、`/cmd_vel`だけを受け取る。ROS 2コンテナ側で点群を2次元スキャンに変え、slam_toolboxで地図を作り、AMCLとNav2で走る。真値は評価用の記録ファイルにだけ書き、ROS 2には流さない。

**Tech Stack:** 段階0の構成に、`ros-jazzy-navigation2`、`ros-jazzy-nav2-bringup`、`ros-jazzy-nav2-simple-commander`、`ros-jazzy-slam-toolbox`、`ros-jazzy-rviz2`、`ros-jazzy-teleop-twist-keyboard`を加える

**Spec:** `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（段階1の対象はR1〜R4、5.1〜5.3）

## 段階0から分かっていること

- 詳細は`docs/stage0-report.md`。その場旋回で4秒に0.19〜0.58mずれ、旋回は指令より10〜25%遅い。胴体は最大0.25rad傾く。
- 実時間比は1本で約0.7、3本同時で約0.35。同じ条件の結果は完全に同じになるので、試行ごとに乱数の種か条件を変える。
- Isaac Sim付属の`rclpy`は`isaacsim.ros2.core/jazzy/rclpy`にあり、uv環境のPythonで発行と受信の処理ができることを確認した（1回0.13ms）。
- Nav2とslam_toolboxのaarch64版がaptにある（Nav2 1.3.14、slam_toolbox 2.8.5）。

## Global Constraints

- 作業は`/home/naoki/spot`の中だけ。`~/go2-lab`と`~/robot-offload`は参照だけで、変更しない。
- 動作中のVLMサーバー（コンテナ`llm`、ポート8080）と8081のサーバーを止めない。止めてよいのは自分で起動したものだけ。
- ロボットの姿勢を直接書き換えて動かすことを禁じる（起動時の配置は除く）。
- 真値は評価と、地図作成時の「操縦者の目」の代わりにだけ使い、報告に明記する。SLAM、AMCL、Nav2には渡さない。
- Isaac Sim 6.3.0.0、Python 3.12、torch 2.11.0（cu130）を変えない。
- ROS 2は`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`、UDPのみのFast DDS設定。`ROS_DOMAIN_ID`は既定42、並列の試験では43〜45。
- ROS 2のノードはすべて`use_sim_time: true`。制限時間もシミュレーション時刻で数える。
- スクリプトは`results/<名前>.json`に`{"passed": bool, "metrics": {...}}`を書き、合格なら終了コード0、不合格なら1を返す。
- 不合格を合格に見せるためにしきい値を変えない。変える必要があれば依頼者に相談する。
- 停止位置の誤差は20cm以内（R3）。Nav2側の到着判定は10cmとし、差を自己位置の誤差に充てる。

## Review Focus

1. Nav2が落ちた、または`/cmd_vel`が途切れた → 0.5秒以内に停止指令になる（Task 2）
2. 自己位置がずれたまま「到着」と報告する → 真値と比べて不合格にする。初期位置を0.5m・15度ずらしても到着できる（Task 6）
3. 目的地への道がすべてふさがれた → 制限時間内に`unreachable`で止まり、押し続けない（Task 7）
4. 胴体が傾いて床が障害物に見える → 傾きを補正してから高さで切り出す（Task 3）
5. 移動中に転倒した → `fell`で失敗し、歩行指令を止める（Task 2、6）

## ファイル構成

```
spotdemo/building.py        建物の寸法、設備、点検地点（計算だけ）
spotdemo/velocity_loop.py   実際の速度を指令に合わせる補正（計算だけ）
spotdemo/odometry.py        誤差つきオドメトリ（計算だけ）
spotdemo/scan.py            点群から2次元スキャン（計算だけ）
spotdemo/map_eval.py        地図の採点（計算だけ）
spotdemo/nav_eval.py        到着、接触、転倒の採点（計算だけ）
spotdemo/sim/building.py    建物をステージに置く
spotdemo/sim/ros_io.py      /odom、TF、/cmd_velの入出力
stage1/sim.py               シミュレーター本体
stage1/turn.py              旋回ずれの試験
stage1/drive_map.py         地図作成時の操縦役
stage1/patrol.py            巡回と結果の報告（コンテナ側）
stage1/run.py               シミュレーターとコンテナをまとめて起動・終了
nav/navigator.py            go_to(point)（コンテナ側。段階2のtoolが使う）
nav/scan_node.py            scan.pyをROS 2につなぐ
nav/*.launch.py、nav/*.yaml Nav2とslam_toolboxの起動と設定
maps/floor1.{yaml,pgm}      作った地図
```

## 建物1階（座標はm、原点は南西の内側の角、x東、y北）

| 物 | 中心 (x, y) | 大きさ (x, y, 高さ) |
|---|---|---|
| 内寸 | - | 16 × 10、壁の厚さ0.2、高さ2.5 |
| 仕切り壁 | x=10 | 開口はy 1.5〜3.5とy 6.5〜8.5の2か所 |
| 変圧器1 | (3.5, 5.0) | 2.0 × 1.6 × 1.8 |
| 変圧器2 | (7.0, 5.0) | 2.0 × 1.6 × 2.0 |
| 配電盤 | (4.0, 9.65) | 3.0 × 0.7 × 2.0 |
| 制御盤 | (8.0, 0.3) | 1.6 × 0.6 × 2.0 |
| 柱 | (13.0, 8.0) | 0.5 × 0.5 × 2.5 |
| 長椅子 | (12.5, 0.3) | 1.5 × 0.5 × 0.5 |
| エレベーター扉（閉） | (15.95, 5.0) | 0.1 × 1.2 × 2.1 |

点検地点（ロボットの胴体中心と向き）: `home` (1.5, 2.0, 0°)、`transformer_1` (3.5, 3.2, 90°)、`elevator` (14.6, 5.0, 0°)、`transformer_2` (7.0, 6.8, -90°)、`switchboard` (4.0, 8.2, 90°)。巡回はこの順で、最後に`home`へ戻る。設備の形は箱でよい。計器の文字盤は段階2で足す。

---

### Task 1: 建物と点検地点

**Files:** Create `spotdemo/building.py`、`spotdemo/sim/building.py`。Test `tests/test_building.py`

**Interfaces (Produces):**
- `Box(name: str, centre: tuple[float,float,float], size: tuple[float,float,float], colour: tuple[float,float,float])`（frozen dataclass）
- `FLOOR1: tuple[Box, ...]`、`Pose2D(x, y, yaw)`、`POINTS: dict[str, Pose2D]`、`PATROL: tuple[str, ...]`、`MAPPING_ROUTE: tuple[tuple[float, float], ...]`（値はTask 5の通過点）
- `FOOTPRINT: np.ndarray`（胴体座標の四隅。前0.55、後0.75、左右0.28。後ろは寝かせたアームを含む）
- `clearance(pose: Pose2D, boxes) -> float`（外形と箱の最短距離。重なれば負または0）
- `spotdemo.sim.building.build(boxes) -> None`、`place_box(name, centre, size) -> None`（衝突形状つき）

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_mapping_route_is_free(): ...  # Task 5の通過点を結ぶ線上を0.1m刻みで、進行方向を向いて clearance > 0.2

def test_every_point_is_free():
    assert all(clearance(p, FLOOR1) > 0.25 for p in POINTS.values())

def test_clearance_sees_an_overlap():
    assert clearance(Pose2D(3.5, 5.0, 0.0), FLOOR1) <= 0

def test_clearance_uses_heading():
    wall = [Box("w", (1.0, 0.0, 1.0), (0.2, 4.0, 2.0), (1, 1, 1))]
    assert clearance(Pose2D(0, 0, 0), wall) == pytest.approx(0.35)
    assert clearance(Pose2D(0, 0, np.pi / 2), wall) == pytest.approx(0.62)

def test_patrol_starts_and_ends_at_home():
    assert PATROL[0] == PATROL[-1] == "home" and set(PATROL) == set(POINTS)
```

- [ ] **Step 2:** `uv run --no-sync pytest -q tests/test_building.py` → ImportErrorで失敗
- [ ] **Step 3:** 上の表の値で実装する。`clearance`は凸多角形どうしの分離軸で重なりを調べ、重ならなければ辺と頂点の最短距離を返す
- [ ] **Step 4:** 同じコマンド → 5 passed
- [ ] **Step 5:** コミット `feat: substation floor 1 layout`

### Task 2: 旋回ずれの補正と、ロボットの入出力

**Files:** Create `spotdemo/velocity_loop.py`、`spotdemo/odometry.py`、`spotdemo/sim/ros_io.py`、`stage1/turn.py`、`stage1/sim.py`。Modify `scripts/env.sh`、`scripts/ros.sh`（`ROS_DOMAIN_ID`は設定済みならそれを使い、なければ42）。Test `tests/test_velocity_loop.py`、`tests/test_odometry.py`

**Interfaces:**
- Consumes: `SpotRig.set_command/base_pose/plant`、`World`、`attach_sensors(rig)`、`build(FLOOR1)`
- Produces:
  - `VelocityLoop(ki=0.8, limit=(0.25, 0.25, 0.4), window_s=0.5).update(wanted, measured, dt) -> np.ndarray`。指令に積分補正を足す。`measured`は直近0.5秒の平均。補正は`limit`で頭打ち。`wanted`がすべて0なら補正も0に戻す
  - `Odometry(seed).update(true_pose: Pose2D) -> Pose2D`。移動量に系統誤差1.5%と標準偏差2%、旋回量に標準偏差2%、1m進むごとに標準偏差0.003radを加えて積算する
  - `RosIO(rig, seed).step()`。`/odom`（50Hz）、TF `odom→base_footprint→base_link→lidar`を出し、`/cmd_vel`（`Twist`）を受けて`VelocityLoop`を通す。`/robot/fallen`（`Bool`）を出す
  - `stage1/sim.py`の引数: `--headless --seed N --seconds S --name NAME --box NAME X Y SX SY SZ TRIGGER`（複数可）。`results/<name>_truth.npz`に`t, x, y, yaw, height, tilt`とコマンドを記録

`base_footprint`は水平で高さ0。`base_footprint→base_link`に高さとロール・ピッチを入れる。ロール・ピッチと高さは真値に標準偏差0.005radと0.005mの誤差を足す（実機では内蔵IMUと脚の角度から得られる値の代わり。報告に書く）。補正に使う速度もオドメトリから作り、真値は使わない。

- [ ] **Step 1: 失敗するテストを書く**

```python
def run_plant(gain, bias, wanted, seconds=6.0, dt=0.02): ...  # 1次遅れ0.3sの模擬ロボット。最後の2秒の平均速度を返す

def test_loop_removes_sideways_creep_while_turning():
    v = run_plant(gain=(1, 1, 0.8), bias=(0.1, -0.1, 0), wanted=(0, 0, 0.5))
    assert np.allclose(v, (0, 0, 0.5), atol=0.03)

def test_correction_is_bounded():
    loop = VelocityLoop()
    for _ in range(5000):
        out = loop.update(np.array([0.3, 0, 0]), np.zeros(3), 0.02)
    assert out[0] <= 0.3 + 0.25 + 1e-9

def test_zero_command_stays_zero():
    loop = VelocityLoop()
    loop.update(np.array([0.3, 0, 0]), np.zeros(3), 0.02)
    assert np.all(loop.update(np.zeros(3), np.array([0.1, 0, 0]), 0.02) == 0)

def test_odometry_drifts_but_not_wildly():   # 種0〜19で10m直進
    errors = [...]                            # 終点の誤差(m)
    assert 0.05 < np.mean(errors) < 0.6 and len(set(errors)) == 20

def test_standing_still_adds_no_error(): ...  # 同じ姿勢を1000回入れて、出力が動かない
```

- [ ] **Step 2:** 実行して失敗を確認
- [ ] **Step 3:** 純粋な2つのモジュールを実装 → 5 passed
- [ ] **Step 4:** `stage1/turn.py`を書く。引数`--wz --lead`。`lead`の速度で2秒歩いた直後に`wz`で4秒旋回し、`evaluate_walk`の`turn_shift_m`と`yaw_ratio`を出す。合格: 転倒なし、ずれ0.15m以下、`yaw_ratio`が0.9〜1.1
- [ ] **Step 5:** 6条件（`wz`=±0.3、±0.5、`lead`=0と0.4を組み合わせ、±0.3は`lead`=0.4だけ）を3本ずつ並列で実行 → 6条件すべてPASS。届かない場合は、アームの構えを変えてずれを比べ、結果を記録してから値を決める
- [ ] **Step 6:** `ros_io.py`と`sim.py`を実装。`/cmd_vel`が0.5秒（シミュレーション時刻）来なければ速度0。高さ0.30m未満または傾き0.60rad超で転倒とし、以後の指令を無視して`plant()`する
- [ ] **Step 7:** 途切れの試験。`stage1/sim.py`を動かし、コンテナから`/cmd_vel`を0.3m/sで3秒送って止める。Expected: 記録上のコマンドが、最後の受信から0.5秒以内に減速を始め、1.2秒以内に0になる
- [ ] **Step 8:** コミット `feat: steady turning, odometry with errors, cmd_vel with a watchdog`

### Task 3: 2次元スキャン

**Files:** Create `spotdemo/scan.py`、`nav/scan_node.py`。Modify `docker/Dockerfile.ros`（Tech Stackのパッケージを追加）。Test `tests/test_scan.py`

**Interfaces:**
- Consumes: `/points`（`lidar`座標、10Hz）、TF
- Produces: `cloud_to_scan(points: np.ndarray, to_footprint: np.ndarray, bins=720, z_range=(0.15, 1.3), max_range=20.0) -> np.ndarray`。4×4行列で`base_footprint`へ変換し、高さで切り、方位ごとの最短距離を返す（なければ`inf`）。`FOOTPRINT`を5cm広げた範囲の点は自分の体として捨てる。`/scan`は`frame_id=base_footprint`

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_wall_ahead(): ...                    # x=3の壁 → 正面の値が3.0±0.02
def test_floor_is_not_an_obstacle_when_the_body_tilts():
    # 胴体を0.25rad前に傾けたLiDARから見た平らな床 → すべてinf
    assert np.isinf(cloud_to_scan(floor_seen_from(tilted), tilted)).all()
def test_own_body_and_arm_are_ignored(): ...  # 外形の内側の点だけ → すべてinf
def test_low_box_is_seen(): ...               # 高さ0.4mの箱、距離2m → 2.0±0.05
def test_empty_cloud(): ...                   # 0点 → 720個のinf
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 5 passed
- [ ] **Step 4:** イメージを作り直し、`scripts/ros.sh ros2 pkg list`に`nav2_bringup`と`slam_toolbox`が出ることを確認
- [ ] **Step 5:** `sim.py`と`scan_node.py`を動かし、`home`に立った状態の`/scan`を1つ保存。Expected: 10Hz、前後左右の壁や設備までの距離が`FLOOR1`から計算した値と5cm以内
- [ ] **Step 6:** コミット `feat: laser scan from the lidar cloud`

### Task 4: まとめて起動・終了

**Files:** Create `stage1/run.py`。Test `tests/test_run.py`

**Interfaces (Produces):** `python stage1/run.py {map|patrol|manual} [--seed N] [--domain D] [--gui] [--name NAME] [--box ...]`。`sim.py`とコンテナ（名前は`spotdemo-<domain>-<役割>`）を起動し、終わったら自分が起動したものだけを止める。ログは`results/logs/<name>/`。`Session(name, domain)`はwith文で使い、`start(role, argv)`と`wait(role, timeout)`を持つ

- [ ] **Step 1: 失敗するテストを書く**（子プロセスは`sleep`で代用）

```python
def test_everything_started_is_stopped(): ...          # with を抜けたら子プロセスが残らない
def test_a_crash_stops_the_rest_and_is_reported(): ... # 1つが終了コード3 → 残りも停止し、例外に役割名が入る
def test_ctrl_c_stops_everything(): ...                # KeyboardInterruptでも残らない
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 3 passed。シミュレーターの起動が120秒以内に終わらなければ、理由を出して終了コード1（段階0で一度だけ起動が止まったため）
- [ ] **Step 4:** コミット `feat: one command starts and stops simulator and ROS`

### Task 5: 地図作成（R2）

**Files:** Create `nav/slam.yaml`、`nav/slam.launch.py`、`stage1/drive_map.py`、`spotdemo/map_eval.py`、`maps/floor1.{yaml,pgm}`。Test `tests/test_map_eval.py`

**Interfaces:**
- Consumes: `/scan`、TF、`Session`
- Produces: `evaluate_map(grid: np.ndarray, resolution: float, origin: Pose2D, boxes, start: Pose2D) -> dict`。`accuracy`（占有セルのうち、真の表面から0.10m以内の割合）、`coverage`（通路から見える真の表面のうち、0.10m以内に占有セルがある割合）、`passed`（`accuracy`≥0.90かつ`coverage`≥0.90）。地図の原点は出発姿勢`home`

slam_toolboxは非同期モード、解像度0.05m、`base_frame: base_footprint`、`max_laser_range: 20.0`、`minimum_travel_distance: 0.3`、`minimum_travel_heading: 0.3`、ループ検出あり。

操縦は`drive_map.py`が人の代わりをする。通過点を順に追い、0.4m/sで両方の部屋を1周して出発点へ戻る。通過点: (1.5,2.0) → (8.5,2.5) → (12,2.5) → (14.5,3) → (14.5,7.0) → (12,7.2) → (8.5,7.5) → (1.5,7.5) → (1.5,2.0)。位置は真値を使う（目で見て操縦する人の代わり）。真値は`sim.py`の中で直接渡し、topicには出さない。人が操縦する場合は`run.py manual`とキーボード操作で同じ地図を作れる。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_perfect_map_passes(): ...
def test_map_missing_a_room_fails(): ...            # x>10を未知にする → coverage不合格
def test_map_with_a_doubled_wall_fails(): ...       # 0.4mずれた壁を重ねる → accuracy不合格
def test_empty_map_fails_without_crashing(): ...
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** 実装 → 4 passed
- [ ] **Step 4:** 設定と`run.py map`を実装し、種1、2、3（ドメイン43〜45）を並列で実行 → 3回ともPASS、転倒0、`clearance`>0
- [ ] **Step 5:** 地図の画像を目で見て、2部屋、開口2か所、変圧器2台、柱が見分けられることを確認。種1の地図を`maps/floor1`として保存（成績のよいものを選ばない）
- [ ] **Step 6:** コミット `feat: floor 1 map built with SLAM`

### Task 6: 自己位置推定と巡回（R1、R3）

**Files:** Create `nav/nav2.yaml`、`nav/navigate.xml`、`nav/nav.launch.py`、`nav/navigator.py`、`stage1/patrol.py`、`spotdemo/nav_eval.py`。Test `tests/test_nav_eval.py`、`tests/test_no_truth.py`

**Interfaces:**
- Consumes: `maps/floor1.yaml`、`POINTS`、`PATROL`、`/robot/fallen`
- Produces:
  - `Navigator(node).go_to(point: str, timeout_s: float = 180.0) -> GoResult`。`GoResult(ok: bool, reason: str | None, seconds: float)`。`reason`は`unknown_point | unreachable | timeout | fell | localization_lost`。段階2のtool `go_to`がそのまま使う
  - `evaluate_patrol(truth: dict, arrivals: list[Arrival], boxes, tolerance_m=0.20) -> dict`。`Arrival(point, result, t)`。各地点の真値での位置誤差と向き誤差、最小の`clearance`、転倒の有無を返す。全地点が20cm以内、接触なし、転倒なしで合格

Nav2の設定（既定の`nav2_params.yaml`から変えるもの。起動するのはmap_server、amcl、controller、planner、behavior、bt_navigator、velocity_smoother、lifecycle_managerだけ）:

| 項目 | 値 |
|---|---|
| AMCL | `OmniMotionModel`、`laser_model_type: likelihood_field`、初期位置は`home`、`max_particles: 3000` |
| 経路計画 | NavFn（`use_astar: true`） |
| 制御 | MPPI、`motion_model: Omni`、`vx_max: 0.4`、`vx_min: -0.2`、`vy_max: 0.15`、`wz_max: 0.5` |
| 到着判定 | `xy_goal_tolerance: 0.10`、`yaw_goal_tolerance: 0.15` |
| costmap | `footprint`は`FOOTPRINT`、`inflation_radius: 0.55`、障害物は`/scan`のみ、解像度0.05 |
| 速度の平滑化 | 加速0.5、0.5、1.0（`MAX_ACCELERATION`と同じ） |
| 復旧動作 | 停止して待つ、costmapの消去、後退0.3m。その場で回る動作は使わない。既定の動作手順は`Spin`を含むので、除いたものを`nav/navigate.xml`に置いて指定する |

`localization_lost`は、AMCLの位置の標準偏差が0.5mを超えて5秒続いたとき。どの失敗でも目標を取り消し、速度0を確認してから返す。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_claimed_arrival_away_from_the_point_fails(): ...  # ok=Trueでも真値が0.25mずれ → 不合格
def test_touching_a_cabinet_fails(): ...                   # clearance<=0の時刻がある → 不合格
def test_falling_fails(): ...
def test_missing_point_fails(): ...                        # PATROLの1地点が記録にない → 不合格
def test_good_patrol_passes(): ...

def test_navigation_never_reads_the_truth():
    for path in Path("nav").rglob("*"):
        if path.is_file():
            assert "truth" not in path.read_text(errors="ignore")
```

- [ ] **Step 2:** 失敗を確認 → **Step 3:** `nav_eval.py`を実装
- [ ] **Step 4:** 設定、起動ファイル、`navigator.py`、`patrol.py`を実装 → 6 passed
- [ ] **Step 5:** `run.py patrol`を種11、12、13で並列に実行 → 3回とも全地点20cm以内、接触0、転倒0
- [ ] **Step 6:** AMCLの初期位置だけを0.5m・15度ずらして1回 → 全地点20cm以内
- [ ] **Step 7:** 失敗の返し方を3つ並列で確認。(a) 未登録の地点名 → `unknown_point`、動かない。(b) 移動中に胴体へ横から外力を加えて倒す → `fell`。(c) 移動中にNav2のコンテナを止める → 1.2秒以内にコマンドが0
- [ ] **Step 8:** コミット `feat: Spot patrols floor 1 on its own map`

### Task 7: 障害物の迂回（R4）

**Files:** Modify `stage1/patrol.py`、`stage1/sim.py`。Test `tests/test_nav_eval.py`に追加

**Interfaces:** `--box`の`TRIGGER`は点検地点名で、そこから出発した直後に箱が現れる。ロボットの外形から1.0m未満なら置かず、エラーで終わる。採点の`boxes`には、置いた時刻以降だけ箱を加える

| 条件 | 箱（中心、大きさ） | 期待する結果 |
|---|---|---|
| `aisle` | (6.5, 2.5)、0.8 × 0.8 × 0.8 | 箱の横を通って`elevator`に到着 |
| `door` | (10.0, 2.5)、0.6 × 1.9 × 0.8 | もう一方の開口を通って`elevator`に到着 |
| `closed` | 両方の開口をふさぐ（2個目は(10.0, 7.5)、同じ大きさ） | 180秒以内に`unreachable`か`timeout`で停止し、箱に触れない |

いずれも`transformer_1`から`elevator`へ向かうときに置く。箱が地図に含まれないことは`maps/floor1`が箱を置く前のものであることで保証する。

- [ ] **Step 1:** `test_box_counts_only_after_it_appears`を書き、失敗を確認 → 実装 → passed
- [ ] **Step 2:** 3条件を並列で実行 → 表のとおり。`aisle`と`door`は巡回の残りも完走し、20cm以内、接触0
- [ ] **Step 3:** `aisle`と`door`を別の種でもう1回ずつ → 同じ結果
- [ ] **Step 4:** コミット `feat: detours around boxes that are not on the map`

### Task 8: 見せられる形と報告

**Files:** Create `nav/patrol.rviz`、`spotdemo/track_plot.py`、`docs/stage1-report.md`。Modify `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（8章、10章）

**Interfaces (Produces):** `draw_track(map_yaml, truth, boxes, out: Path) -> None`（地図に実際の軌跡、箱、点検地点を重ねたPNG。Pillowを使う）

- [ ] **Step 1:** `run.py patrol --gui`で、Isaac Simの画面とRViz（地図、`/scan`、粒子、計画経路、外形）を並べて表示する。RVizはコンテナからXで表示する
- [ ] **Step 2:** `--gui`で`door`条件を1回実行 → PASS。実時間比を記録し、RVizの画面を1枚保存して、地図、経路、自己位置が見えることを目で確認
- [ ] **Step 3:** Task 6と7の軌跡図を作り、迂回が見えることを確認
- [ ] **Step 4:** 報告書を書く。R1〜R4の合否と実測値、試行の回数と条件、失敗した試行、限界（オドメトリの誤差は仮定、地図作成の操縦は真値、建物は箱、床は平ら）、段階2への引き継ぎ
- [ ] **Step 5:** `uv run --no-sync pytest -q` → 全件合格。`docker ps`で自分のコンテナが残っていないことを確認
- [ ] **Step 6:** コミット `docs: stage 1 results and decision`

## 判定

- R1〜R4がすべて合格 → 段階2（VLMと検針）の計画へ進む
- 旋回ずれを0.15m以下にできない → 前進しながら曲がる走り方に変え、到着時の向きの許容を緩める案を依頼者に示す
- R3が20cmに届かない → 自己位置の誤差と停止の誤差を分けて報告し、対策を相談する。しきい値は変えない
