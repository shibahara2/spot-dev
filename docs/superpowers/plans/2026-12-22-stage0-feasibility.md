# 段階0: 動作確認 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** このPC（GB10）で、アーム付きSpotが歩き、LiDARとカメラをROS 2に流し、ボタンを1回押せるかを確かめ、段階1以降に進めるかを数値で判定する。

**Architecture:** Isaac Simはホストのuv環境で動かし、ROS 2側はJazzyのコンテナに分ける。歩行は公式の`RobotPolicyRunner`に`spot_with_arm.usd`を渡し、アームは自作の運動学と位置目標で動かす。計算と判定はIsaac Simに依存しない純粋なPythonに分け、pytestで確かめる。

**Tech Stack:** Python 3.12、uv、Isaac Sim 6.3.0.0（pip、aarch64）、torch 2.11.0（cu130）、ROS 2 Jazzy（Docker）、numpy、pytest

**Spec:** `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`

## 計画の分け方

段階1〜4の計画は、この段階の結果（歩行の安定性、実時間比、アームの到達範囲、メモリ）を見てから段階ごとに書く。先に書くと推測になるため。

| 計画 | 内容 | この段階から受け取るもの |
|---|---|---|
| **段階0（本書）** | 動作確認と判定 | - |
| 段階1 | 建物1階、SLAM、Nav2、迂回 | `SpotRig`、センサーのtopic、歩ける速度 |
| 段階2 | VLMのtools、検針、熱画像、オフロード、報告書 | カメラ、メモリの余裕 |
| 段階3 | 2階、エレベーター、パネル検出、地図切り替え | `ArmKinematics`、`PressController` |
| 段階4 | 画面、通し運転、録画、手順書 | 実時間比 |

## 事前に確認できた事実（2026-12-22）

- Isaac Sim 6.3.0.0にaarch64のwheelがある。公式の試験済みドライバーは580.159.03、このPCは580.178.04（同じ580系）。
- 公式アセットに`/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd`がある。脚12関節の名前は歩行ポリシーと同じ。胴体のリンク名は`body`ではなく`base`。
- 総質量はアームなし31.6kg、アーム付き39.1kg。ポリシーはアームなしで学習されているので、歩けるかは試さないと分からない。
- `RobotPolicyRunner`は関節を名前で対応付け、ポリシーにない関節（アーム）のゲインと目標には触らない。
- 物理刻みは0.002秒、制御は10刻みに1回（50Hz）。

## Global Constraints

- 作業は`/home/naoki/spot`の中だけ。`~/go2-lab`と`~/robot-offload`は参照だけで、変更しない。
- 動作中のVLMサーバー（コンテナ`llm`、ポート8080）と8081のサーバーを止めない。
- 移動やボタン押しを作り物のアニメーションで済ませない。姿勢を直接書き換えて動かすことを禁じる（起動時の配置は除く）。
- 真値は評価と試験用のボタン位置にだけ使い、報告に明記する。
- Isaac Simの版は6.3.0.0、Pythonは3.12、torchは2.11.0（cu130）で固定する。
- `OMNI_KIT_ACCEPT_EULA`は、依頼者がNVIDIAのライセンスに同意した後にだけ設定する。
- ROS 2は`ROS_DOMAIN_ID=42`、`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`、UDPのみのFast DDS設定を両側で使う。
- シミュレーションのスクリプトは`results/<名前>.json`に`{"passed": bool, "metrics": {...}}`を書き、合格なら終了コード0、不合格なら1を返す。
- 不合格を合格に見せるためにしきい値を変えない。変える必要があれば依頼者に相談する。

## Review Focus

1. 転倒して前に滑っただけの歩行を「歩けた」と判定する → 転倒を優先して不合格にする（Task 3）
2. 関節の並びがアーム付きで変わり、脚とアームを取り違える → 必ず名前で引く（Task 4）
3. ボタンに届かないまま押し続ける → 制限距離と時間で止め、アームを戻して失敗を返す（Task 6）
4. 強く押しすぎる → 40Nで中止し、アームを戻す（Task 6）
5. topicはあるが中身が空、または全画素が無効 → 中身を見て不合格にする（Task 5）

## ファイル構成

```
pyproject.toml            依存と版の固定
scripts/env.sh            Isaac Sim用の環境変数
scripts/ros.sh            ROS 2コンテナの起動
config/fastdds.xml        UDPのみの通信設定
docker/Dockerfile.ros     ROS 2 Jazzy
spotdemo/result.py        結果JSONの書き出し
spotdemo/gait_eval.py     歩行の判定（純粋）
spotdemo/arm_kin.py       アームの運動学（純粋）
spotdemo/press.py         ボタン押しの状態遷移（純粋）
spotdemo/topic_eval.py    topicの判定（純粋）
spotdemo/arm_chain.json   USDから取り出した関節の並び
spotdemo/sim/rig.py       SpotRig: ロボットの配置・歩行・アーム
spotdemo/sim/sensors.py   LiDARとカメラのROS 2配信
stage0/boot.py walk.py sensors.py press.py    確認用スクリプト
stage0/check_topics.py    コンテナ側の受信確認
tests/                    pytest
docs/stage0-report.md     判定結果
```

---

### Task 1: 環境を作り、Isaac Simを起動する

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `scripts/env.sh`, `spotdemo/__init__.py`, `spotdemo/result.py`, `stage0/boot.py`
- Test: `tests/test_result.py`

**Interfaces:**
- Produces: `write_result(name: str, passed: bool, metrics: dict, root: Path = Path("results")) -> int`（終了コードを返す）、`source scripts/env.sh`

- [ ] **Step 1: リポジトリを作る**

`git init -b main`。`.gitignore`は`.venv/ results/ __pycache__/ .pytest_cache/ *.log`。設計書と本書を最初のコミットに入れ、作業ブランチ`stage0`を切る。

- [ ] **Step 2: `pyproject.toml`を書き、導入する**

`requires-python = "==3.12.*"`、通常の依存は`numpy`、dev groupは`pytest`、sim groupは`isaacsim[all,extscache]==6.3.0.0`と`torch==2.11.0`。`[[tool.uv.index]]`に`https://pypi.nvidia.com`と`https://download.pytorch.org/whl/cu130`（torch専用、`explicit = true`）を置く。

Run: `uv sync --group sim --group dev`
Expected: 終了コード0。`uv run python -c "import torch; print(torch.cuda.is_available())"`が`True`

- [ ] **Step 3: 失敗するテストを書く**

```python
def test_write_result_returns_exit_code_and_writes_json(tmp_path):
    assert write_result("walk", True, {"x": 1.5}, root=tmp_path) == 0
    assert json.loads((tmp_path / "walk.json").read_text()) == {"passed": True, "metrics": {"x": 1.5}}
    assert write_result("walk", False, {}, root=tmp_path) == 1

def test_write_result_accepts_numpy_scalars(tmp_path):
    write_result("a", True, {"x": np.float32(0.5)}, root=tmp_path)
    assert json.loads((tmp_path / "a.json").read_text())["metrics"]["x"] == 0.5
```

- [ ] **Step 4: 失敗を確認し、`write_result`を実装して通す**

Run: `uv run pytest tests/test_result.py -v`
Expected: 実装前はimportエラー、実装後は2 passed

- [ ] **Step 5: `scripts/env.sh`を書く**

設定するもの: `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1`、`ROS_DISTRO=jazzy`、`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`、`ROS_DOMAIN_ID=42`、`FASTRTPS_DEFAULT_PROFILES_FILE=<repo>/config/fastdds.xml`、`LD_LIBRARY_PATH`に`<isaacsimパッケージ>/exts/isaacsim.ros2.core/jazzy/lib`を追加（場所は`uv run python`で求め、なければエラーで止める）。`OMNI_KIT_ACCEPT_EULA=YES`は依頼者の同意後に加える。

- [ ] **Step 6: `stage0/boot.py`を書く**

`SimulationApp({"headless": args.headless})`で起動し、公式の`/Isaac/Environments/Grid/default_environment.usd`を読み、500フレーム進め、画面を`results/boot.png`に保存する。metricsは`{"frames", "wall_s", "gpu_name"}`。`--headless`を受け付ける。

- [ ] **Step 7: 画面なし・画面ありで起動する**

Run: `source scripts/env.sh && uv run python stage0/boot.py --headless`、続けて`--headless`なし
Expected: どちらも終了コード0。`results/boot.png`を開き、床が見える（真っ黒でない）

動かないときは、公式コンテナ`nvcr.io/nvidia/isaac-sim:6.3.0`（arm64対応）を1回だけ試す。それでもだめなら作業を止め、ログを添えて案B（MuJoCo）への切り替えを依頼者に相談する。

- [ ] **Step 8: コミット**

`git commit -m "feat: Isaac Sim 6.3 boots on GB10"`

---

### Task 2: アームの運動学

**Files:**
- Create: `spotdemo/arm_kin.py`, `spotdemo/arm_chain.json`, `scripts/extract_chain.py`
- Test: `tests/test_arm_kin.py`

**Interfaces:**
- Produces:
  - `ARM_JOINTS = ("arm0_sh0","arm0_sh1","arm0_el0","arm0_el1","arm0_wr0","arm0_wr1")`、`GRIPPER_JOINT = "arm0_f1x"`
  - `STOW = np.array([0.0, -3.13, 3.06, 0.0, 0.0, 0.0])`（rad）、`GRIPPER_CLOSED = 0.0`
  - `class ArmKinematics`: `from_json(path) -> ArmKinematics`、`fk(q) -> np.ndarray`（baseから指先への4x4）、`jacobian(q) -> np.ndarray`（6x6、上3行が並進）、`ik_step(q, target_pos, target_dir, gain=1.0, damping=0.05, max_dq=0.05) -> np.ndarray`、`lower`、`upper`

- [ ] **Step 1: 関節の並びを取り出す**

`scripts/extract_chain.py`は`spot_with_arm.usd`を開き、アーム6関節の`localPos0/localRot0/localPos1/localRot1`、軸、上下限（radに変換）と、指先の位置を`arm_chain.json`に書く。指先は、`arm0_f1x`を0にしたときの`arm0_link_wr1`と`arm0_link_fngr`を合わせた範囲の+X端、中心のY・Zとし、`arm0_link_wr1`座標で表す。

- [ ] **Step 2: 失敗するテストを書く**

```python
Q = np.array([0.2, -1.8, 1.9, 0.1, 0.4, -0.2])

def test_limits_match_the_usd(kin):
    assert np.allclose(np.degrees(kin.lower), [-150, -180, 0, -160, -105, -165], atol=0.05)
    assert np.allclose(np.degrees(kin.upper), [180, 30, 180, 160, 105, 165], atol=0.05)

def test_jacobian_matches_finite_difference(kin):
    eps = 1e-6
    for i in range(6):
        d = np.zeros(6); d[i] = eps
        numeric = (kin.fk(Q + d)[:3, 3] - kin.fk(Q - d)[:3, 3]) / (2 * eps)
        assert np.allclose(kin.jacobian(Q)[:3, i], numeric, atol=1e-5)

def test_ik_reaches_a_reachable_point_facing_forward(kin):
    goal = kin.fk(np.array([0.0, -1.6, 1.8, 0.0, -0.2, 0.0]))
    q = Q.copy()
    for _ in range(500):
        q = kin.ik_step(q, goal[:3, 3], goal[:3, 0])
    out = kin.fk(q)
    assert np.linalg.norm(out[:3, 3] - goal[:3, 3]) < 0.002
    assert out[:3, 0] @ goal[:3, 0] > 0.999

def test_ik_step_limits_speed_and_range_for_unreachable_target(kin):
    q = Q.copy()
    for _ in range(300):
        n = kin.ik_step(q, np.array([5.0, 0, 0]), np.array([1.0, 0, 0]))
        assert np.all(np.isfinite(n)) and np.max(np.abs(n - q)) <= 0.05 + 1e-9
        assert np.all(n >= kin.lower) and np.all(n <= kin.upper)
        q = n
```

- [ ] **Step 3: 失敗を確認し、実装して通す**

減衰最小二乗法を使う。向きの誤差は指先の+X軸と`target_dir`の外積とし、指先の軸回りの回転は拘束しない。

Run: `uv run pytest tests/test_arm_kin.py -v`
Expected: 実装前はFAIL、実装後は4 passed

- [ ] **Step 4: コミット**

`git commit -m "feat: Spot arm kinematics from the official USD"`

---

### Task 3: 歩行の判定

**Files:**
- Create: `spotdemo/gait_eval.py`
- Test: `tests/test_gait_eval.py`

**Interfaces:**
- Produces: `evaluate_walk(t, pos, rpy, cmd) -> dict`。`t`は(N,)、`pos`は(N,3)、`rpy`は(N,3)、`cmd`は(N,3)の`[vx, vy, wz]`。戻り値は`{"passed", "fell", "min_height_m", "max_tilt_rad", "path_ratio", "yaw_ratio", "stand_drift_m"}`

判定: 高さ0.30m未満、または傾き0.6rad超が1回でもあれば転倒。`path_ratio`は指令の移動距離に対する実際の移動距離、`yaw_ratio`は旋回量の比で、どちらも0.7〜1.3で合格。`stand_drift_m`は、指令ゼロが続く最後の区間の水平移動で、0.10m以内で合格。

- [ ] **Step 1: 失敗するテストを書く**

合成データを作る補助関数`make(vx_actual, wz_actual, height=0.5, tilt=0.0, drift=0.0)`を置く。50Hz、前進0.5m/sを8秒、旋回0.5rad/sを4秒、停止10秒。

```python
def test_good_walk_passes():
    r = evaluate_walk(*make(0.5, 0.5))
    assert r["passed"] and not r["fell"]
    assert r["path_ratio"] == pytest.approx(1.0, abs=0.02)
    assert r["yaw_ratio"] == pytest.approx(1.0, abs=0.02)

def test_fall_fails_even_if_distance_is_right():
    r = evaluate_walk(*make(0.5, 0.5, height=0.2))
    assert r["fell"] and not r["passed"]

def test_tilt_counts_as_a_fall():
    assert evaluate_walk(*make(0.5, 0.5, tilt=0.8))["fell"]

def test_walking_in_place_fails():
    assert not evaluate_walk(*make(0.0, 0.5))["passed"]

def test_drift_while_standing_fails():
    assert not evaluate_walk(*make(0.5, 0.5, drift=0.3))["passed"]

def test_yaw_wraparound_is_handled():
    t, pos, rpy, cmd = make(0.5, 0.5)
    rpy = rpy.copy(); rpy[:, 2] = (rpy[:, 2] + 3.0 + np.pi) % (2 * np.pi) - np.pi
    assert evaluate_walk(t, pos, rpy, cmd)["yaw_ratio"] == pytest.approx(1.0, abs=0.02)
```

- [ ] **Step 2: 失敗を確認し、実装して通す**

Run: `uv run pytest tests/test_gait_eval.py -v`
Expected: 実装前はFAIL、実装後は6 passed

- [ ] **Step 3: コミット**

`git commit -m "feat: walking evaluation that treats a fall as failure"`

---

### Task 4: アーム付きSpotを歩かせる

**Files:**
- Create: `spotdemo/sim/__init__.py`, `spotdemo/sim/rig.py`, `stage0/walk.py`

**Interfaces:**
- Consumes: `evaluate_walk`、`write_result`、`ARM_JOINTS`、`GRIPPER_JOINT`、`STOW`、`GRIPPER_CLOSED`
- Produces: `class SpotRig(prim_path="/World/Spot", with_arm=True, position=None)`
  - `spawn() -> None`、`step(dt: float) -> None`（物理刻みごとに呼ぶ）
  - `set_command(vx: float, vy: float, wz: float) -> None`
  - `set_arm(q: np.ndarray) -> None`、`arm_q() -> np.ndarray`（`ARM_JOINTS`の順）
  - `base_pose() -> tuple[np.ndarray, np.ndarray]`（位置とwxyz）
  - `physics_dt: float`、`base_link_path: str`、`wrist_link_path: str`

- [ ] **Step 1: `SpotRig`を実装する**

- 歩行は`RobotPolicyRunner(get_spot_spec(usd_path=<アセット>/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd), prim_path=...)`。最初の物理刻みで`restart_from_default_state(command)`、以後は`step(dt, command)`。公式の`spot_standalone.py`（v6.3.0）と同じ手順にする。
- アームは`Articulation`の`dof_names`から名前で番号を引き、7関節だけに位置目標とゲインを設定する。番号の直書きは禁止。初期ゲインはstiffness 120、damping 10。
- `STOW`を初期姿勢にする。`restart_from_default_state`の後にもアームの関節位置を`STOW`へ戻す（起動時の配置として1回だけ）。
- 起動時に、脚12とアーム7の名前がそろっているかを確かめ、欠けていれば名前を挙げて例外を出す。

- [ ] **Step 2: `stage0/walk.py`を実装する**

指令は、停止2秒 → 前進0.5m/sを8秒 → 旋回0.5rad/sを4秒 → 前進0.5m/sを4秒 → 停止10秒。50Hzで記録し、`evaluate_walk`で判定する。metricsには判定値のほか、`arm_error_rad`（`STOW`からの最大のずれ）と`realtime_factor`（シミュレーション時間÷実時間）を入れる。`arm_error_rad`が0.10以下であることも合格条件にする。引数は`--headless`、`--no-arm`。3秒おきに外側から見た画像を`results/walk_*.png`に残す。

- [ ] **Step 3: アームなしで基準を取る**

Run: `source scripts/env.sh && uv run python stage0/walk.py --headless --no-arm`
Expected: 終了コード0。不合格なら原因はアームではないので、公式の`spot_standalone.py`と比べて直す

- [ ] **Step 4: アーム付きで歩かせる**

Run: `source scripts/env.sh && uv run python stage0/walk.py --headless`を3回
Expected: 3回とも終了コード0。画像でも立って歩いている

不合格の場合は、次の順で1つずつ試し、結果を記録する。(1) アームのゲインを調整、(2) 速度を0.3m/sに下げる、(3) Isaac Labで、アームを畳んだ`spot_with_arm.usd`を使い`Isaac-Velocity-Flat-Spot-v0`を再学習する。(3)は別の計画が要るので、始める前に依頼者へ報告する。

- [ ] **Step 5: コミット**

`git commit -m "feat: Spot with arm walks under the official policy"`

---

### Task 5: LiDARとカメラをROS 2で受ける

**Files:**
- Create: `config/fastdds.xml`, `docker/Dockerfile.ros`, `scripts/ros.sh`, `spotdemo/topic_eval.py`, `spotdemo/sim/sensors.py`, `stage0/sensors.py`, `stage0/check_topics.py`
- Test: `tests/test_topic_eval.py`

**Interfaces:**
- Consumes: `SpotRig`
- Produces:
  - `attach_sensors(rig: SpotRig) -> None`。topicは`/clock`、`/points`（`PointCloud2`、frame `lidar`）、`/hand/rgb`、`/hand/depth`、`/hand/camera_info`（frame `hand_camera`）
  - `evaluate_topic(stamps: list[float], valid_fraction: list[float], min_hz: float) -> dict`。戻り値は`{"passed", "hz", "valid_fraction"}`

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_steady_topic_passes():
    r = evaluate_topic([i * 0.1 for i in range(50)], [0.9] * 50, min_hz=8)
    assert r["passed"] and r["hz"] == pytest.approx(10, abs=0.1)

def test_no_messages_fails_without_crashing():
    assert evaluate_topic([], [], min_hz=8) == {"passed": False, "hz": 0.0, "valid_fraction": 0.0}

def test_empty_payload_fails():
    assert not evaluate_topic([i * 0.1 for i in range(50)], [0.0] * 50, min_hz=8)["passed"]

def test_stuck_clock_fails():
    assert not evaluate_topic([1.0] * 50, [0.9] * 50, min_hz=8)["passed"]

def test_slow_topic_fails():
    assert not evaluate_topic([i * 0.5 for i in range(50)], [0.9] * 50, min_hz=8)["passed"]
```

- [ ] **Step 2: 失敗を確認し、実装して通す**

`hz`はシミュレーション時刻で計算する。`valid_fraction`は中央値で、0.05以上を合格とする。

Run: `uv run pytest tests/test_topic_eval.py -v`
Expected: 実装前はFAIL、実装後は5 passed

- [ ] **Step 3: ROS 2側を用意する**

`Dockerfile.ros`は`ros:jazzy`に`ros-jazzy-rmw-fastrtps-cpp`と`python3-numpy`を加える。`fastdds.xml`はUDPv4のみで、内蔵transportを無効にする。`scripts/ros.sh <コマンド>`は、`--rm --net=host`、リポジトリを`/workspace`にマウント、ホストと同じROSの環境変数で実行する。

Run: `docker build -t spotdemo-ros -f docker/Dockerfile.ros . && scripts/ros.sh ros2 topic list`
Expected: `/rosout`が出る

- [ ] **Step 4: `attach_sensors`を実装する**

公式の`rtx_lidar.py`と`camera_periodic.py`（v6.3.0）の方法に従う。

- LiDAR: `Example_Rotary`、`tick_rate=10.0`（10Hzの走査と合わせる必要がある）。`base`リンクに固定し、位置は`(-0.20, 0, 0.25)`。`RtxLidarROS2PublishPointCloud`で配信する。
- カメラ: `arm0_link_wr1`に固定し、指先方向を向ける。640x480、10Hz。

- [ ] **Step 5: 送る側と受ける側を実装する**

`stage0/sensors.py`は、公式の`/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd`にSpotを置き、アームを前方が見える姿勢`[0, -1.6, 1.8, 0, -0.2, 0]`にして60秒間動かす。最初の20秒は立ち止まり、その後0.3m/sで前進する。
`stage0/check_topics.py`はコンテナで動かす（ワークスペースの`topic_eval.py`を使う）。シミュレーション時間で10秒分を受信し、`/points`と画像3種を`min_hz=8`で判定する。有効率は、点群は距離0.3m超の有限な点の割合、深度は有限で正の画素の割合、RGBは黒でない画素の割合。`results/sensors.json`とRGB画像1枚`results/hand_rgb.png`を書く。

- [ ] **Step 6: 通しで確かめる**

Run: 端末1で`uv run python stage0/sensors.py --headless`、端末2で`scripts/ros.sh python3 stage0/check_topics.py`
Expected: 端末2が終了コード0。`hand_rgb.png`に倉庫が写り、上下が正しい

- [ ] **Step 7: コミット**

`git commit -m "feat: lidar and hand camera reach ROS 2 Jazzy"`

---

### Task 6: ボタンを押す

**Files:**
- Create: `spotdemo/press.py`, `stage0/press.py`
- Test: `tests/test_press.py`

**Interfaces:**
- Consumes: `SpotRig`、`ArmKinematics`、`STOW`
- Produces:
  - `PressConfig(standoff_m=0.10, push_speed=0.03, force_threshold_n=5.0, force_abort_n=40.0, max_travel_m=0.14, reach_tol_m=0.015, timeout_s=15.0)`
  - `class PressController(button_pos, outward_normal, cfg=PressConfig())`、`update(t: float, tip_pos: np.ndarray, force_n: float) -> np.ndarray`（指先の目標位置）、`state: str`（`APPROACH / PUSH / RETRACT / DONE / FAILED`）、`reason: str | None`（`timeout / not_reached / force_abort`）

動き: 手前10cmに寄る → 法線の逆向きに0.03m/sで進む → 5Nで手前の位置へ戻る → 戻ったら`DONE`。0.14m進んでも触れなければ`not_reached`、40Nで`force_abort`、15秒で`timeout`とし、いずれも`RETRACT`を経て`FAILED`。戻る動作が5秒で終わらなければその場で`FAILED`にする。

- [ ] **Step 1: 失敗するテストを書く**

`run(ctrl, wall_x, stiffness, blocked=False)`は、指先が目標に追従し、`wall_x`より奥で`stiffness * 深さ`の力が出る簡単な模型。ボタンは`[1, 0, 1]`、法線は`[-1, 0, 0]`、刻みは0.02秒で、最後の状態と最大の力を返す。

```python
def test_press_touches_and_retracts():
    c = PressController(B, N); out = run(c, wall_x=1.0, stiffness=2000)
    assert c.state == "DONE" and c.reason is None
    assert 5.0 <= out.max_force < 40.0
    assert np.linalg.norm(out.tip - (B + 0.10 * N)) < 0.02

def test_missing_button_gives_not_reached_and_retracts():
    c = PressController(B, N); out = run(c, wall_x=9.0, stiffness=2000)
    assert (c.state, c.reason) == ("FAILED", "not_reached")
    assert out.max_x <= 1.0 + 0.04 + 0.005
    assert np.linalg.norm(out.tip - (B + 0.10 * N)) < 0.02

def test_excess_force_aborts():
    c = PressController(B, N); run(c, wall_x=1.0, stiffness=200000)
    assert (c.state, c.reason) == ("FAILED", "force_abort")

def test_arm_that_cannot_move_times_out():
    c = PressController(B, N); run(c, wall_x=1.0, stiffness=2000, blocked=True)
    assert (c.state, c.reason) == ("FAILED", "timeout")

def test_contact_during_approach_is_not_a_press():
    c = PressController(B, N)
    c.update(0.0, np.array([0.5, 0, 1.0]), 6.0)
    assert c.state == "APPROACH"
```

- [ ] **Step 2: 失敗を確認し、実装して通す**

接近中は、40N以上の力だけを`force_abort`として扱う。

Run: `uv run pytest tests/test_press.py -v`
Expected: 実装前はFAIL、実装後は5 passed

- [ ] **Step 3: `stage0/press.py`を実装する**

- Spotの前方0.9m（`base`の原点から）に壁を置く。高さ0.9mに、直径4cm、可動範囲1cmのボタンをばね付きの直動関節で付ける。5mm以上押し込まれたら点灯色に変え、`lit`を記録する。
- 立ったまま3秒待ち、`STOW`から準備姿勢`[0, -1.6, 1.8, 0, -0.2, 0]`へ2秒かけて動かし、`PressController`を開始する。終わったら`STOW`に戻す。
- 毎回の制御で、ボタンの世界座標を現在の`base_pose()`で`base`座標に直し、`ik_step`に渡す（足踏みによる揺れを打ち消すため）。
- 力は、ボタンの接触センサーの値を使う。実機では手先の力推定に置き換わることを報告書に書く。
- metricsは`{"state", "reason", "lit", "max_force_n", "fell", "base_drift_m"}`。合格は`DONE`かつ`lit`かつ転倒なし。
- 引数`--no-button`で壁とボタンを置かず、`not_reached`で終わって`STOW`に戻ることを確かめられるようにする（このときは、それを合格とする）。

- [ ] **Step 4: 押せることを確かめる**

Run: `uv run python stage0/press.py --headless`を5回、`--no-button`を1回
Expected: 5回中4回以上が終了コード0。`--no-button`も終了コード0。画像でも指先がボタンに触れている

- [ ] **Step 5: コミット**

`git commit -m "feat: Spot presses a physical button without a VLA"`

---

### Task 7: 負荷を測り、判定をまとめる

**Files:**
- Create: `docs/stage0-report.md`
- Modify: `docs/superpowers/specs/2026-12-22-spot-substation-demo-design.md`（8章と10章に結果を反映）

- [ ] **Step 1: VLMと同時に動かして測る**

`stage0/sensors.py`の実行中に、`http://localhost:8080/v1/chat/completions`へ`results/hand_rgb.png`を添えて「写っているものを1文で」と10回送る。応答時間の中央値、空きメモリの最小値（`free -m`を1秒おき）、実時間比を記録する。

Expected: 10回とも応答があり、空きメモリが10GB以上残り、`llm`コンテナが再起動していない

- [ ] **Step 2: 報告書を書く**

`docs/stage0-report.md`に、4項目（起動、歩行、センサー、ボタン）の合否と実測値、画像、実時間比、メモリ、試してだめだったこと、段階1への引き継ぎを書く。判定は次の表に従う。

| 結果 | 次の行動 |
|---|---|
| 4項目とも合格 | 段階1の計画を書く |
| 歩行だけ不合格 | 再学習の計画を依頼者に提案 |
| ボタンだけ不合格 | 段階1と2を先に進め、段階3の前に解決する案を提案 |
| 起動が不合格 | 案B（MuJoCo）を提案 |
| 実時間比が0.3未満 | 発表を録画中心にするかを依頼者に相談 |

- [ ] **Step 3: 全体を確かめてコミット**

Run: `uv run pytest -v`
Expected: 22 passed

`git commit -m "docs: stage 0 results and decision"`。依頼者に結果を報告して止まる。
