# 数据契约、持久化表结构与接口规范 (`SPEC.md`)

## 1. 核心数据对象契约

### 1.1 `CavityReading` (`shot_cycle_loader.models`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `shot_id` | `str` | 压射模次唯一标识 |
| `event_ts_ms` | `int` | 模具采样事件时间戳（毫秒） |
| `ingest_ts_ms` | `int` | 分片接入时间戳（毫秒） |
| `shard_id` | `str` | 采集分片编号 |
| `zone_id` | `str` | 模具冷却热区编号（如 `zone-fixed-gate`） |
| `channel_id` | `str` | 热电偶通道编号 |
| `cavity_role` | `CavityRole` | 区域类型：`fixed_half` / `moving_half` / `slide_core` / `gate_runner` |
| `flux_kw_m2` | `float` | 型腔表面热流密度（kW/m^2） |
| `mold_temp_c` | `float` | 模具表面温度（摄氏度） |
| `coolant_flow_lpm` | `float` | 对应冷却回路水流量（L/min） |
| `flag` | `ShotFlags` | 模次状态：`normal` / `dry_cycle` / `die_wash` / `warmup_pad` / `missing_sentinel` |
| `rule_version` | `str` | 关联的标定规则版次 |

### 1.2 `ZoneThermalSummary` (`die_zone_reducer.models`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `zone_id` | `str` | 冷却热区编号 |
| `rule_version` | `str` | 标定规则版次 |
| `count` | `int` | 有效压射样本数 |
| `mean_flux` | `float` | 精确归约热流均值 |
| `variance_flux` | `float` | 精确归约热流总体方差 |
| `std_flux` | `float` | 热流标准差 |
| `mean_temp_c` | `float` | 模温均值 |
| `mean_flow_lpm` | `float` | 冷却水流量均值 |
| `energy_balance_index` | `float` | 相对目标热流的归一化平衡指数 |
| `digest` | `str` | 基于 18 位定点矩生成的 SHA-256 摘要 |

## 2. SQLite WAL 表结构 (`diecast_ckpt_db`)

数据库启用 `PRAGMA foreign_keys = ON`、`PRAGMA busy_timeout = 5000`，文件库启用 `PRAGMA journal_mode = WAL`。

- **`die_rule_versions`**：存储标定规则版本参数（`version` 主键、`target_flux_kw_m2`、`target_temp_c`、`max_grad_norm`、`drift_sigma_limit`、`max_z_clip`、`is_active`、`created_at_ms`、`note`）。
- **`shot_commits`**：记录批次提交台账（`batch_key` 主键、`rule_version`、`watermark_ts_ms`、`shot_count`、`status`、`state_digest`、`payload_digest`、`committed_at_ms`、`change_id`），支撑幂等重放与迟到撤回；`change_id` 关联提交时处于开启状态的换料事件（无换料时为空串），旧库经 `ALTER TABLE` 幂等补列。
- **`cavity_checkpoints`**：存储按 `(rule_version, revision)` 唯一约束的检查点快照（`zone_summary_json`、`flow_state_json`、`state_digest`、`is_superseded`），用于乐观锁校验与版次回滚恢复。
- **`audit_events`**：按序记录规则注册、批次提交、批次撤回、版次回滚、换料开闭与试行注册/观察/切流/放弃事件。
- **`material_changes`**：换料事件台账（`change_id` 主键、`ingot_batch`、`release_agent`、`status`：`open`/`closed`、`opened_at_ms`、`closed_at_ms`、`note`）；开启新事件时同事务关闭前一开启事件。
- **`trial_runs`**：影子试行记录（`trial_id` 主键、`change_id`、`base_version`、`candidate_version`、`status`：`shadowing`/`promoted`/`aborted`、留档上下限 `min/max_evidence_batches`、`prob_delta_threshold`、`consistency_ratio`、`batches_seen`、`deviation_batches`、`decision`、`decision_reason`、`opened_at_ms`、`decided_at_ms`、`shadow_state_json` 影子状态快照）。
- **`trial_evidence`**：按 `(trial_id, zone_id)` 主键的有界证据聚合（`batches_seen`、`shots_seen`、`sum_prob_delta`、`sum_abs_prob_delta`、`max_abs_prob_delta`、`candidate_alerts`、`base_alerts`、`last_watermark_ms`）；每区一行滚动更新，内存与存储均不随班次增长。

## 3. HTTP 接口契约

服务默认监听 `0.0.0.0:8000`（容器映射宿主机 `18456`），响应统一采用 `application/json; charset=utf-8`。

### 3.1 `GET /healthz`

返回 `200 OK`：

```json
{"active_rule_version": "v1", "service": "diecast-cavity-align", "status": "ok"}
```

### 3.2 `GET /routes`

返回 `200 OK`，包含全部已注册方法、路径与说明列表。

### 3.3 `POST /api/v1/diecast/shots`

请求体：

```json
{
  "batch_key": "hpdc-shift1-b001",
  "watermark_ts_ms": 1700000000500,
  "expected_revision": 0,
  "material_change_id": "mc-20261210-01",
  "readings": [
    {
      "shot_id": "shot-0001",
      "event_ts_ms": 1700000000100,
      "shard_id": "shard-a",
      "zone_id": "zone-fixed-gate",
      "channel_id": "tc-01",
      "cavity_role": "gate_runner",
      "flux_kw_m2": 188.5,
      "mold_temp_c": 238.0,
      "coolant_flow_lpm": 19.5
    }
  ]
}
```

- `material_change_id` 可选；缺省时自动关联当前开启的换料事件，无开启事件则追溯字段为 `null`。
- `200 OK`：返回接受/掩码/截断计数、最新 `revision`、`state_digest`、`overall_action`、`zone_summaries`、`gate_report` 与 `flow_state`，并固定附带本次换料三件套：
  - **`valve_settings`**：各冷却回路水阀设定（`setpoint_flow_lpm`、`previous_flow_lpm`、`delta_flow_lpm`、`was_clipped`）与全局步号；
  - **`coldshut_conclusion`**：冷隔结论（`conclusion`：`nominal`/`cooling_adjustment_watch`/`coldshut_scrap_risk`/`sensor_isolation`，以及告警/观察/隔离区清单与加权风险分）；
  - **`traceability_report`**：换料追溯核账（`change_id`、铝锭批次、脱模剂、本换料累计批次数/模次数、首末水位、最近提交摘要、当前 `state_digest`、关联试行号）。
- 试行期间额外返回 **`shadow_trial`** 块：候选规则对同批数据的 `observation`（逐区冷隔概率差、偏离区清单、候选水阀设定与门控报告）及系统按证据给出的 `assessment` 留档裁决（`decision`：`extend`/`promote_ready`/`rollback_ready`、已见批数、偏离批数、留档上下限与生效留档批数）。
- `400 Bad Request`：JSON 解析失败或缺少必要字段。
- `404 Not Found`：指定的 `material_change_id` 不存在。
- `409 Conflict`：乐观锁修订号冲突或幂等键负载摘要不一致。

### 3.4 `GET /api/v1/diecast/checkpoint`

返回 `200 OK`，包含 `active_rule`、`revision`、`watermark_ts_ms`、`state_digest`、`zone_summaries` 与 `flow_state`。

### 3.5 `GET /api/v1/diecast/audit?limit=30`

返回 `200 OK`，包含 `active_rule_version`、`rule_versions`、`commit_count`、`commits` 与 `audit_events`。

### 3.6 `POST /api/v1/diecast/rollback`

请求体：`{"target_version": "v1", "reason": "revert canary calibration"}`

- `200 OK`：返回 `from_version`、`to_version`、`restored_revision`、`invalidated_batches`、`restored_digest` 与 `current_state_digest`。
- `404 Not Found`：目标规则版次不存在。

### 3.7 `POST /api/v1/diecast/material-changes`

请求体：

```json
{
  "change_id": "mc-20261210-01",
  "ingot_batch": "ALSI9CU3-LOT-8812",
  "release_agent": "RA-44",
  "note": "ingot lot changeover",
  "candidate_rule": {
    "version": "v2",
    "target_flux_kw_m2": 192.0,
    "target_temp_c": 240.0,
    "max_grad_norm": 1.4,
    "drift_sigma_limit": 3.0,
    "max_z_clip": 6.0
  },
  "trial": {"trial_id": "tr-01", "min_evidence_batches": 3, "max_evidence_batches": 12, "prob_delta_threshold": 0.08, "consistency_ratio": 0.5}
}
```

- `candidate_rule` 可选：在线发布候选规则但保持 `is_active=false`，不扰动在产统计；`trial` 可选（需同时给出 `candidate_rule`）：注册影子试行并立即开始同批并行评估。
- `200 OK`：返回 `change`、`candidate_rule`（可空）与 `trial`（可空）。
- `400 Bad Request`：缺少 `change_id`/`ingot_batch`/`release_agent` 或候选规则参数非法。
- `409 Conflict`：候选版次已存在，或已有另一试行处于 `shadowing`。

### 3.8 `GET /api/v1/diecast/material-changes?change_id=`

- 不带参数：返回换料事件列表与当前开启事件号。
- 带 `change_id`：返回该换料的事件记录、追溯核账报告（累计批次/模次、首末水位、最近提交）与关联试行列表。
- `404 Not Found`：换料事件不存在。

### 3.9 `GET /api/v1/diecast/trials?trial_id=`

- 不带参数：返回试行列表与当前活跃试行号。
- 带 `trial_id`：返回试行记录、逐区有界证据聚合、系统按证据给出的留档裁决，以及（活跃试行）影子状态摘要。
- `404 Not Found`：试行不存在。

### 3.10 `POST /api/v1/diecast/trials/promote`

请求体：`{"trial_id": "tr-01"}`

- `200 OK`：单事务内切流至候选版次并采纳影子状态为新版次首个检查点；返回 `from_version`、`to_version`、`adopted_revision`、`adopted_state_digest`、`current_state_digest` 与切换后 `valve_settings`。
- `404 Not Found`：试行不存在；`409 Conflict`：试行不处于 `shadowing` 或在产版次已偏离试行基线。

### 3.11 `POST /api/v1/diecast/trials/abort`

请求体：`{"trial_id": "tr-01", "reason": "operator hold"}`

- `200 OK`：放弃试行中的候选规则；在产水阀与型腔统计零扰动，返回试行记录与当前在产 `state_digest`。
- `404 Not Found`：试行不存在；`409 Conflict`：试行已终结（`promoted`/`aborted`）。

## 4. CLI 命令规范

- `python3 -m diecast_cavity_align.cli demo [--db PATH]`：执行合成压铸采样全链路并输出结构化诊断 JSON。
- `python3 -m diecast_cavity_align.cli bench [--items N] [--batches B] [--scaling-check]`：输出吞吐、P95 批时延与 `tracemalloc` 峰值内存。
- `python3 -m diecast_cavity_align.cli fault-replay [--shots N] [--seed S]`（别名 `fuzz`）：执行 6 组数值等价对拍与乐观锁/回滚/撤回故障演练。
- `python3 -m diecast_cavity_align.cli trial [--batches N] [--seed S]`：执行换料影子试行场景——同批偏离检出、在产零扰动对拍、证据定留档裁决、切流采纳影子状态与回滚恢复，全流程跑两遍校验可复现性。
- `python3 -m diecast_cavity_align.cli serve [--host H] [--port P] [--db PATH]`：启动多线程 HTTP 服务。

## 5. Phase-2 扩展契约草案

- **混合微批打包接口**：在 `POST /api/v1/diecast/shots` 请求体预留可选字段 `packing_mode: "uniform" | "ragged_masked"`。
- **金丝雀影子评估接口**：已落地为 `material-changes` + `trials` 系列路由（见 3.7–3.11），`GET /api/v1/diecast/trials?trial_id=` 提供主/影子风险对比。
- **增量对账快照接口**：预留 `GET /api/v1/diecast/audit?since_watermark_ms=<ts>` 增量水位过滤契约。
