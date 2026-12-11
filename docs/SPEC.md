# 接口与行为规格说明书 (`SPEC.md`)

## 1. 数据契约与数值不变量

### 1.1 候选航段输入 (`LegCandidate`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `voyage_id` | `str` | 极地补给航次编号 |
| `leg_seq` | `int` | 航次内航段序号 |
| `vessel_id` | `str` | 破冰护航船或补给船标识 |
| `corridor` | `str` | 冰区航道分区名称（如 `ross_east`、`prydz_bay`） |
| `observed_ts` | `int` | 海冰遥测观测 Unix 时间戳（秒） |
| `ice_resistance_kpa` | `float` | 实测冰厚阻力（允许带 `1e9` 量级高基线偏置） |
| `hull_class_score` | `float` | 船体抗冰等级与航段匹配度 |
| `available_tonnage` | `float` | 可用补给装载吨位（`<= 0` 触发零舱位掩码） |
| `floe_drift_kpa` | `float` | 浮冰漂移挤压力（超过规则上限触发离群隔离） |
| `raw_rank_logit` | `float` | 初始编队拼配排序分（支持 `[-1500, +1500]` 极端量级） |
| `target_priority` | `float` | 科考站补给优先级目标值 |
| `ice_locked` | `bool` | 是否处于封冻禁航状态 |
| `is_padding` | `bool` | 是否为微批对齐填充占位项 |

### 1.2 批不变与数值精度不变量
1. **五态等价不变量**：同一组候选航段以逐条（batch=1）、微批（batch=3/4）、全量合批、随机乱序、多路分片五种方式送入流水线后，最终航道均值、方差、排序权重与更新后的四维特征权重最大绝对偏差严格小于 `1e-12`。
2. **掩码零贡献不变量**：向有效候选批中追加任意数量的填充项、封冻禁航项或零舱位项，有效样本数、均值、方差、有效权重分布及梯度更新结果必须完全不变。
3. **高基线抗抵消不变量**：冰厚阻力围绕 `1e9` 波动 `1e-3 ~ 1e1` 时，中心化标准差与理论值相对误差小于 `1e-9`，不得出现负方差或有效数字塌缩。
4. **极端排序分稳定性不变量**：`raw_rank_logit` 在 `[-1500.0, +1500.0]` 范围波动时，归一权重严格为有限值且落在 `[0.0, 1.0]`，存在有效样本时权重和误差小于 `1e-12`。
5. **因果水位不变量**：所有 `observed_ts > rule.watermark_ts` 的样本在接入阶段即被隔离拦截，不进入后续任何数值归约或权重更新。
6. **幂等、撤回与版本隔离不变量**：相同 `batch_key` 重放不会重复累积；已提交批次撤回后，已发布的优先级、名次与航道统计须与「剔除该批次后整批重算」逐字段一致；规则版本回滚会立即清空旧版本未提交的微批梯度累积器，并恢复目标版本检查点中的航道累计与权重。
7. **撤回可逆窗口不变量**：只有在保留精确逐航段逆操作快照（受 `max_retract_cache` 条数与 `retraction_window_s` 时间窗约束）期间才受理撤回；快照被裁剪或超时后撤回返回 `retraction_unavailable`，绝不静默产生偏差状态。提交记录与已撤回航段键廉价持久化，永不裁剪。
8. **撤回重传拒收不变量**：已被撤回的 `batch_key` 或其撤回的任一规范航段键再次提交时，须以 `batch_retracted` 拒收，不得作为幂等重放接受。
9. **航道累计持久化不变量**：检查点须持久化精确航道累计与待提交梯度快照；服务重启或回滚到目标版本后，须恢复该生效版本的航道累计、权重与步数。

## 2. CLI 子命令规格

| 命令 | 参数 | 输出 |
| --- | --- | --- |
| `python3 -m icebreak_pair_accum.cli demo` | `--db`（默认内存）, `--seed` | JSON 诊断摘要（规则版本、五态最大偏差、隔离计数、水位、检查点摘要） |
| `python3 -m icebreak_pair_accum.cli bench` | `--items`, `--batches`, `--seed` | JSON 基准报告（总条目、吞吐量、P95 延迟、`tracemalloc` 峰值与每项字节数） |
| `python3 -m icebreak_pair_accum.cli fault-replay` | `--seed` | JSON 对拍与故障回放报告（五态误差、填充误差、乐观锁冲突、幂等重放、撤回与回滚隔离校验） |
| `python3 -m icebreak_pair_accum.cli serve` | `--host`, `--port`, `--db` | 启动 HTTP 服务 |

## 3. HTTP API 规格

- `GET /healthz` → `200 OK`
  - 返回 `{"status": "ok", "service": "icebreak_pair_accum", "active_epoch": "...", "checkpoint_digest": "..."}`
- `GET /routes` → `200 OK`
  - 返回所有可用方法与路径列表。
- `POST /api/v1/polar/convoys` → `200 OK`（重复 `batch_key` 返回 `idempotent_replay: true`；参数错误返回 `400`；版本冲突返回 `409`）
  - 请求体：`{"batch_key": "...", "legs": [...], "flush": true}`
  - 响应体：包含接入统计、浮冰隔离统计、航道归约结果、权重更新状态与检查点摘要。
- `GET /api/v1/polar/state` → `200 OK`
  - 返回当前生效规则、排序权重向量、待提交微批计数、各航道累计状态、按 `weighted_priority` 降序发布的名次（`ranking`）与最新检查点。
- `GET /api/v1/polar/audit` → `200 OK`
  - 返回提交记录列表、撤回记录与规则版本历史。
- `POST /api/v1/polar/rollback` → `200 OK`（目标版本不存在返回 `404`）
  - 请求体：`{"target_epoch_id": "...", "reason": "..."}`
  - 响应体：回滚后的生效规则、被清理的旧版本未提交梯度计数、恢复的目标版本航道累计与新状态摘要。

### 3.1 撤回受理策略

`PolarConvoyWorkflow.retract_batch` 采用「时间窗 + 记录数」双重预算控制撤回受理：

- 每次提交仅为最近 `max_retract_cache` 个批次保留精确逐航段逆操作快照（`retraction_snapshots` 表），超出预算即裁剪最旧快照，以限制额外写入与内存开销。
- 快照另受 `retraction_window_s`（默认 3600 秒）时间窗约束；超时快照按需删除。
- 快照缺失或超时后仍受理撤回会使优先级/名次失去可逆性，故返回 `409 retraction_unavailable`，要求基于未撤回批次重算。
- 已撤回批次的 `batch_key` 与逐航段键永久保留；再次提交对应批次或航段时返回 `409 batch_retracted`。
- 相同 `batch_key` 的重复撤回保持幂等（`already_retracted: true`）。

## 4. 存储表结构 (`polar_epoch_store`)

1. `polar_epochs`：记录冰级规则版本、版本号、水位、冰厚基线、漂移上限、温度、学习率、范数限幅、衰减率、激活标志及扩展字段（`mode`、`parent_epoch_id`）。
2. `convoy_commits`：以 `batch_key` 为主键记录所属 `epoch_id`、批次指纹、有效与隔离计数、撤回标记与撤回原因。
3. `escort_checkpoints`：记录检查点修订号 `revision`、关联 `epoch_id`、步数、权重向量 JSON、航道摘要 JSON、SHA-256 摘要值，以及供重启/回滚恢复的精确航道累计与待提交梯度快照（`corridor_state_json`）。
4. `retracted_legs`：以 `(batch_key, voyage_id, leg_seq, vessel_id)` 主键持久化已撤回航段，用于拒收重传。
5. `retraction_snapshots`：为受预算约束的受限批次保留精确逐航段逆操作快照（`snapshot_json`），超出预算或超时后裁剪。

## 5. 后续扩展兼容约定

- `POST /api/v1/polar/convoys` 可在 Phase-2 兼容可选 `packing_mode` 与 `shadow_epoch_id` 字段，v1 未传入时默认采用单激活版本确定性归约。
- `escort_checkpoints` 已保留 `corridor_digest` 字段，可用于 Phase-2 增量对账快照比对与异常分片自适应降权审计。
