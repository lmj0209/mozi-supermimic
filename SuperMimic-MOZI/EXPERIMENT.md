# 实验记录：MOZI SuperMimic 补全（赛题 1）

按 `挑战赛/MOZI SuperMimic 补全方案.md` 执行。本文件记录全过程：环境结论、每一步的验证证据、失败与修正。验收线在 `ACCEPTANCE.md`，开跑前定死，不事后放宽。

上游引用：
- mozi_rl @ `db66e77`（模型/重定向/训练/sim2sim 工具）
- 组长 G1 工作 @ `d4b5f38`（`codex/supermimic-sim2sim`，方法参考与对照，不计入本人交付）
- MotrixLab @ `b59ac40`（motrix_env_core + motrix_env_motrixsim）

## 2026-12-13 · D0 环境侦察与双引擎验证

### 结论：本地 Windows 可跑双引擎，无需 WSL/服务器即可推进关卡 A

| 层 | 版本/来源 | Windows 验证 |
| --- | --- | --- |
| MotrixSim 引擎 | `motrixsim==1.0.0` + `motrixsim-core==1.0.0`（公共 PyPI） | ✅ 安装、import、物理步进 |
| env 框架 | MotrixLab@`b59ac40` 的 motrix_env_core / motrix_env_motrixsim，`--no-deps` 可编辑安装 + `array-api-compat==1.15.0` | ✅ `sim.read/write`、`CtrlTargetsWrite` 导入 |
| MuJoCo 侧 | numpy + mujoco≥3.8.1 + onnxruntime≥1.26（`.venv-win`） | ✅ `tools/sim2sim.py --help` 通过 |

与 G1 环境的差异（如实记录，进 Sim2Sim 核对表）：G1 在 AutoDL 用私有源 nightly `motrixsim-core===1.0.1.dev143439+nightly`（仅 Linux wheel）；本地用公共 PyPI 稳定版 1.0.0。私有源 Windows wheel 止于 `v0.10.1.dev121890+pro`（cp310/311），与 b59ac40 框架不匹配，不采用。

### MOZI 模型在 MotrixSim 首次加载（关卡①第一步）

```text
ms.load_model('mozi_rl/model/mjcf/robot_moziv1.1.xml')
关节数: 19   执行器数: 19   dof_pos: 26 维（浮基 7 + 关节 19）
执行器名（编译序前 6）: head, right_shoulder_pitch, right_shoulder_roll,
                        right_elbow, right_hip_pitch, right_hip_roll
物理步进 5 步成功；零位出现 -0.0037 重力下沉（物理真实计算）
```

- `load_mjcf_str(字符串)` 解析不了 mesh 相对路径（`../meshes/base_link.STL`），必须 `load_model(文件路径)`。
- 执行器编译序 = 方案中的 C 序（`right_hip_pitch` 在 `right_hip_yaw` 前），印证"跨引擎只按关节名映射，不写死下标"。

### 本地装不了、留给 3070 服务器的

- placo 重定向（`cmeel-assimp` 无 Windows wheel）——11 段舞蹈已重定向好，不阻塞
- mjlab GPU 训练、GVHMR 自拍视频估姿、EGL 渲染
- 服务器接入约 12/17 前后，先 200 轮烟测定每轮耗时再定训练预算

### 环境清单（复现用）

```bash
# MuJoCo 侧（mozi_rl/ 下）
uv venv .venv-win --python 3.12
uv pip install --python .venv-win/Scripts/python.exe numpy "mujoco>=3.8.1" "onnxruntime>=1.26.0"

# MotrixSim 侧
uv venv .venv-motrix --python 3.12
uv pip install --python .venv-motrix/Scripts/python.exe "motrixsim==1.0.0"
uv pip install --python .venv-motrix/Scripts/python.exe --no-deps \
  -e <MotrixLab@b59ac40>/motrix_env_core \
  -e <MotrixLab@b59ac40>/motrix_env_motrixsim array-api-compat==1.15.0
```

## 2026-12-14 · 关卡 A 通过：双引擎一致性验证

### 结果（对照 ACCEPTANCE.md 预注册线）

```text
A1 零位落地（释放高度 0.30 m，2 s @ 250 Hz）
  passive : trunk_z 最大差   9.59 mm (线 10 mm) PASS | grav_xy 0.0346 (线 0.05) PASS
  bam_hold: trunk_z 最大差   4.87 mm (线 10 mm) PASS | grav_xy 0.0106 (线 0.05) PASS
  末态：passive 趴地 z≈0.095；bam_hold 站稳 z≈0.209（两引擎一致）
A2 执行器开环（锚定零重力，8 s，50 Hz 目标序列=hold/step±/sine）
  简化摩擦: 全局 RMS 0.0002 rad (线 0.03) PASS | 最大 0.0036 rad (线 0.10) PASS
           最差关节 left_hip_pitch
  摩擦模型差距（MuJoCo 精确 vs 简化）: RMS 0.0001 rad, max 0.0023 rad
```

机器可读报告：`results/gate_a.json`（commit f7f006c）。

### 关键结论

1. **方案最大风险项（BAM 负载相关摩擦无法在 MotrixLab 精确重现）实测可忽略**：
   精确式与简化式在 MuJoCo 内部对比仅差 RMS 0.0001 rad。hd1910M 的外部负载摩擦
   系数（load_ext=0.0434）本来就小，简化式 `frictionloss ≈ 0.01195 + 0.3535·|τ_prev|`
   足以承载主对比。核对表该条按此记录。
2. 双引擎在开环执行器层高度一致（150 倍线值裕度）；落地被动对比的 9.59 mm 主要
   来自接触求解差异，在线内。
3. MotrixSim MJCF 导入器忽略 `option@integrator`/`option@ls_iterations`（有明确
   警告），timestep 正常尊重——记入核对表。

### 实现要点

- `mozi_scene.py`：MjSpec 生成共享场景 XML，MuJoCo/MotrixSim 加载同一文件；
  锚定变体删除 trunk 自由关节并抬升 0.5 m（原 MJCF trunk pos 在原点，删关节后
  机器人沉地 9 cm 会让两引擎同时发散——E1 坑）。
- `bam_servo.py`：BAM HD1910M 律的引擎无关移植（分级 Kp 20/16/14/10/8、电池
  压降、限速固件环、反电动势电机方程、双摩擦模式）。
- MotrixSim 写状态后需手动 `forward_kinematic` 再读（E2 坑）；四元数 xyzw 已用
  非对称旋转断言验证。
- 常数（阻尼 0.00477、armature 1.827e-3、力限幅 ±1.523 N·m）烘进共享 XML；
  摩擦每子步运行时写（MuJoCo 写 model 数组 / MotrixSim 用 set_frictionloss_override）。

### 动作清单与训练包

- `motion_manifest.json` + `train_clips.json`：9 训练 / 2 留出（tiktok、tieshankao），
  开训前提交，训练期不改分组。
- `docs/server-training.md`：巧工 3070 服务器 runbook（环境→烟测→单动作→压测
  13/13→多动作→带回清单→排错）。

### 待办（下一步）

- [ ] 服务器训练（用户执行，手册已交付）→ policy.onnx/policy.json 回传
- [ ] `motrixlab_mozi.py` 完整回放环境（DirectEnv + ONNX 观测构建，等 checkpoint 联调）
- [ ] Sim2Sim 核对表逐项证据化
- [ ] 问组织方：任务指标口径（G1 已确认不计入本人交付）
