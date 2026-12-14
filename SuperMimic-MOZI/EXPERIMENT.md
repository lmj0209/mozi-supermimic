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

### 待办（下一步）

- [ ] `ACCEPTANCE.md` 验收线开跑前提交
- [ ] 动作清单（11 段舞蹈分训练/留出 + LAFAN1 候选）
- [ ] `motrixlab_mozi.py` 初版（以 `motrixlab_g1.py` 为模板）+ BAM `BamM6Hd1910MController` 移植
- [ ] 关卡 A：零位落地 + 执行器开环双引擎对比
- [ ] 问组织方：任务指标口径（G1 已确认不计入本人交付）
