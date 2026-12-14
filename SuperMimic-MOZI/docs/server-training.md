# 巧工服务器训练手册（3070）

目标：在服务器上完成 ② 跑通训练流程（单动作 → 压测 13/13 → 多动作），把 checkpoint 带回来做 MotrixSim 迁移。
对应方案日期：烟测 12/17 前后接入，关卡 C（13/13）目标 12/21。

## 0. 上服务器先检查

```bash
nvidia-smi                      # 确认 3070、空闲显存 >= 6GB（8GB 卡要干净）
df -h ~                         # 磁盘 >= 30GB
python3 --version               # 后面用 conda，无所谓
```

如果 GitHub 拉不动：`export HTTPS_PROXY=<服务器代理>` 或用镜像。GitHub 依赖只有 mozi_rl 源码（小）。

## 1. 环境安装（一次，约 30-60 分钟）

```bash
# 固定版本 mozi_rl
git clone https://github.com/ZhibanpandaRobot/mozi_rl.git
cd mozi_rl && git checkout db66e77

# 固定版本 BAM（训练验证过的版本，不能用 PyPI 版）
BAM_REV=62bd8ce12154340be97e06f7f41a0ca8f116d967
BAM_CACHE="$HOME/.cache/mozi"
mkdir -p "$BAM_CACHE"
curl --fail --location --retry 2 "https://codeload.github.com/Rhoban/bam/tar.gz/$BAM_REV" -o "$BAM_CACHE/bam-$BAM_REV.tar.gz"
tar -xzf "$BAM_CACHE/bam-$BAM_REV.tar.gz" -C "$BAM_CACHE"
export BAM_SRC="$BAM_CACHE/bam-$BAM_REV"

bash tools/set_up.sh --bam-src "$BAM_SRC"
conda activate mozi_train

# 自检：应报质量 1.111 kg、19 个自由度
python -m rl.scripts.doctor --require-bam
```

若 `set_up.sh` 里 pip 慢：`export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=8`。

## 2. 烟测（先跑这个！定预算）

```bash
# 不占 GPU 的配置检查
python tools/train_supermimic.py --motion_name hiphop_dance --dry-run

# 200 轮烟测：记下每轮秒数和显存占用
python tools/train_supermimic.py --motion_name hiphop_dance --iterations 200
# 另开一个终端: nvidia-smi -l 5   记录显存峰值
```

**决策点**：设每轮 `s/iter`，
- 5000 轮 ≤ 6h → 直接跑完整训练
- 6-15h → 跑一晚
- >15h → 降 `--num-envs`（默认值在日志里看）或考虑只训单动作
输出目录：`rl/runs/<motion_name>/<时间戳>/`，产物 `policy.onnx` + `policy.json` + `metrics.jsonl`。

## 3. 单动作完整训练（关卡 C 的入场券）

```bash
python tools/train_supermimic.py --motion_name hiphop_dance --iterations 5000
# 舞蹈是循环动作，默认 --cyclic 不用动；非循环片段才加 --no-cyclic
```

## 4. MuJoCo 压测（关卡 C 验收：13/13 不跌倒）

```bash
python tools/sim2sim.py --policy rl/runs/hiphop_dance/<时间戳>/policy.json --stress
```

报告自动生成并绑定权重哈希；13/13 即过关。失败的话：换 seed 再训（`--seed`）、或加 `--iterations`。

## 5. 多动作策略（时间允许再做）

把 `train_clips.json`（本仓库 `SuperMimic-MOZI/` 下）传到服务器 mozi_rl/ 里：

```bash
python tools/train_supermimic.py --motion train_clips.json --iterations 5000
python tools/sim2sim.py --policy rl/runs/<run>/policy.json --stress
```

官方只演示过单动作，多动作没人验证过——失败属正常，如实记录（方案风险表第 4 条）。

## 6. 带回来什么

从 `rl/runs/<motion>/<时间戳>/` 打包（整个目录）：
- `policy.onnx` + `policy.json`（迁移 MotrixSim 的输入）
- `metrics.jsonl`（训练曲线证据）
- 压测报告 JSON（关卡 C 证据）
- 每个文件算 SHA256：`sha256sum policy.onnx policy.json`

传回本地放 `mozi-supermimic/SuperMimic-MOZI/checkpoints/<motion>/`（gitignore 已排除大文件，评测 JSON 单独拷到 results/）。

## 7. 排错速查

| 症状 | 处置 |
| --- | --- |
| `nvidia-smi` 空闲 <6GB | 找占卡进程：`fuser -v /dev/nvidia*`；清不掉就降 num-envs 试 |
| doctor 报 BAM 版本不对 | 检查 BAM_SRC 指向的 rev 是否 `62bd8ce1` |
| 训练中途 OOM | 降 `--num-envs`（减半），或 `--wm-batch-size` 减半 |
| codeload.github.com 拉不动 | 多 retry，或本地（有代理）下载后 scp 上去 |
| 压测个别场景跌倒 | 先看报告里哪个场景（延迟/低压/地面），对应调 `--delay-*` 重训或加轮数 |
