# MOZI SuperMimic：Sim2Sim 迁移（MotrixLab 挑战赛 · 赛题 1）

基于开源 [mozi_rl](https://github.com/ZhibanpandaRobot/mozi_rl)（MOZI 19 关节舵机机器人）完成 Supermimic 全流程：参考动作重定向 → mjlab 策略训练 → MuJoCo 压测 → 跨引擎迁移到 MotrixLab（MotrixSim）→ 未见真人视频泛化评估 → 针对差距微调。

## 进度与记录

- 实验记录（含环境结论与验证证据）：[SuperMimic-MOZI/EXPERIMENT.md](SuperMimic-MOZI/EXPERIMENT.md)
- 验收线（开跑前定死）：`SuperMimic-MOZI/ACCEPTANCE.md`（待提交）

## 上游来源

- mozi_rl @ `db66e77`（MIT）——模型、重定向、训练与 sim2sim 工具
- MotrixLab @ `b59ac40`（Apache-2.0）——motrix_env_core / motrix_env_motrixsim
- 同队 G1 工作（方法参考与对照）见 `hongwei-2026/motrix` 的 `codex/supermimic-sim2sim` 分支

实现与实验由 lmj0209 使用 AI 辅助完成，个人贡献以本仓库提交记录为准。
