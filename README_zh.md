# Q1 人形机器人足球 · 两项拓展实验

[展示页](https://icarus-3.github.io/7104_Extensions/?lang=zh) · [离线复现包](https://github.com/icarus-3/7104_Extensions/releases/download/v1.0.0/7104-Q1-offline.zip) · [英文版](README.md) · [环境与排障](REPRODUCTION_GUIDE.md)

## 一键复现

1. 使用 x86-64 的 Ubuntu 24.04，或装有该系统的 Windows 11 + WSL 2。需 Python 3.12 和 Mesa 软件渲染，首次准备见 [START_HERE.txt](START_HERE.txt)。
2. 完整解压离线包。Windows 双击 **`RUN_WINDOWS.cmd`**。Linux 在解压目录运行 **`bash reproduce.sh`**。普通 Git 克隆首次运行需要联网，离线包已经包含 Python 依赖、权重、机器人资源和字体。
3. 打开 `runs/` 下最新目录。`STATUS.txt` 给出结论，`SUMMARY.txt` 给出各组分数，`comparison.json` 列出与参考记录有差异的局。四份 PDF 的第 3 页是本次实测，第 4 页为历史对照。

程序校验 SHA-256，在临时环境运行 100 个模块测试、7 个复现测试以及 8 个子测试，从冻结权重重新仿真 810 局，重新统计并编译报告。无需 CUDA。内存较少时，可运行 `bash reproduce.sh --workers 4`。`--check` 仅预检，`--rebuild` 仅读取逐局归档重建报告，两者都不会报告仿真通过。

| 项目 | 软件渲染参考值 | 报告 |
| --- | --- | --- |
| DSPS · Long Yongtu（MC64648） | 学生 519 局。注册集通过 280/320，进球站稳 299/320，回归 7/7，随机起点 93/128，单次强扰动 40/64。教师另跑 231 局，通过 103/103 与 128/128 | [中文](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf) · [English](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf) |
| 接球并射门 · Zhu Ruijie（MC65809） | 正式集进球 40/40，入区 39/40，严格成功 20/40，跌倒 1/40。含开发集共 60 局，严格成功 31/60，跌倒 1/60 | [中文](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf) · [English](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf) |

参考环境为 MuJoCo 3.17.0、PyTorch 2.9.0+cpu、NumPy 2.5.5、Mesa 25.2.8 llvmpipe。不同处理器或渲染器可能使闭环轨迹分叉。程序按每一局的输入、各项判定和汇总数据核验，保留差异，不会拿归档分数覆盖现场结果。

## 结果边界

- DSPS 早期训练用过主组 96 局做验证。其余 224 局通过 195 局。原生 NVIDIA EGL 的 314/320 作为历史记录保留。软件渲染的 55 局嵌套抽样与原 WSL 记录各项一致。
- 最终 RouteStudent 评测从静止球开始，测试带球入区和正面射门。早期滚动来球任务单列。原 V2 交接缺少最终评测程序与逐局轨迹。公开版的严格成功数依次为 12、8、11，原交接为 8、12、13。种子 1890009 进球后跌倒。
- 默认流程复现冻结模型评测。另附 DSPS 训练入口。原始 V2 完整训练和早期消融仅有历史材料。

[逐局输入与判定](reproduce/reference/) · [统计代码](reproduce/aggregate.py) · [来源](reproduce/SOURCES.md) · [校验清单](SHA256SUMS.txt)
