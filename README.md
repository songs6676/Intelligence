# 多智能体躲猫猫

**如果知道墙后有人，蓝队就能躲得更久吗？** 这个课程项目给躲藏者两种视野，让它们分别与寻找者进行自博弈。训练到每个模型 450,560 局时，局部视野组在两批固定对手测试里都躲得更久。

[实验报告](docs/report.pdf) · [对局回放](demo/replay.html) · [分类器与评价指标](demo/classifier.html) · [逐局数据](data/fixed-two-sets.csv) · [真人对局](#真人对局)

![同一房间中两组智能体的对局回放](docs/shot-3.png)

下载仓库后，在浏览器里打开 `demo/replay.html`，用数字键 1–7 切换片段，拖动镜头查看墙后的情况。两份 HTML 都可以离线打开。

## 两组看到了什么

- 局部视野下，蓝队只知道前方 135° 视野内且没有被遮挡的对象。
- 上帝视角下，蓝队可以取得在场角色和道具的状态。墙体仍靠测距射线感知，抓取和锁定仍受距离、视线限制。
- 红队始终使用局部视野。只要一名红方看见任意一名蓝方，蓝队就算暴露。

训练由两个阵营自博弈，使用 PPO 更新策略。智能体通过注意力整合对象特征，用 256 维 LSTM 记住最近的观察。训练短局有 32 步准备和 48 步追逐，每步 75 毫秒。双方起初各 2 人，后期每队随机 1 至 2 人。

## 两批测试

冻结每种视野下的两个模型，训练种子分别为 17、43。测试时双方使用相同的地图清单，红方统一换成固定脚本。每行汇总 32 张地图 × 2 个种子，共 64 局。躲藏占比按每局追逐阶段未暴露的时间比例取平均。

| 地图 | 蓝方视野 | 躲藏占比 | 蓝方获胜 | 暴露精确率 | 暴露召回率 | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 9001–9032 | 局部 | 65.6% | 44/64 | 77.7% | 57.2% | 0.744 |
| 9001–9032 | 上帝 | 51.6% | 30/64 | 68.0% | 56.5% | 0.630 |
| 19001–19032 | 局部 | 61.8% | 40/64 | 70.0% | 51.8% | 0.690 |
| 19001–19032 | 上帝 | 52.0% | 31/64 | 66.8% | 58.3% | 0.641 |

第二批测试里，上帝视角组能报出更多实际暴露的时刻，误报也更多。每种视野仅训练了两个种子，两组走过的路线、实际遇到的危险也不同。结果只支持对这四个模型的描述。目前尚无证据表明它们已稳定学会用箱子筑堡。[工具使用对照数据](data/interventions.csv)

### 75 毫秒后会暴露吗？

每名在场躲藏者各做一次判断，标签取下一步的全队暴露状态。“安全”只表示这一判定时刻没有红方看见蓝方。预测分支读取策略的记忆，分类误差只更新这个分支。评价时先汇总同组的混淆矩阵，再计算指标。

![两组视野下的实录揭晓](docs/shot-answer.png)

在仓库根目录运行 `python metrics.py` 即可用 Python 标准库复算 256 局的统计量。打开 `demo/classifier.html` 可逐项查看准确率、精确率、召回率、F1 和 Macro-F1 的计算。

## 真人对局

原环境为 Windows、Python 3.12 和 Node.js。以下命令在仓库根目录的 PowerShell 中执行。使用随附的模型需要 PyTorch，真人模式和离线回放不要求 CUDA。

~~~powershell
cd hide_seek
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt torch
npm ci --omit=dev
.\.venv\Scripts\python.exe server.py
~~~

在打开的页面中选观战、扮演一方或双人分屏。真人局是 1 对 1，先准备 10 秒，再追逐 20 秒。蓝方累计被看见超过 10 秒，红方获胜，恰好 10 秒为平局。回放列表含 4 份模型导出和 8 段记录。

## 训练与代码

GPU 训练需要支持 CUDA 的 PyTorch 和 MuJoCo Warp。原实验使用 PyTorch 2.12.1+cu130。以下命令仍在 `hide_seek` 目录执行，最后一条只打印训练计划。

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-warp.txt
.\.venv\Scripts\python.exe continue_warp.py --map-kind rooms --seed 17 --total 4096 --dry-run
~~~

确认配置后去掉 `--dry-run` 可从头训练两种视野。公开的 NPZ 用于推理，没有附带优化器存档。配置文件记录的是原训练批次的起止设置，表中使用的是其中第 36,044,800 步的模型。

- [随机房间](hide_seek/room_maps.py) · [物理环境](hide_seek/arena.py) · [GPU 并行采样](hide_seek/warp_rollout.py)
- [策略网络](hide_seek/recurrent.py) · [策略和分类器更新](hide_seek/ppo.py) · [独立评测](hide_seek/exam.py)

## 来源

研究灵感来自 OpenAI 的 [Emergent Tool Use From Multi-Agent Autocurricula](https://arxiv.org/abs/1909.07528)。项目沿用 [HaoyueQin 的 MuJoCo 适配](https://github.com/HaoyueQin/mujoco-hide-and-seek/tree/0022f1e1629413a67f0a8e1204316c19189e9b77)，加入视野对照、暴露预测、随机房间训练和本地对局。

[环境许可](hide_seek/upstream/LICENSE) · [mujoco-worldgen 许可](hide_seek/upstream/vendor/mujoco-worldgen/LICENSE) · [Three.js 许可](demo/three-LICENSE.txt)
