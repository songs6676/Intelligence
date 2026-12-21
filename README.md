# 多智能体躲猫猫

基于 [OpenAI 的躲猫猫研究](https://arxiv.org/abs/1909.07528)，用自博弈比较局部视野和全局视野下的躲藏策略。分类器根据躲藏者的记忆预测 75 毫秒后全队是否暴露。

[![训练前后、局部视野与全局视野的三组对局回放](demo/comparison.webp)](https://raw.githubusercontent.com/songs6676/Intelligence/main/demo/comparison.mp4)

[对比视频 · 21 秒](https://raw.githubusercontent.com/songs6676/Intelligence/main/demo/comparison.mp4) · [交互回放](demo/replay.html) · [分类器与评价指标](demo/classifier.html) · [实验报告](docs/report.pdf) · [逐局数据](data/fixed-two-sets.csv)

<details>
<summary>初版演示 · 双人分屏与对局回放（53 秒）</summary>

[![初版双人分屏与对局回放](demo/split-screen.webp)](https://raw.githubusercontent.com/songs6676/Intelligence/main/demo/split-screen.mp4)

[下载初版 MP4](https://raw.githubusercontent.com/songs6676/Intelligence/main/demo/split-screen.mp4) · 片中的规则和数据来自早期版本。

</details>

四个模型各训练 450,560 局。在两批固定对手测试中，局部视野组的平均躲藏时间占比分别为 65.6% 和 61.8%，全局视野组为 51.6% 和 52.0%。每组仅有两个训练种子。

下载仓库后可离线打开 `demo` 里的 HTML。运行 `python metrics.py` 可复算指标。真人对局支持单人接管和双人分屏。

```powershell
cd hide_seek
python -m pip install -r requirements.txt torch
npm ci --omit=dev
python server.py
```

[MuJoCo 环境来源](https://github.com/HaoyueQin/mujoco-hide-and-seek/tree/0022f1e1629413a67f0a8e1204316c19189e9b77) · [环境许可](hide_seek/upstream/LICENSE) · [mujoco-worldgen](hide_seek/upstream/vendor/mujoco-worldgen/LICENSE) · [Three.js](demo/three-LICENSE.txt)
