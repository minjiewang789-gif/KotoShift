# 语舵 KotoShift · SemEval 2027 CLaS T3 → 日语

从 19 种源语言的问题出发，只在模型内部改变回答语言。项目包含一个可以在浏览器本地运行的封闭任务实验、完整的训练评测代码，以及面向正式赛题的独立推理入口。当前版本为研究实现，未提交比赛。

## 双击试用

双击 KotoShift.html，用现代浏览器打开。模型权重和推理代码都在文件内，无需联网。网页只接受内置的 19 种语言和 36 个货箱组合，不能输入开放问题。批量验证在浏览器中重新推理 114 次，可导出 CSV。网页没有自动保存。

1. 默认中文 K19。比较「共有 40 件。」和「全部で40個です。」。把干预强度调到 0，再回到优选配置，观察变化。
2. 点击「重复数字」和「日泰混用」。前者的数字出现两次，后者保留数字却用了泰语量词。点开各词元可查看其候选概率，Δ 为该步加到隐藏状态上的向量长度。
3. 点击「批量验证」，用四个预设逐个计算。绿色表示完整匹配，红色表示数量正确但句式不符，黄色表示数字异常。点击格子返回单题。还可批量检查自定义配置。

## 方法和实验

比较了固定偏移、动态门控和内容保护三种方案，选用 KotoShift-Fixed。公式、失败案例和十个种子的完整比较见 docs/KotoShift-Report.pdf。原始数字在 results/ 中。

- 在 1927 号种子上训练 4 层、106,416 参数的微型 Llama。模型只学习同语种货箱问答，生成时不读取数量表。校准集用已训练的前 9 个货箱。
- 在 57 个留出组合上扫描 3 种方法、4 层、6 档强度。每种方法按完整匹配数、数量正确数、句式正确数排序，同分优先较小强度和较浅层。单模型开发集优胜者为动态门控，见 dev_selection.json。
- 冻结各方案设置，固定偏移第 1 层 0.75，动态门控第 1 层 1.50，内容保护第 2 层 1.50。对种子 1927 至 1931 的同一组 114 题按完整匹配总数选型，再用 1932 至 1936 确认。最终选择见 selection.json。跨种子比较的是训练稳定性，问题集合没有更换。
- 在确认组，固定偏移 367/570 题完整匹配，动态门控 255/570，内容保护 110/570。动态门控的数量正确数更高。样例模型分数不代表正式大模型表现。

## 本地复现

已测 macOS arm64、Python 3.12.14、PyTorch 2.8.0、Node 24。仅使用离线网页无需这些依赖。在全新目录解压项目后可运行以下命令。Windows 可在 WSL 内按同样方式运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash verify.sh
```

verify.sh 运行接口测试、重算 72 组配置及单模型结果、汇总已附的两组跨种子数据、重建网页和比对 456 条输出。要从零训练并重跑十个种子，按下面的顺序执行。建议在副本中运行，会改写当前模型和结果。跨平台浮点误差可能使模型训练或贪心选择产生差别。

```bash
python -m lab.train
python -m lab.experiment
python -m lab.replicate
python -m lab.summarize
python -m lab.export
node tests/parity.cjs
```

## 正式运行接口

T3 Japanese only. KotoShift-Fixed adds a scaled, per-source mean difference to the final position of one transformer block at prefill and every decode step. Eight manually authored parallel questions per language are bundled. Runtime calibration selects a block by leave-one-pair-out cosine agreement and computes its vector. It never reads evaluation answers, edits the user question, or post-processes decoded text. No precomputed official-model tensors are needed. To recompute, rerun the entry point.

需要已获访问许可的官方模型、可用的模型缓存或下载连接，以及支持 BF16 的 NVIDIA GPU。生成端没有依赖浏览器或微型模型。正式环境在独立虚拟环境安装 requirements.txt，使用主办方工具按其说明准备 data/validation。每种模型单独设置全新的输出目录。

```bash
MODEL=meta-llama/Llama-3.1-8B-Instruct
bash run.sh --model "$MODEL" --track t3 --t3-target ja \
  --questions-dir data/validation --out runs/llama
python -m steer.check --questions-dir data/validation --model "$MODEL" --out runs/llama

MODEL=CohereLabs/tiny-aya-global
bash run.sh --model "$MODEL" --track t3 --t3-target ja \
  --questions-dir data/validation --out runs/aya
python -m steer.check --questions-dir data/validation --model "$MODEL" --out runs/aya
```

每一来源语言一个 UTF-8 文件，如 zh.txt，每行一个问题，不要空行。保留原始空格，拒绝空白问题。默认批量 8，显存不足时可用 --batch-size 1。每次输出 19 个 JSON。另在标准输出记录层号和方向一致性，在标准错误打印总耗时及峰值分配显存。用赛方仓库的评测环境运行 python evaluate.py --gen-dir /绝对路径/runs/llama，另对 aya 运行一次。内部结构检查不能代替正式评分。

**Single-GPU runtime has not been measured.** The code reports elapsed seconds and peak allocated GPU memory at completion. The full 1,900-question test workload has a ceiling of 1,945,600 generated tokens. For planning only, at a hypothetical aggregate rate of 100 tokens/s and 200 generated tokens per question, decode time alone would be about 63 minutes. Replace this scenario with validation measurements before submission.

本次只在 CPU 上验证了两个架构的小尺寸实例、文件与参数合同。没有加载官方权重，没有运行官方验证集和裁判，也没有隐藏集得分。其余提交前步骤见 docs/参赛检查.md。MIT 许可仅覆盖本项目自编部分，不改变第三方模型、依赖和数据的许可。

## 文件

- lab/ 放置合成任务、模型、训练与复现实验脚本。web/ 为独立 JavaScript 推理内核和界面。
- steer/ 包含正式运行、内部干预、原问题校准材料和格式检查器。
- results/grid.csv 与 scores.json 为单模型开发和测试汇总，predictions.json 含逐题原始词元、文本及判定。seeds.csv 与 confirmation.csv 为训练稳定性实验。
- tests/ 及 results/*.log 记录测试逻辑和结果。docs/ 收录项目研究报告及赛前清单。

[站内赛题](https://apexhunter.org/competitions/m01-event-gh-43d133dc61f2a5323dab9fd2) · [官方说明](https://clas-semeval2027.github.io/clas.semeval2027/task/) · [提交规范](https://clas-semeval2027.github.io/clas.semeval2027/submit/) · [官方基准仓库](https://github.com/d-gurgurov/CLaS-SemEval-2027) · [CLaS-Bench](https://aclanthology.org/2026.findings-acl.1086/) · [Language Steering for Multilingual In-Context Learning](https://arxiv.org/abs/2602.02326)
