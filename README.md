# Independent Research 001

**Same Marginal Probability and Lag-One Correlation, Different Failure-Run Risks**

This reproducible technical report compares independent Bernoulli lots, an exchangeable Beta–Bernoulli process, and a stationary two-state Markov chain. The dependent models share the marginal failure probability and the entire adjacent-pair law.

When the two calibration parameters lie in (0,1), a prespecified block of three or more failures has higher probability under Beta–Bernoulli. For each fixed run length of at least three, the at-least-once probability is eventually higher under Markov as the window grows. At p = 0.05, lag-one correlation = 0.20, and run length 3, the first such reversal occurs at 14 lots. The respective Markov and Beta–Bernoulli risks at 100 lots are 19.50% and 8.54%.

## Files

- [Technical report](Failure_Run_Risks_Technical_Report.pdf)
- [Reproduction archive](Independent_Research_001_Reproduction.zip) with source code, all exact probability tables, the full distributions of the longest run, nine figures, and validation logs
- The four Python sources and their pinned requirements are also available at the repository root.

## Reproduce

Use Python 3.12. Run the following commands from the extracted archive or a clone of this repository.

    python -m pip install -r requirements.txt
    python -m unittest -v check_models
    python study.py --output rerun

The complete run generates the 480-window grid, 1,440 threshold comparisons, the 120 full-support longest-run tables for each model, and 15 fixed-seed simulation checks.

## Contributions and scope

The project initiator specified the research question, models, parameter grid, validation requirements, and supplier-monitoring scenario. OpenAI Codex reviewed literature, prepared and checked the derivations, generated and ran Python, produced the graphics, and drafted the report. The project uses mathematical models and simulated paths. The report is shared before independent academic review.

The 1%, 5%, and 10% cutoffs are illustrations for internal monitoring plans. Food-safety critical hazards remain subject to applicable legal standards and mandatory controls.

## 中文说明

本项目比较相同边际不合格率和相邻相关下的两种相依模型。报告区分指定起点的连续失效概率与整个观察窗至少触发一次的概率。复现包包含完整参数结果、最长游程分布、九组图表及测试记录。项目发起者设定研究问题和参数，文献查核、数学推导、代码运行和初稿由 Codex 完成。
