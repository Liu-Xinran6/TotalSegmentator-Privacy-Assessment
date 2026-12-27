# GitHub 上传说明（中文版）

## 上传前

1. 本整理包只包含分析脚本、**汇总** CSV、图表、英文报告和说明文件；不包含原始 CT、成员名单、逐扫描攻击分数或模型权重。
2. **先创建 Private（私有）仓库**，完成数据许可、合作方代码授权和院校政策检查以后，再考虑改成 Public（公开）。
3. 不要把 HPC 的整个 `d1_training_privacy` 文件夹拖进 GitHub；只上传本整理包解压后的内容。

## 网页操作

1. 下载 `medical-segmentation-membership-inference_GitHub_Ready.zip` 到自己的电脑，并**解压**（GitHub 不会自动解压你当作文件上传的 ZIP）。
2. 登录 GitHub，创建一个**Private** repository，仓库名建议为 `medical-segmentation-membership-inference`。
3. 如果 GitHub 的新仓库有空白页面，选择 **uploading an existing file**；也可以在仓库中选择 **Add file → Upload files**。
4. 打开刚刚解压的文件夹，将其中的 `README.md`、`.gitignore`、`requirements.txt`、`LICENSE_NOTICE.md`，以及 `analysis/`、`results/`、`figures/`、`docs/` 内的内容拖到上传区域。注意保留文件夹结构。
5. 提交（Commit）之前确认待上传列表中**没有** `.pth`、`.npz`、`per_scan_scores.csv`、`protocol_split*/`、原始 CT 或 HPC 日志。
6. 完成后打开 README，查看四张图是否正常显示；检查 `analysis/`、`results/`、`figures/`、`docs/` 是否完整。

## 用电脑本地验证（可选）

```bash
python -m pip install -r requirements.txt
python analysis/check_public_results.py
python analysis/make_figures.py --out-dir reproduced_figures
```

`paired_bootstrap.py` 和 `validate_checkpoints.py` 需要留在私有 HPC 上的数据/模型，GitHub 仓库**不包括**这些敏感输入。这是预期的，并不表示代码出错。

## 如何解释仓库

这是一个小规模 CT 分割研究 PoC，展示三组**内部划分**中 Epoch 250→300 的 Loss 和 Gradient Norm MIA AUC 增加。原定 Early Stopping 在三个 Split 中都**没有触发**，不能宣称早停隐私防护已获验证。DP-SGD 尚未实施；不应填写 ε、δ 或声称具有正式差分隐私保证。
