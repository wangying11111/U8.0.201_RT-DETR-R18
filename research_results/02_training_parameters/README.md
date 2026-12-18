# 基线参数与输入

[锁定配方与选择依据](r18_tomato_clean_v2_e150_p40_seed0/基线轮数与参数选择.md)采用 150 轮上限、patience 40。100、150、200 轮在不同学习率时间表上训练，均保留独立记录。

[原生 R18 种子、HSV 与 LetterBox 结果](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3-code/research_results/02_training_parameters/baseline_study/)按验证集对照。[IA-SFFM 学习率诊断](https://github.com/wangying11111/U8.0.201_RT-DETR-R18/tree/ch3-code/research_results/02_training_parameters/lr_study/学习率决策与迁移.md)中原配方 AP 为 71.45%，四组探针最高 71.24%，沿用原配方。

- [lr_study](lr_study/)
- [r18_tomato_clean_v2_e100_p40_seed0](r18_tomato_clean_v2_e100_p40_seed0/)
- [r18_tomato_clean_v2_e150_p40_seed0](r18_tomato_clean_v2_e150_p40_seed0/)
- [r18_tomato_clean_v2_e150_p40_seed1](r18_tomato_clean_v2_e150_p40_seed1/)
- [r18_tomato_clean_v2_e200_p40_seed0](r18_tomato_clean_v2_e200_p40_seed0/)
- [r18_tomato_clean_v2_regularized_e150_p40_seed0](r18_tomato_clean_v2_regularized_e150_p40_seed0/)
- [历史学习率入口.md](历史学习率入口.md)
