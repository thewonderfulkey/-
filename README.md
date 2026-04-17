## 项目简介
该项目是基于过往收集的客户数据，预测有哪些客户会流失，哪些不会，流失的概率是多少，最终以ROC/AUC来评分

### 项目流程简介
第一步：EDA分析

从数据结构、单变量、到与Churn的关系逐层分析
发现像 Contract、tenure、MonthlyCharges 是关键影响因素

第二步：特征工程 + baseline模型

用 WOE 分箱 + IV筛选变量（保留IV>0.02）
建立逻辑回归模型作为 baseline
在验证集上用 AUC、ROC、F1-score 做评估

第三步：高级模型优化

使用 XGBoost 建模
做了特征工程（tenure分组、交叉特征）
用 early stopping 等参数控制过拟合
最终用 AUC 作为核心指标优化模型

整个项目核心是：
从EDA → baseline → boosting模型的完整机器学习流程，并重点优化模型的排序能力（AUC）
