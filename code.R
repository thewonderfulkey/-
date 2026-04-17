library(tidyverse)
library(inspectdf)
library(xgboost)
library(caret)
library(pROC)
library(tidymodels)
library(scorecard)
library(yardstick)
library(PRROC)

train_data <- read_csv("data/train.csv")
test_data <- read_csv("data/test.csv")

# 保存测试数据集编号
test_id <- test_data$id

# 删除test数据的id列
test_data  <- test_data %>% select(-id)

# 转换测试集变量类型
test_data <- test_data %>%
  mutate(across(c(gender, Partner, Dependents, PhoneService,
                  MultipleLines, InternetService, OnlineSecurity,
                  OnlineBackup, DeviceProtection, TechSupport,
                  StreamingTV, StreamingMovies, Contract,
                  PaperlessBilling, PaymentMethod, SeniorCitizen), as.factor))


# 看数据结构
dim(train_data)
head(train_data)
glimpse(train_data)

# 转换变量类型
train_data <- train_data %>%
  mutate(across(c(gender, Partner, Dependents, PhoneService,
                  MultipleLines, InternetService, OnlineSecurity,
                  OnlineBackup, DeviceProtection, TechSupport,
                  StreamingTV, StreamingMovies, Contract,
                  PaperlessBilling, PaymentMethod, Churn, SeniorCitizen), as.factor))

# 检查是否有空缺值
inspect_na(train_data)

# 唯一值个数
train_data %>%
  summarise(across(everything(), n_distinct)) %>%
  pivot_longer(everything(), names_to = "feature", values_to = "unique_count") %>%
  arrange(desc(unique_count))

# 删除无用列
train_data <- train_data %>% 
  select(-id)

# 看目标变量
train_data %>% 
  count(Churn) %>% 
  mutate(prop = n / sum(n))

# 数值变量范围检查（异常值）
summary(train_data)

# 重复值检查
sum(duplicated(train_data))

# EDA
# 单变量分析
# 大致查看数值型变量的描述性统计信息
inspect_num(train_data)
# MonthlyCharges直方图
ggplot(train_data, aes(MonthlyCharges))+
  geom_histogram()
# MonthlyCharges与churn的关系
ggplot(train_data, aes(MonthlyCharges, Churn))+
  geom_boxplot()+
  coord_flip()

# tenure 直方图
ggplot(train_data, aes(tenure))+
  geom_histogram()
# tenure和churn的关系
ggplot(train_data, aes(tenure, Churn))+
  geom_boxplot()+
  coord_flip()

# total charges 直方图
ggplot(train_data, aes(TotalCharges))+
  geom_histogram()
# total charge和churn的关系
ggplot(train_data, aes(TotalCharges, Churn))+
  geom_boxplot()+
  coord_flip()

# 分类型变量
inspect_cat(train_data)
# 画contract和churn的关系图
ggplot(train_data, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill") +
  labs(y = "Proportion")


# 训练验证集划分
set.seed(1234)
train_data <- train_data %>%
  mutate(Churn = ifelse(Churn == "Yes", 1, 0))

data_split <- initial_split(train_data, prop = 0.8, strata = Churn)

train_split <- training(data_split)
val_split <- testing(data_split)


# woe分箱
bins <- woebin(train_split, y = "Churn")

# iv(information value) 信息量
iv <- iv(train_split, y = "Churn")
iv

# 挑选出信息量大于0.02的变量
selected_vars <- iv %>%
  filter(info_value > 0.02) %>%
  pull(variable)
selected_vars

# woe转换
train_woe <- woebin_ply(train_split, bins)
val_woe <- woebin_ply(val_split, bins)

# 结合iv大于0.02的变量选出转换后数据的变量
selected_woe_vars <- paste0(selected_vars, "_woe")

# 构建逻辑回归训练数据集
lg_data <- train_woe %>%
  select(Churn, all_of(selected_woe_vars))

# 构建验证数据集
val_data <- val_woe %>% 
  select(Churn, all_of(selected_woe_vars))

# 建立逻辑回归模型
lg_data$Churn <- as.factor(lg_data$Churn)

lg_model <- logistic_reg() %>% 
  set_engine("glm") %>% 
  fit(Churn ~ ., data = lg_data)

# 预测类别
lg_preds_class <- predict(lg_model, new_data = val_data, type = "class")
# 预测流失概率
lg_preds <- predict(lg_model, new_data = val_data, type = "prob")
lg_preds <- bind_cols(lg_preds, lg_preds_class, val_data)
lg_preds

# 混淆矩阵
lg_preds$Churn <- as.factor(lg_preds$Churn)
conf_mat(lg_preds, truth = Churn, estimate = .pred_class)
# 查看准确率、recall、precision、F1-score（基于混淆矩阵）
metric_set(accuracy, recall, precision, f_meas)(lg_preds, 
                                                truth = Churn, 
                                                estimate = .pred_class)

# ROC/AUC 验证
roc_obj <- roc(lg_preds$Churn, lg_preds$.pred_1)
plot(roc_obj)
auc(roc_obj)






# =========================
# XGBoost
# =========================

# 1. 准备训练/验证/测试数据
xgb_train <- train_split %>% select(-Churn, -gender, -PhoneService) %>% 
  mutate(tenure_group = case_when(
    tenure < 12 ~ "new",
    tenure < 36 ~ "mid",
    TRUE ~ "loyal"
  )) %>% 
  mutate(contract_tenure = interaction(Contract, tenure_group))

xgb_val   <- val_split %>% select(-Churn, -gender, -PhoneService) %>% 
  mutate(tenure_group = case_when(
    tenure < 12 ~ "new",
    tenure < 36 ~ "mid",
    TRUE ~ "loyal"
  )) %>% 
  mutate(contract_tenure = interaction(Contract, tenure_group))

xgb_test  <- test_data %>% select(-gender, -PhoneService) %>% 
  mutate(tenure_group = case_when(
    tenure < 12 ~ "new",
    tenure < 36 ~ "mid",
    TRUE ~ "loyal"
  )) %>% 
  mutate(contract_tenure = interaction(Contract, tenure_group))

y_tr  <- train_split$Churn
y_val <- val_split$Churn

# 2. 为了保证 one-hot 后列完全一致，把三份数据先合并再编码
all_x <- bind_rows(xgb_train, xgb_val, xgb_test)

all_matrix <- model.matrix(~ . - 1, data = all_x)

# 3. 再拆回去
n_tr  <- nrow(xgb_train)
n_val <- nrow(xgb_val)

x_tr  <- all_matrix[1:n_tr, ]
x_val <- all_matrix[(n_tr + 1):(n_tr + n_val), ]
x_test <- all_matrix[(n_tr + n_val + 1):nrow(all_matrix), ]

# 4. 转成 DMatrix
dtrain <- xgb.DMatrix(data = x_tr, label = y_tr)
dval   <- xgb.DMatrix(data = x_val, label = y_val)
dtest  <- xgb.DMatrix(data = x_test)

# 5. 参数设置
params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  max_depth = 6,
  eta = 0.05,
  subsample = 0.8,
  colsample_bytree = 0.8
)

# 6. 训练模型
set.seed(123)
xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 600,
  evals = list(train = dtrain, val = dval),
  early_stopping_rounds = 20,
  verbose = 1
)

# 7. 验证集预测与评估
val_pred <- predict(xgb_model, dval)

roc_obj <- roc(y_val, val_pred)
auc(roc_obj)
plot(roc_obj)

# 特征重要性分析
importance <- xgb.importance(model = xgb_model)
xgb.plot.importance(importance)

# 8. 测试集预测
test_pred <- predict(xgb_model, dtest)

# 9. 生成提交文件
submission <- tibble(
  id = test_id,
  Churn = test_pred
)

write_csv(submission, "submission.csv")


