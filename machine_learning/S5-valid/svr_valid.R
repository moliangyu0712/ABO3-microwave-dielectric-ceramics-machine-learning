# =========================================================
# 0. 加载程序包
# =========================================================

library(Metrics)
library(e1071)

# =========================================================
# 1. 文件路径
# =========================================================

# fig7.py exports the G2 and G3 columns of data.xlsx into this directory.
args <- commandArgs(trailingOnly = TRUE)
output_dir <- if (length(args)) args[[1]] else "output"
data_file <- file.path(output_dir, "targ~ppv+cv+pfi+t+d.csv")
validation_file <- file.path(output_dir, "G3.csv")

# 如果输出文件夹不存在，则创建
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

# =========================================================
# 2. 读取数据
# =========================================================

data <- read.csv(
  data_file,
  fileEncoding = "UTF-8",
  stringsAsFactors = FALSE,
  na.strings = c("", "NA", "NaN", "NULL")
)

validation1 <- read.csv(
  validation_file,
  fileEncoding = "UTF-8",
  stringsAsFactors = FALSE,
  na.strings = c("", "NA", "NaN", "NULL")
)

# =========================================================
# 3. 检查目标变量
# =========================================================

target_name <- "targ"

if (!(target_name %in% names(data))) {
  stop("训练数据中不存在目标变量列：", target_name)
}

if (!(target_name %in% names(validation1))) {
  stop("验证数据中不存在目标变量列：", target_name)
}

# 检查训练集和验证集的变量名称是否一致
if (!setequal(names(data), names(validation1))) {
  stop("训练数据和验证数据的列名不一致，请检查两个 CSV 文件。")
}

# =========================================================
# 4. 将数据安全地转换为数值型
# =========================================================
# 适用于 targ、ppv、cv、pfi、t、d 等均为数值变量的情况

to_numeric <- function(x, column_name) {

  # 如果本身已经是数值型，直接返回
  if (is.numeric(x)) {
    return(x)
  }

  # factor 先转为字符，避免直接 as.numeric(factor) 得到编码值
  x_character <- trimws(as.character(x))

  # 将常见的空值标记转换为 NA
  x_character[x_character %in% c(
    "", "NA", "NaN", "NULL", "-", "－"
  )] <- NA

  # 去除数字中的逗号，例如 "1,234.5"
  x_character <- gsub(",", "", x_character, fixed = TRUE)

  # 转换为数值
  x_numeric <- suppressWarnings(as.numeric(x_character))

  # 检查哪些内容无法转换为数值
  invalid_index <- !is.na(x_character) & is.na(x_numeric)

  if (any(invalid_index)) {
    invalid_values <- unique(x_character[invalid_index])

    stop(
      paste0(
        "列“", column_name,
        "”中存在无法转换为数值的内容：",
        paste(invalid_values, collapse = ", "),
        "\n请检查原始 CSV 文件。"
      )
    )
  }

  return(x_numeric)
}

# 目标变量转为数值型
data[[target_name]] <- to_numeric(
  data[[target_name]],
  target_name
)

validation1[[target_name]] <- to_numeric(
  validation1[[target_name]],
  target_name
)

# 预测变量
feature_names <- setdiff(names(data), target_name)

# 统一转换预测变量为数值型
for (feature in feature_names) {

  data[[feature]] <- to_numeric(
    data[[feature]],
    feature
  )

  validation1[[feature]] <- to_numeric(
    validation1[[feature]],
    feature
  )
}

# =========================================================
# 5. 删除训练数据中含缺失值的样本
# =========================================================

train_complete_index <- complete.cases(
  data[, c(target_name, feature_names), drop = FALSE]
)

data_model <- data[train_complete_index, , drop = FALSE]

if (nrow(data_model) < 2) {
  stop("删除缺失值后，训练数据不足，无法建立 SVR 模型。")
}

# 验证集的预测变量不能含有缺失值
validation_complete_index <- complete.cases(
  validation1[, feature_names, drop = FALSE]
)

if (!all(validation_complete_index)) {
  warning(
    sum(!validation_complete_index),
    " 个验证样本的预测变量含有缺失值，这些样本的预测结果将设置为 NA。"
  )
}

# =========================================================
# 6. 自定义 R2 函数
# =========================================================

r2_machine_learning <- function(y_true, y_pred) {

  valid_index <- complete.cases(y_true, y_pred)

  y_true <- as.numeric(y_true[valid_index])
  y_pred <- as.numeric(y_pred[valid_index])

  if (length(y_true) == 0) {
    return(NA_real_)
  }

  if (length(y_true) < 2) {
    return(NA_real_)
  }

  sse <- sum((y_true - y_pred)^2)
  sst <- sum((y_true - mean(y_true))^2)

  # 当真实值完全相同时，R2没有定义
  if (sst == 0) {
    return(NA_real_)
  }

  r2 <- 1 - sse / sst

  return(r2)
}

# =========================================================
# 7. 设置循环次数并创建预测矩阵
# =========================================================

n_iter <- 1000

pred_validation1 <- matrix(
  NA_real_,
  nrow = nrow(validation1),
  ncol = n_iter
)

colnames(pred_validation1) <- paste0(
  "Run_",
  seq_len(n_iter)
)

# =========================================================
# 8. 1000次随机划分、训练SVR并预测验证集
# =========================================================

for (a in seq_len(n_iter)) {

  set.seed(a)

  # 按照 70% / 30% 进行不放回随机划分
  train_index <- sample(
    seq_len(nrow(data_model)),
    size = floor(0.7 * nrow(data_model)),
    replace = FALSE
  )

  train <- data_model[train_index, , drop = FALSE]
  test  <- data_model[-train_index, , drop = FALSE]

  # 防止极端情况下训练数据不足
  if (nrow(train) < 2) {
    warning("第 ", a, " 次训练样本不足，跳过该次循环。")
    next
  }

  # 使用 x 和 y 形式建模，避免公式自动处理变量时产生问题
  svr_model <- svm(
    x = train[, feature_names, drop = FALSE],
    y = train[[target_name]],
    gamma = 1,
    cost = 8,
    kernel = "radial"
  )

  # 只对预测变量完整的验证样本进行预测
  prediction <- rep(NA_real_, nrow(validation1))

  prediction[validation_complete_index] <- predict(
    svr_model,
    newdata = validation1[
      validation_complete_index,
      feature_names,
      drop = FALSE
    ]
  )

  # 保存当前循环的预测值
  pred_validation1[, a] <- prediction

  cat("finish:", a, "\n")
}

# =========================================================
# 9. 计算1000次预测的平均值
# =========================================================

pred_validation1_mean <- rowMeans(
  pred_validation1,
  na.rm = TRUE
)

# 对所有循环均为 NA 的样本，rowMeans(..., na.rm = TRUE)
# 会返回 NaN，这里统一改为 NA
pred_validation1_mean[
  is.nan(pred_validation1_mean)
] <- NA_real_

# =========================================================
# 10. 计算 R2 和 RMSE
# =========================================================

valid_metric_index <- complete.cases(
  validation1[[target_name]],
  pred_validation1_mean
)

if (sum(valid_metric_index) == 0) {
  stop("没有可用于计算 R2 和 RMSE 的有效样本。")
}

r2_validation1 <- r2_machine_learning(
  y_true = validation1[[target_name]],
  y_pred = pred_validation1_mean
)

rmse_validation1 <- Metrics::rmse(
  actual = validation1[[target_name]][valid_metric_index],
  predicted = pred_validation1_mean[valid_metric_index]
)

# =========================================================
# 11. 整理结果
# =========================================================

r2_result <- data.frame(
  Validation_Set = "validation1",
  R2 = r2_validation1,
  RMSE = rmse_validation1,
  Valid_Samples = sum(valid_metric_index)
)

# 另外保存平均预测值
prediction_result <- data.frame(
  Actual = validation1[[target_name]],
  Mean_Prediction = pred_validation1_mean
)

# =========================================================
# 12. 输出结果文件
# =========================================================

write.csv(
  pred_validation1,
  file = file.path(
    output_dir,
    "pred_test_validation_pred.csv"
  ),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

write.csv(
  prediction_result,
  file = file.path(
    output_dir,
    "pred_test_validation_mean.csv"
  ),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

write.csv(
  r2_result,
  file = file.path(
    output_dir,
    "r2_test.csv"
  ),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

cat("\n计算完成！\n")
cat("R2 =", r2_validation1, "\n")
cat("RMSE =", rmse_validation1, "\n")
cat("有效样本数 =", sum(valid_metric_index), "\n")
