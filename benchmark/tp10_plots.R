library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3extralearners)
library(data.table)
library(ggplot2)
lgr::get_logger("mlr3")$set_threshold("warn")
lgr::get_logger("bbotk")$set_threshold("warn")

set.seed(1)
n_rows <- 200
n_features <- 50
x_mat <- matrix(
  rnorm(n_rows * n_features), n_rows, n_features,
  dimnames = list(NULL, sprintf("x%02d", seq_len(n_features))))
y_vec <- as.numeric(x_mat[, 1:5] %*% rep(2, 5) + rnorm(n_rows))
sparse_task <- as_task_regr(data.frame(y = y_vec, x_mat), target = "y", id = "sparse")
boston_task <- as_task_regr(MASS::Boston, target = "medv", id = "Boston")
task_list <- list(boston_task, sparse_task)

knn_tuned <- auto_tuner(
  tuner = tnr("grid_search"),
  learner = lrn("regr.kknn", k = to_tune(1, 30)),
  resampling = rsmp("cv", folds = 3),
  measure = msr("regr.mse"))
knn_tuned$id <- "kknn.tuned"
l0learn_tuned <- auto_tuner(
  tuner = tnr("grid_search", resolution = 10),
  learner = lrn(
    "regr.l0learn", penalty = "L0L2", nGamma = 1L,
    gammaMax = to_tune(1e-3, 1e2, logscale = TRUE)),
  resampling = rsmp("cv", folds = 3),
  measure = msr("regr.mse"))
l0learn_tuned$id <- "l0learn.tuned"
learner_list <- list(
  lrn("regr.featureless"),
  knn_tuned,
  lrn("regr.cv_glmnet"),
  lrn("regr.l0learn"),
  l0learn_tuned)

set.seed(1)
bench_result <- benchmark(benchmark_grid(task_list, learner_list, rsmp("cv", folds = 5)))
score_dt <- bench_result$score(msr("regr.mse"))
score_dt[, algorithm := sub("^regr[.]", "", learner_id)]
score_dt[, algorithm := factor(algorithm, c(
  "featureless", "kknn.tuned", "cv_glmnet", "l0learn", "l0learn.tuned"))]
test_plot <- ggplot(score_dt, aes(regr.mse, algorithm)) +
  geom_point() +
  facet_grid(. ~ task_id, scales = "free") +
  scale_x_log10() +
  labs(x = "test MSE (5-fold CV, log scale)", y = "algorithm")
ggsave("benchmark/test_error.png", test_plot, width = 7, height = 3, dpi = 150)

gamma_grid <- 10^seq(-3, 2, by = 0.5)
lambda_grid <- 10^seq(-6, 0, by = 0.5)
make_learner <- function(param, value) {
  learner <- if (param == "gammaMax") {
    lrn("regr.l0learn", penalty = "L0L2", nGamma = 1L, gammaMax = value)
  } else {
    lrn("regr.l0learn", lambdaGrid = list(value))
  }
  learner$id <- sprintf("%s=%g", param, value)
  learner$predict_sets <- c("train", "test")
  learner
}
param_dt <- rbind(
  data.table(param = "gammaMax (penalty L0L2)", name = "gammaMax", value = gamma_grid),
  data.table(param = "lambda (penalty L0)", name = "lambda", value = lambda_grid))
param_dt[, learner_id := sprintf("%s=%g", name, value)]
curve_learners <- Map(make_learner, param_dt$name, param_dt$value)
set.seed(1)
curve_result <- benchmark(benchmark_grid(task_list, curve_learners, rsmp("cv", folds = 3)))
curve_scores <- curve_result$score(list(
  msr("regr.mse", predict_sets = "train", id = "subtrain"),
  msr("regr.mse", predict_sets = "test", id = "validation")))
curve_long <- melt(
  curve_scores[, .(task_id, learner_id, iteration, subtrain, validation)],
  measure.vars = c("subtrain", "validation"), variable.name = "set", value.name = "mse")
curve_long <- param_dt[curve_long, on = "learner_id"]
curve_mean <- curve_long[, .(mse = mean(mse)), by = .(task_id, param, value, set)]
best_dt <- curve_mean[set == "validation", .SD[which.min(mse)], by = .(task_id, param)]
curve_plot <- ggplot(curve_mean, aes(value, mse, color = set)) +
  geom_line() +
  geom_point() +
  geom_point(data = best_dt, shape = 1, size = 4) +
  facet_grid(task_id ~ param, scales = "free") +
  scale_x_log10() +
  scale_y_log10() +
  labs(
    x = "regularization hyperparameter (log scale, larger = more regularization)",
    y = "mean MSE over 3 folds (log scale)")
ggsave("benchmark/regularization.png", curve_plot, width = 8, height = 5, dpi = 150)

print(score_dt[, .(mean_mse = mean(regr.mse)), by = .(task_id, algorithm)])
print(best_dt)
