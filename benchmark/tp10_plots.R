library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3extralearners)
library(data.table)
library(ggplot2)
lgr::get_logger("mlr3")$set_threshold("warn")
lgr::get_logger("bbotk")$set_threshold("warn")

seed_value <- 1
n_rows <- 200
n_features <- 50
true_features <- 1:5
true_coef <- 2
outer_folds <- 5
inner_folds <- 3
log_gamma_range <- c(-3, 2)
log_lambda_range <- c(-6, 0)
log_step <- 0.5
grid_resolution <- 10
max_neighbors <- 30
id_prefix <- "^regr[.]"
mse_measure <- msr("regr.mse")
inner_cv <- rsmp("cv", folds = inner_folds)
plot_dir <- "benchmark"
set_colors <- c(subtrain = "#E69F00", validation = "#0072B2")

set.seed(seed_value)
sim_feature_mat <- matrix(
  rnorm(n_rows * n_features), n_rows, n_features,
  dimnames = list(NULL, sprintf("x%02d", seq_len(n_features))))
sim_target_vec <- as.numeric(
  sim_feature_mat[, true_features] %*% rep(true_coef, length(true_features)) +
    rnorm(n_rows))
sparse_task <- as_task_regr(
  data.frame(y = sim_target_vec, sim_feature_mat),
  target = "y", id = "sparse")
boston_task <- as_task_regr(MASS::Boston, target = "medv", id = "Boston")
task_list <- list(boston_task, sparse_task)

make_tuner <- function(learner, learner_id) {
  tuned_learner <- auto_tuner(
    tuner = tnr("grid_search", resolution = grid_resolution),
    learner = learner,
    resampling = inner_cv,
    measure = mse_measure)
  tuned_learner$id <- learner_id
  tuned_learner
}
knn_tuned <- make_tuner(
  lrn("regr.kknn", k = to_tune(1, max_neighbors)), "kknn.tuned")
l0learn_tuned <- make_tuner(
  lrn("regr.l0learn", penalty = "L0L2", nGamma = 1L,
    gammaMax = to_tune(
      10^log_gamma_range[1], 10^log_gamma_range[2], logscale = TRUE)),
  "l0learn.tuned")
learner_list <- list(
  lrn("regr.featureless"),
  knn_tuned,
  lrn("regr.cv_glmnet"),
  lrn("regr.l0learn"),
  l0learn_tuned)
algorithm_levels <- sub(id_prefix, "", sapply(learner_list, `[[`, "id"))

set.seed(seed_value)
bench_result <- benchmark(benchmark_grid(
  task_list, learner_list, rsmp("cv", folds = outer_folds)))
bench_scores <- bench_result$score(mse_measure)
test_err_dt <- bench_scores[, .(
  task_id,
  algorithm = factor(sub(id_prefix, "", learner_id), algorithm_levels),
  test_mse = regr.mse)]
test_plot <- ggplot(test_err_dt, aes(test_mse, algorithm)) +
  geom_point() +
  facet_grid(. ~ task_id, scales = "free") +
  scale_x_log10() +
  labs(
    x = sprintf("test MSE (%d-fold CV, log scale)", outer_folds),
    y = "algorithm")
ggsave(
  file.path(plot_dir, "test_error.png"), test_plot,
  width = 7, height = 3, dpi = 150)

grid_dt <- rbind(
  data.table(
    hyperparameter = "gammaMax (penalty L0L2)", param_name = "gammaMax",
    param_value = 10^seq(log_gamma_range[1], log_gamma_range[2], log_step)),
  data.table(
    hyperparameter = "lambda (penalty L0)", param_name = "lambda",
    param_value = 10^seq(log_lambda_range[1], log_lambda_range[2], log_step)))
grid_dt[, learner_id := sprintf("%s=%g", param_name, param_value)]
make_curve_learner <- function(param_name, param_value, learner_id) {
  curve_learner <- if (param_name == "gammaMax") {
    lrn("regr.l0learn", penalty = "L0L2", nGamma = 1L, gammaMax = param_value)
  } else {
    lrn("regr.l0learn", lambdaGrid = list(param_value))
  }
  curve_learner$id <- learner_id
  curve_learner$predict_sets <- c("train", "test")
  curve_learner
}
curve_learners <- Map(
  make_curve_learner, grid_dt$param_name, grid_dt$param_value,
  grid_dt$learner_id)
set_measures <- list(
  msr("regr.mse", predict_sets = "train", id = "subtrain"),
  msr("regr.mse", predict_sets = "test", id = "validation"))
set.seed(seed_value)
curve_result <- benchmark(
  benchmark_grid(task_list, curve_learners, inner_cv))
curve_scores <- curve_result$score(set_measures)
curve_long <- melt(
  curve_scores[, .(task_id, learner_id, iteration, subtrain, validation)],
  measure.vars = names(set_colors), variable.name = "set",
  value.name = "mse")
curve_dt <- grid_dt[curve_long, on = "learner_id"]
curve_mean <- curve_dt[
  , .(mean_mse = mean(mse)),
  by = .(task_id, hyperparameter, param_value, set)]
best_dt <- curve_mean[
  set == "validation", .SD[which.min(mean_mse)],
  by = .(task_id, hyperparameter)]
curve_plot <- ggplot(curve_mean, aes(param_value, mean_mse, color = set)) +
  geom_line() +
  geom_point() +
  geom_point(data = best_dt, shape = 1, size = 4) +
  facet_grid(task_id ~ hyperparameter, scales = "free") +
  scale_x_log10() +
  scale_y_log10() +
  scale_color_manual(values = set_colors) +
  labs(
    x = "hyperparameter value (log scale, larger = more regularization)",
    y = sprintf("mean MSE over %d folds (log scale)", inner_folds))
ggsave(
  file.path(plot_dir, "regularization.png"), curve_plot,
  width = 8, height = 5, dpi = 150)

print(test_err_dt[, .(mean_mse = mean(test_mse)), by = .(task_id, algorithm)])
print(best_dt)
