## =============================================================================
## INCREMENTAL CALIBRATION GAINS FROM PREDICTION-BASED PRIORS BEYOND
## POPULATION PRIORS IN SMALL-SAMPLE ITEM PRETESTING
## Complete analysis in one script: XES3G5M preparation and sample definition,
## simulation study, empirical study, tables and figures.
##
## Research questions
##   RQ1  How much do prediction-based priors and the population prior improve
##        small-sample item calibration, by pretest size?
##   RQ2  How much does a complete feature-based prior add to a population
##        prior built from the calibrated bank alone (feature contribution)?
##   RQ3  How does the feature contribution depend on item-bank size, the form
##        of the feature-parameter relation, the number of irrelevant features,
##        signal strength, residual heteroscedasticity and feature coarseness?
##   RQ4  How do predictors compare (lasso, lasso with pairwise interactions,
##        random forest, gradient boosting, neural network on all features,
##        dual-network feature selection), and what do feature selection and
##        item-specific uncertainty contribute?
##   RQ5  How do prior families compare (conformal normal, Student-t, empirical
##        Bayes), and how much does the discrimination component contribute?
##
## Primary estimand
##   Feature contribution for difficulty at the smallest pretest size with the
##   conformal normal prior: % RMSE reduction of a feature-based prior minus
##   that of the population prior, both relative to the weak-prior baseline and
##   paired by replication. It is a benchmark-relative performance contrast of
##   the complete feature-based prior (locations and widths), not a causal
##   separation of mechanisms. All other analyses are supporting.
##
## Steps (run the whole file)
##   1. XES3G5M preparation: first-attempt responses; pre-administration item
##      features (format, question and solution text, concept hierarchy, text
##      embeddings); English labels. Skipped when data/xes3g5m/ already holds
##      the prepared files; the sample definition is skipped when all candidate
##      samples required by the protocol exist.
##   2. Sample definition (pre-specified protocol): dimensionality within item
##      formats; association of the fill-in second factor with response date,
##      number of blanks, curriculum branch and difficulty; restricted samples
##      for every non-difficulty source above threshold; decision rules for the
##      primary sample with a fallback to the full fill-in bank, for which the
##      2PL is a working unidimensional approximation; all other candidate
##      samples are sensitivity samples.
##   3. Simulation study (ADEMP), partial factorial design: pilot of the
##      reference condition sets the number of replications from Monte Carlo
##      SEs; item-bank size (200, 500, 1,000, 3,000) x relation (nonlinear,
##      linear) at 60 features; number of candidate features (20, 60, 200 at
##      3,000 items; 60, 200 at 500 items); heteroscedastic residuals, weak
##      signal and coarsened features varied from the reference condition;
##      training-size control at the reference bank (training sets of the size
##      available in the 200-, 500- and 1,000-item banks, with examinee records
##      and reference calibration of the 3,000-item bank).
##   4. Empirical study: primary sample (full grid), sensitivity samples, and a
##      training-bank-size curve on the primary sample (25%, 50%, 100% of
##      training items).
##   5. Tables (Excel + Markdown) and figures (PNG).
##
## Methods
##   * 2PL. Reference calibration by marginal ML (anchor items); other items and
##     all pretest calibrations by marginal fixed-item-parameter MAP (abilities
##     integrated over their posterior on a 41-point grid). A pretest item is a
##     held-out item with reference parameters; its own term is removed from its
##     respondents' ability posteriors before it is calibrated.
##   * Weak-prior baseline: b ~ N(0, 3^2), log a ~ N(0, 1) (regularized MAP, not
##     maximum likelihood). Sensitivity baseline: log a ~ N(0, 2^2).
##   * Predictors of b and log a: population prior (training-item mean and SD,
##     no features), lasso, lasso with pairwise interactions, random forest
##     (tuned by out-of-bag error), gradient boosting (tree depth and number of
##     rounds by 5-fold cross-validation with early stopping), neural network
##     on all features, and dual-network feature selection (heteroscedastic
##     operator; selector with a calibrated decision score or an accuracy
##     score). Ablations: dual-network with one shared SD; random feature subset.
##   * Prior widths: split-conformal recalibration (identical for all
##     predictors); the conformal half-width is mapped to a normal SD by
##     matching the 90% interval. Prior families: conformal normal,
##     difficulty-only, Student-t (df = 4, same location and scale),
##     empirical-Bayes normal and Student-t (scale factor estimated per batch).
##   * Evaluation: 5-fold item cross-fitting (test 20%; of the remaining items
##     70% training, 15% validation, 15% conformal calibration); pretest
##     simulation with shared subsamples (common random numbers); feature
##     contribution paired by replication; harm rate and magnitude; interval
##     and log scores; convergence, boundary and Hessian diagnostics of every
##     calibration; Monte Carlo SEs (simulation) and partition-variability
##     intervals (XES3G5M).
##
## Folder layout (PROJECT_DIR)
##   XES3G5M/                       downloaded dataset (any depth; .csv or .xlsx)
##   data/xes3g5m/                  prepared data, diagnostics, sample decision, samples/<name>/
##   results/simulation/<condition>/, results/empirical/<sample>/
##   results/tables/, results/figures/, results/run_log.txt, results/run_status.csv
##   results_quick_test/            same layout, written when QUICK_TEST is TRUE
##
## Requirements (install once)
##   install.packages(c("torch", "mirt", "data.table", "ggplot2", "glmnet", "ranger", "xgboost",
##                      "jsonlite", "readxl", "openxlsx", "scales"))
##   torch::install_torch()
## =============================================================================

suppressPackageStartupMessages({
  library(torch); library(mirt); library(data.table); library(ggplot2); library(parallel); library(scales)
})

## =============================================================================
## 0. SETTINGS
## =============================================================================
PROJECT_DIR <- "C:/Users/jjung/OneDrive - College Board/Research/FEATUREPRIORS"
setwd(PROJECT_DIR)
XES_DIR  <- file.path(PROJECT_DIR, "XES3G5M")
DATA_DIR <- "data/xes3g5m"
QUICK_TEST <- FALSE     # TRUE: tiny run of the whole pipeline, written to results_quick_test/
ROOT_OUT <- if (QUICK_TEST) "results_quick_test" else "results"
DIR_SIM <- file.path(ROOT_OUT, "simulation"); DIR_EMP <- file.path(ROOT_OUT, "empirical")
DIR_TAB <- file.path(ROOT_OUT, "tables");     DIR_FIG <- file.path(ROOT_OUT, "figures")
for (dd in c(DATA_DIR, DIR_SIM, DIR_EMP, DIR_TAB, DIR_FIG)) dir.create(dd, showWarnings = FALSE, recursive = TRUE)

RUN_PREP       <- TRUE      # preparation + sample definition (skipped if outputs exist, unless FORCE_PREP)
FORCE_PREP     <- FALSE
RUN_SIMULATION <- TRUE
RUN_EMPIRICAL  <- TRUE
ONLY_OUTPUTS   <- FALSE     # TRUE: only rebuild tables and figures from saved results
SKIP_COMPLETED <- TRUE      # a finished study (condition / sample) is not repeated (resume support)

## ---- replications ----
PILOT_REPS   <- 5
MIN_REPS     <- 10; MAX_REPS <- 30
MCSE_TARGET_R2  <- 0.01     # target MCSE for R2 and paired R2 differences
MCSE_TARGET_PCT <- 1.0      # target MCSE for % RMSE reduction and feature contribution
EMP_SEEDS_PRIMARY <- 1:5    # item partitions, primary sample
EMP_SEEDS_SENS    <- 1:3    # item partitions, sensitivity samples and training-size curve
EMP_TRAIN_FRACS   <- c(0.25, 0.50)   # training-size curve (1.00 = primary analysis)

## ---- simulation design ----
REF_CELL <- list(bank = 3000, relation = "nonlinear", n_feat = 60, signal = 1, hetero = FALSE,
                 feature_type = "continuous", resp_per_item = 1200)
CORE_BANKS <- c(200, 500, 1000, 3000); CORE_RELATIONS <- c("nonlinear", "linear")
NOISE_NFEAT <- c(20, 200)                           # at the reference bank
NOISE_SMALL_BANK <- list(bank = 500, n_feat = 200)  # crossed check at a small bank
EXTENSIONS <- list(heteroscedastic = list(hetero = TRUE), signal_weak = list(signal = 0.5),
                   coarse_features = list(feature_type = "mixed"))
## Training-size control at the reference bank: the training set is reduced to the
## share it has in a bank of this size (bank / reference bank), while examinee
## records, reference calibration, validation, calibration and test items stay
## those of the reference bank. Bank size also changes the number of items each
## examinee answers (15% of the bank), so this control separates the number of
## calibrated training items from the length of the examinee records.
SIM_TRAIN_CONTROL <- c(200, 500, 1000)
REF_PRETEST_SIZES   <- c(25, 50, 100, 200, 400)
OTHER_PRETEST_SIZES <- c(25, 100, 400)
EMP_PRETEST_SIZES   <- c(25, 50, 100)
SIM_PERSONS <- 8000
LASSO_INT_MAX_P <- 160      # lasso with pairwise interactions only when #features <= this (memory)
GB_DEPTHS <- c(2, 4, 6)     # gradient boosting: candidate tree depths (selected by 5-fold CV)
GB_ETA <- 0.05; GB_MAX_ROUNDS <- 1000; GB_EARLY_STOP <- 50

## ---- sample-definition thresholds (pre-specified) ----
DIM_TOP_ITEMS   <- 150
ACCEPT_FCOR     <- 0.80     # restricted sample acceptable if 2-factor correlation >= this ...
ACCEPT_DBIC_PCT <- 0.5      # ... or BIC gain of the 2-factor model <= this (% of 1-factor BIC)
SOURCE_MIN_R2   <- 0.10     # a source is considered if it explains >= 10% of the variance of the second-factor loadings
MC_MIN_ITEMS    <- 800
EMP_MIN_RESP    <- 300

## ---- prior families ----
PRETEST_VARIANTS <- list(
  standard = list(family = "normal", target = "both",   eb = FALSE),
  b_only   = list(family = "normal", target = "b_only", eb = FALSE),
  robust_t = list(family = "t",      target = "both",   eb = FALSE),
  eb       = list(family = "normal", target = "both",   eb = TRUE),
  eb_t     = list(family = "t",      target = "both",   eb = TRUE)
)

## ---- base configuration ----
BASE_CONFIG <- list(
  n_cores = max(1, parallel::detectCores() - 1),
  use_simulated = TRUE,
  bank = 3000, relation = "nonlinear", n_feat = 60, signal = 1, hetero = FALSE,
  feature_type = "continuous", resp_per_item = 1200, noise_b = 0.4, noise_la = 0.25,
  csv_responses = NA_character_, csv_items = NA_character_,
  csv_max_levels = 50, min_feature_items = 10, min_responses = 300, min_person_resp = 20,
  core_items = 400, core_frac = 0.30, pretest_person_frac = 0.30, ref_mode = "anchor",
  cv_folds = 5, train_frac = 1,
  k_features = 10, score_type = "decision", w_loga = 0.5,
  hidden = "auto", dropout = 0.1, weight_decay = 1e-4,
  n_epochs = 120, min_epochs = 20, patience = 20, improve_tol = 0.01,
  masks_per_epoch = 32, operator_steps = 30, selector_steps = 50, local_search = 20,
  finetune_max_chunks = 30, finetune_patience = 5, fixed_mask_max_chunks = 60,
  alpha_conformal = 0.10, pretest_sizes = REF_PRETEST_SIZES, pretest_reps = 30,
  pretest_items = 200, n_prior_cap = 2000,
  out_dir = ROOT_OUT
)

## ---- condition grids ----
## variants: "all" = all prior families; "standard" = conformal normal; "none" = no pretest
cond_row <- function(name, method, score_type = NA_character_, w = NA_real_, k = NA_real_,
                     variants = "none", drop_one = FALSE, main = FALSE, shared_sd = FALSE)
  data.table(name = name, method = method, score_type = score_type, w_loga = w, k = k,
             variants = variants, drop_one = drop_one, main = main, shared_sd = shared_sd)
## core grid (every condition): population prior, lasso, lasso with interactions,
## random forest, gradient boosting, network on all features, dual-network
## (+ shared-SD ablation)
## full grid (reference condition, primary sample): all prior families for the
## six main predictors, plus dual-network accuracy score, discrimination weights,
## subset sizes and the random-subset ablation
make_grid <- function(full, k_main = 10, k_sweep = integer(0)) {
  v <- if (full) "all" else "standard"
  g <- rbindlist(list(
    cond_row("population_prior", "mean_only", variants = v),
    cond_row("lasso", "lasso", variants = v),
    cond_row("lasso_interactions", "lasso_int", variants = v),
    cond_row("random_forest", "rf", variants = v),
    cond_row("gradient_boosting", "gbm", variants = v),
    cond_row("nn_all_features", "nn_all", variants = "standard"),
    cond_row("dualnet_decision", "dualnet", "decision", 0.5, k_main, v, drop_one = full, main = TRUE, shared_sd = TRUE),
    cond_row("dualnet_shared_sd", "derived", variants = "standard")
  ))
  if (full) g <- rbind(g,
    cond_row("dualnet_accuracy", "dualnet", "accuracy", 0.5, k_main, "standard"),
    cond_row("dualnet_random_subset", "dualnet_random", k = k_main),
    cond_row("dualnet_decision_w0", "dualnet", "decision", 0, k_main),
    cond_row("dualnet_decision_w1", "dualnet", "decision", 1, k_main),
    rbindlist(lapply(k_sweep, function(k) cond_row(sprintf("dualnet_decision_k%d", k), "dualnet", "decision", 0.5, k))))
  g
}
SIM_GRID_FULL <- make_grid(TRUE, 10, c(4, 6, 8))
SIM_GRID_CORE <- make_grid(FALSE, 10)
EMP_GRID_FULL <- make_grid(TRUE, 10, c(5, 20, 30))
EMP_GRID_SENS <- make_grid(FALSE, 10)
EMP_GRID_CURVE <- make_grid(FALSE, 10)[name %in% c("population_prior", "lasso", "random_forest", "gradient_boosting",
                                                    "dualnet_decision", "dualnet_shared_sd")]

if (QUICK_TEST) {
  PILOT_REPS <- 2; MIN_REPS <- 2; MAX_REPS <- 2; EMP_SEEDS_PRIMARY <- 1; EMP_SEEDS_SENS <- 1; EMP_TRAIN_FRACS <- 0.5
  CORE_BANKS <- c(500); NOISE_NFEAT <- c(20); EXTENSIONS <- EXTENSIONS["heteroscedastic"]; SIM_TRAIN_CONTROL <- c(500)
  REF_CELL$bank <- 1000; SIM_PERSONS <- 3000
  BASE_CONFIG <- modifyList(BASE_CONFIG, list(n_epochs = 25, min_epochs = 10, patience = 8, pretest_reps = 10,
                                              pretest_items = 40, cv_folds = 3))
}

for (pk in c("glmnet", "ranger", "xgboost", "jsonlite", "openxlsx"))
  if (!requireNamespace(pk, quietly = TRUE)) stop("Please install.packages('", pk, "')")
while (sink.number() > 0) sink()
suppressWarnings(closeAllConnections())
RUN_LOG <- file(file.path(ROOT_OUT, "run_log.txt"), open = "at")
sink(RUN_LOG, split = TRUE)
cat(sprintf("\n==== Run started %s ====\n", format(Sys.time())))
STATUS <- data.table(step = character(), status = character(), detail = character())
note_status <- function(step, status, detail = "")
  STATUS <<- rbind(STATUS, data.table(step = step, status = status, detail = detail))
CONFIG  <- BASE_CONFIG
N_CORES <- BASE_CONFIG$n_cores
torch_set_num_threads(N_CORES)
TRUE_FEATURES <- paste0("f", 1:6)
cat(sprintf("Using %d cores.\n", N_CORES))

## ---- progress reporting: elapsed time, % complete, remaining time, ETA ----
## Progress plan: every study with its number of replications and a relative
## cost per replication (training tasks x bank size + pretest fits). Remaining
## time = (time used per unit of cost in this session) x (remaining cost), so the
## estimate improves as the run proceeds. Studies completed earlier count as done.
t_all <- Sys.time()
fmt_dur <- function(sec) {
  if (!is.finite(sec)) return("--"); sec <- max(0, sec)
  h <- floor(sec / 3600); m <- floor((sec %% 3600) / 60); x <- round(sec %% 60)
  if (h >= 24) sprintf("%dd %02dh %02dm", h %/% 24, h %% 24, m) else if (h > 0) sprintf("%dh %02dm", h, m)
  else if (m > 0) sprintf("%dm %02ds", m, x) else sprintf("%ds", x)
}
stamp <- function(...) cat(sprintf("[%s | elapsed %s] %s\n", format(Sys.time(), "%H:%M:%S"),
                                   fmt_dur(as.numeric(difftime(Sys.time(), t_all, units = "secs"))), sprintf(...)))
PROG <- new.env()
PROG$plan <- data.table(study = character(), n_reps = integer(), w_rep = numeric(), done_reps = integer())
PROG$done_session <- 0; PROG$t_session <- Sys.time()
variant_runs <- function(v) sum(vapply(v, function(x) switch(x, all = 5, core = 2, standard = 1, 0), numeric(1)))
study_weight <- function(grid, items, folds, sizes, pre_reps, pre_items) {
  n_train <- sum(grid$method != "derived") + sum(grid$drop_one)
  n_train * folds * max(items, 200) / 1000 + 3 * items / 1000 +
    5e-5 * variant_runs(grid$variants) * length(sizes) * pre_reps * min(pre_items, 0.4 * items)
}
progress_add <- function(st, reps, w) {
  PROG$plan <- rbind(PROG$plan[study != st], data.table(study = st, n_reps = as.integer(reps), w_rep = w, done_reps = 0L))
}
progress_set_reps <- function(studies, R) PROG$plan[study %in% studies & done_reps < R, n_reps := as.integer(R)]
progress_report <- function(label = "") {
  pl <- PROG$plan; if (!nrow(pl)) return(invisible())
  tot <- sum(pl$n_reps * pl$w_rep); done <- sum(pmin(pl$done_reps, pl$n_reps) * pl$w_rep); pct <- 100 * done / tot
  el <- as.numeric(difftime(Sys.time(), PROG$t_session, units = "secs"))
  rem <- if (PROG$done_session > 0) el / PROG$done_session * (tot - done) else NA_real_
  bar <- paste0(strrep("#", round(pct / 100 * 30)), strrep("-", 30 - round(pct / 100 * 30)))
  cat(sprintf("\n[%s] %5.1f%% | elapsed %s | remaining ~%s | ETA %s | studies %d/%d done | %s\n",
              bar, pct, fmt_dur(as.numeric(difftime(Sys.time(), t_all, units = "secs"))), fmt_dur(rem),
              if (is.finite(rem)) format(Sys.time() + rem, "%a %d %b %H:%M") else "--",
              sum(pl$done_reps >= pl$n_reps), nrow(pl), label))
}
progress_tick <- function(st, label = "") {
  i <- which(PROG$plan$study == st); if (!length(i)) return(invisible())
  PROG$plan[i, done_reps := done_reps + 1L]; PROG$done_session <- PROG$done_session + PROG$plan$w_rep[i]
  progress_report(label)
}
progress_finish <- function(st) PROG$plan[study == st, done_reps := n_reps]

## =============================================================================
## 1. XES3G5M PREPARATION
## =============================================================================
## Uses only the question-level sequence files (train_valid_sequences_quelevel,
## test_quelevel) and metadata/questions.json (+ optional text embeddings).
## KC-level files repeat a response once per concept and window files repeat
## interactions as history, so they are not used.
xes_find <- function(pattern) {
  f <- list.files(XES_DIR, pattern = pattern, recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
  if (length(f)) f[1] else NULL
}
read_table_any <- function(path) {
  if (grepl("\\.xlsx$", path, ignore.case = TRUE)) {
    if (!requireNamespace("readxl", quietly = TRUE)) stop("install.packages('readxl')")
    as.data.table(readxl::read_excel(path, col_types = "text"))
  } else fread(path, colClasses = "character")
}
## English labels for concept-hierarchy segments (Chinese elementary-mathematics curriculum terms)
TRANSLATE <- c(
  "拓展思维" = "Extended thinking (enrichment)", "知识点" = "Knowledge points", "课内题型" = "In-class question types",
  "课内知识点" = "In-class knowledge points", "能力" = "Abilities", "七大能力" = "Seven core abilities",
  "应用题模块" = "Word problems module", "计算模块" = "Computation module", "计数模块" = "Counting module",
  "组合模块" = "Combinatorics module", "几何模块" = "Geometry module", "数论模块" = "Number theory module",
  "行程模块" = "Distance-rate-time module", "综合与实践" = "Synthesis and practice", "数与运算" = "Numbers and operations",
  "应用题" = "Word problems", "空间与图形" = "Space and shapes", "运算求解" = "Computation and solving",
  "数的运算" = "Operations with numbers", "测量" = "Measurement", "图形认知" = "Shape recognition",
  "式与方程" = "Expressions and equations", "数的认识" = "Understanding numbers",
  "数据收集和整理" = "Data collection and organization", "常见的量" = "Common quantities",
  "数学广角" = "Mathematical thinking", "图形的认识" = "Understanding shapes",
  "直线型" = "Rectilinear figures", "整数" = "Whole numbers", "和差倍问题" = "Sum-difference-multiple problems",
  "枚举法综合" = "Enumeration methods", "数字谜" = "Number puzzles (cryptarithms)", "周期问题" = "Periodic patterns",
  "数列与数表" = "Sequences and number tables", "几何计数" = "Geometric counting",
  "直线型行程问题" = "Straight-line travel problems", "年龄问题" = "Age problems",
  "盈亏问题" = "Surplus-and-shortage problems", "还原问题" = "Working-backward problems",
  "加乘原理" = "Addition and multiplication principles", "容斥原理" = "Inclusion-exclusion principle",
  "图论问题" = "Graph theory problems", "鸡兔同笼问题" = "Chickens-and-rabbits problems",
  "方阵问题" = "Square-array problems", "标数法" = "Path counting by labeling", "平均数问题" = "Average problems",
  "间隔问题" = "Interval (spacing) problems", "逻辑推理" = "Logical reasoning", "操作与策略" = "Operations and strategy",
  "归一归总问题" = "Unit-rate and total problems", "奇数与偶数" = "Odd and even numbers", "智巧趣题" = "Clever puzzles",
  "幻方" = "Magic squares", "页码问题" = "Page-number problems", "余数问题" = "Remainder problems",
  "小数" = "Decimals", "数学游戏" = "Math games", "方程基础" = "Equation basics", "抽屉原理" = "Pigeonhole principle",
  "分数" = "Fractions", "整除" = "Divisibility", "几何图形" = "Geometric figures"
)
translate_label <- function(lbl) vapply(strsplit(lbl, " / ", fixed = TRUE), function(p)
  paste(ifelse(p %in% names(TRANSLATE), TRANSLATE[p], p), collapse = " / "), "")

prepare_xes <- function() {
  log_lines <- character(0)
  logit <- function(...) { msg <- sprintf(...); cat(msg, "\n"); log_lines <<- c(log_lines, msg) }
  f_train <- xes_find("^train_valid_sequences_quelevel\\.(csv|xlsx)$")
  f_test  <- xes_find("^test_quelevel\\.(csv|xlsx)$")
  f_q     <- xes_find("^questions\\.json$")
  if (is.null(f_train) || is.null(f_test) || is.null(f_q))
    stop("XES3G5M files not found under ", XES_DIR, " (need train_valid_sequences_quelevel, test_quelevel, questions.json)")

  ## ---- responses: first attempt per student and question ----
  explode <- function(dt, source) {
    dt <- dt[, .(uid, questions, responses, timestamps)][, row_id := .I]
    long <- dt[, .(q = as.integer(strsplit(questions, ",", fixed = TRUE)[[1]]),
                   r = as.integer(strsplit(responses, ",", fixed = TRUE)[[1]]),
                   t = as.numeric(strsplit(timestamps, ",", fixed = TRUE)[[1]])), by = .(row_id, uid)]
    long[, pos := seq_len(.N), by = row_id]
    long[q >= 0 & r %in% c(0L, 1L)][, source := source]
  }
  long <- rbind(explode(read_table_any(f_train), "train"), explode(read_table_any(f_test), "test"))
  stamp("Preparation: sequences read and expanded")
  logit("Interactions after removing padding: %s", format(nrow(long), big.mark = ","))
  long <- unique(long, by = c("uid", "q", "t", "r"))
  setorder(long, uid, t, source, row_id, pos)
  n_all <- nrow(long)
  first <- long[!duplicated(long, by = c("uid", "q"))]
  logit("Repeated attempts removed: %s of %s (%.1f%%)", format(n_all - nrow(first), big.mark = ","),
        format(n_all, big.mark = ","), 100 * (n_all - nrow(first)) / n_all)
  t0 <- min(first$t)
  resp <- first[, .(person_id = paste0("s", uid), item_id = q, correct = r, day = floor((t - t0) / 86400000))]
  rm(long, first); invisible(gc())

  ## ---- item features (pre-administration only) ----
  stamp("Preparation: first attempts identified; building item features")
  qs <- jsonlite::fromJSON(f_q, simplifyVector = FALSE)
  cnt <- function(x, pat) if (is.null(x) || !nzchar(x)) 0L else lengths(regmatches(x, gregexpr(pat, x, perl = TRUE)))
  nums_of <- function(x) if (is.null(x) || !nzchar(x)) numeric(0) else
    suppressWarnings(as.numeric(regmatches(x, gregexpr("[0-9]+(\\.[0-9]+)?", x, perl = TRUE))[[1]]))
  OPS <- "\\\\times|\\\\div|×|÷|\\+|(?<![a-zA-Z])-(?![a-zA-Z])|="
  feat <- rbindlist(lapply(names(qs), function(id) {
    x <- qs[[id]]
    content <- if (is.null(x$content)) "" else x$content
    analysis <- if (is.null(x$analysis)) "" else x$analysis
    routes <- unlist(x$kc_routes); if (is.null(routes)) routes <- character(0)
    parts <- if (length(routes)) trimws(strsplit(routes[1], "----", fixed = TRUE)[[1]]) else character(0)
    ans <- unlist(x$answer); ans_num <- suppressWarnings(as.numeric(if (length(ans)) gsub("\\$", "", ans[1]) else ""))
    nums <- nums_of(content); n_opt <- if (is.null(x$options)) 0L else length(x$options)
    type_lab <- if (is.null(x$type)) "" else x$type
    data.table(item_id = as.integer(id),
      item_type_mc = as.integer(grepl("单选|多选|选择", type_lab) | n_opt > 0), n_options = n_opt,
      n_answers = length(ans), answer_numeric = as.integer(is.finite(ans_num)),
      answer_log_magnitude = ifelse(is.finite(ans_num), log10(abs(ans_num) + 1), 0),
      content_chars = nchar(gsub("\\s+", "", content)), content_numbers = length(nums),
      content_max_log_number = if (length(nums)) log10(max(nums) + 1) else 0,
      content_digits = cnt(content, "[0-9]"), content_math_blocks = cnt(content, "\\$\\$") / 2,
      content_operators = cnt(content, OPS), content_images = cnt(content, "question_[0-9]+-image_[0-9]+"),
      content_subquestions = max(1L, cnt(content, "[（(][1-9][）)]")),
      analysis_chars = nchar(gsub("\\s+", "", analysis)), analysis_equals = cnt(analysis, "="),
      analysis_operators = cnt(analysis, OPS), analysis_steps = cnt(analysis, "第.步") + cnt(analysis, "[；;。．]"),
      analysis_images = cnt(analysis, "analysis_[0-9]+-image_[0-9]+"),
      kc_n_routes = length(routes),
      kc_depth = if (length(routes)) max(lengths(strsplit(routes, "----", fixed = TRUE))) else 0L,
      lvl1 = if (length(parts) >= 1) parts[1] else NA_character_,
      lvl2 = if (length(parts) >= 2) paste(parts[1:2], collapse = " / ") else NA_character_,
      lvl3 = if (length(parts) >= 3) paste(parts[1:3], collapse = " / ") else NA_character_,
      lvl1_all = paste(unique(vapply(strsplit(routes, "----", fixed = TRUE), `[`, "", 1)), collapse = "|"))
  }))
  dict <- list()
  code_cat <- function(v, prefix, top) {
    tab <- sort(table(v[!is.na(v)]), decreasing = TRUE)
    keep <- head(names(tab)[tab >= 10], top)
    codes <- setNames(sprintf("%s_%03d", prefix, seq_along(keep)), keep)
    dict[[prefix]] <<- data.table(variable = prefix, code = codes, label = keep, n_items = as.integer(tab[keep]))
    out <- unname(codes[v]); out[is.na(out)] <- paste0(prefix, "_other"); out
  }
  feat[, kc_level1 := code_cat(lvl1, "L1", 50)]
  feat[, kc_level2 := code_cat(lvl2, "L2", 45)]
  feat[, kc_level3 := code_cat(lvl3, "L3", 40)]
  for (j in seq_len(nrow(dict$L1)))
    feat[, (sprintf("kc_any_L1_%03d", j)) := as.integer(grepl(dict$L1$label[j], lvl1_all, fixed = TRUE))]
  stamp("Preparation: text and concept features done; reading embeddings")
  for (em in list(c("qid2content_emb.json", "emb_question"), c("qid2analysis_emb.json", "emb_analysis"))) {
    f <- xes_find(paste0("^", em[1], "$"))
    if (is.null(f)) { logit("Embedding file %s not found -- skipped", em[1]); next }
    e <- jsonlite::fromJSON(f, simplifyVector = TRUE)
    M <- do.call(rbind, lapply(e, as.numeric)); pc <- prcomp(M, center = TRUE, rank. = 20)
    logit("%s: %d x %d -> 20 PCs (%.0f%% of variance)", em[1], nrow(M), ncol(M), 100 * summary(pc)$importance[3, 20])
    pcs <- data.table(item_id = as.integer(names(e)), pc$x); setnames(pcs, -1, sprintf("%s_pc%02d", em[2], 1:20))
    feat <- merge(feat, pcs, by = "item_id", all.x = TRUE)
  }
  dict <- rbindlist(dict)[, label_en := translate_label(label)]
  item_meta <- feat[, .(item_id, item_type_mc, n_answers, kc_level1, lvl1)]
  feat[, c("lvl1", "lvl2", "lvl3", "lvl1_all") := NULL]
  num_cols <- names(feat)[sapply(feat, is.numeric) & names(feat) != "item_id"]
  for (cc in num_cols) { v <- feat[[cc]]; v[!is.finite(v)] <- mean(v[is.finite(v)]); set(feat, j = cc, value = v) }
  logit("Questions with metadata: %s; questions with first-attempt responses: %s; in both: %s",
        format(nrow(feat), big.mark = ","), format(uniqueN(resp$item_id), big.mark = ","),
        format(length(intersect(feat$item_id, unique(resp$item_id))), big.mark = ","))
  resp <- resp[item_id %in% feat$item_id]; feat <- feat[item_id %in% unique(resp$item_id)]
  isum <- resp[, .(n_responses = .N, p_correct = mean(correct), mean_day = mean(day)), by = item_id]
  item_meta <- merge(item_meta, isum, by = "item_id")

  fwrite(resp, file.path(DATA_DIR, "responses_all.csv"))
  fwrite(feat, file.path(DATA_DIR, "item_features_all.csv"))
  fwrite(item_meta, file.path(DATA_DIR, "item_meta.csv"), bom = TRUE)
  fwrite(dict, file.path(DATA_DIR, "feature_dictionary.csv"), bom = TRUE)
  logit("Students: %s  Items: %s  First-attempt responses: %s", format(uniqueN(resp$person_id), big.mark = ","),
        format(nrow(isum), big.mark = ","), format(nrow(resp), big.mark = ","))
  logit("Responses per item: median %.0f, mean %.0f; items >= 300: %d; >= 1000: %d", median(isum$n_responses),
        mean(isum$n_responses), sum(isum$n_responses >= 300), sum(isum$n_responses >= 1000))
  logit("Item features: %d; multiple choice %d, fill-in %d", ncol(feat) - 1, sum(feat$item_type_mc == 1), sum(feat$item_type_mc == 0))
  writeLines(log_lines, file.path(DATA_DIR, "preparation_log.txt"))
  invisible(TRUE)
}

## =============================================================================
## 2. SAMPLE DEFINITION (pre-specified protocol)
## =============================================================================
## (1) 1- vs 2-factor 2PL within each format on the most answered items.
## (2) Describe the fill-in second factor: share of variance of its
##     loadings explained by mean response date, multiple blanks, enrichment
##     branch and proportion correct.
## (3) For every non-difficulty source explaining >= SOURCE_MIN_R2, build the
##     restricted fill-in sample (time: first half of the observation period;
##     blanks: single-answer items; branch: enrichment items) and check its
##     dimensionality. An association with proportion correct points to item
##     difficulty as a contributor to the second factor; no restriction is
##     defined for it, and substantive multidimensionality is not ruled out.
## (4) Primary sample: the acceptable restricted sample (2-factor correlation
##     >= ACCEPT_FCOR or BIC gain <= ACCEPT_DBIC_PCT) with the highest factor
##     correlation; otherwise the multiple-choice items if >= MC_MIN_ITEMS have
##     >= EMP_MIN_RESP responses; otherwise (fallback) the full fill-in bank,
##     for which the 2PL is a working unidimensional approximation.
## (5) All other candidate samples are sensitivity samples.
dim_check <- function(resp_sub, label) {
  ok_items <- resp_sub[, .(n = .N, p = mean(correct)), by = item_id][p > .02 & p < .98][order(-n)]
  top <- head(ok_items$item_id, DIM_TOP_ITEMS)
  w <- dcast(resp_sub[item_id %in% top], person_id ~ item_id, value.var = "correct")
  m <- as.matrix(w[, -1]); m <- m[rowSums(!is.na(m)) >= 20, , drop = FALSE]
  m <- m[, colSums(!is.na(m)) >= 200, drop = FALSE]
  f1 <- mirt(as.data.frame(m), 1, itemtype = "2PL", verbose = FALSE, technical = list(NCYCLES = 3000))
  f2 <- mirt(as.data.frame(m), 2, itemtype = "2PL", verbose = FALSE, technical = list(NCYCLES = 3000))
  s2 <- summary(f2, rotate = "oblimin", verbose = FALSE)
  L <- s2$rotF; sec <- which.min(colSums(L^2))
  b1 <- extract.mirt(f1, "BIC"); b2 <- extract.mirt(f2, "BIC")
  list(table = data.table(sample = label, students = nrow(m), items = ncol(m), BIC_1f = b1, BIC_2f = b2,
                          dBIC_pct = 100 * (b1 - b2) / b1, factor_cor = abs(s2$fcor[1, 2]),
                          converged = extract.mirt(f2, "converged")),
       loadings = data.table(item_id = as.integer(colnames(m)), secondary = L[, sec], primary = L[, -sec]))
}
write_sample <- function(name, resp_sub, items) {
  d <- file.path(DATA_DIR, "samples", name); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  feat <- fread(file.path(DATA_DIR, "item_features_all.csv"))
  r <- resp_sub[item_id %in% items, .(person_id, item_id, correct)]
  fwrite(r, file.path(d, "responses.csv")); fwrite(feat[item_id %in% unique(r$item_id)], file.path(d, "item_features.csv"))
  data.table(sample = name, items = uniqueN(r$item_id), responses = nrow(r), dir = d)
}
define_samples <- function() {
  resp <- fread(file.path(DATA_DIR, "responses_all.csv"))
  meta <- fread(file.path(DATA_DIR, "item_meta.csv"), encoding = "UTF-8")
  dict <- fread(file.path(DATA_DIR, "feature_dictionary.csv"), encoding = "UTF-8")
  fill_ids <- meta[item_type_mc == 0, item_id]; mc_ids <- meta[item_type_mc == 1, item_id]
  stamp("Sample definition: dimensionality check (fill-in items)")
  d_fill <- dim_check(resp[item_id %in% fill_ids], "fill-in (all)")
  stamp("Sample definition: dimensionality check (multiple-choice items)")
  d_mc <- dim_check(resp[item_id %in% mc_ids], "multiple choice (all)")
  dims <- rbind(d_fill$table, d_mc$table)
  enrich_code <- dict[variable == "L1" & label == "拓展思维", code]
  ld <- merge(d_fill$loadings, meta, by = "item_id")
  ld[, `:=`(multi_blank = as.integer(n_answers > 1), enrichment = as.integer(kc_level1 %in% enrich_code))]
  r2_of <- function(v) if (sd(v) > 0) cor(ld$secondary, v)^2 else 0
  src <- data.table(source = c("time", "blanks", "branch", "difficulty"),
                    variable = c("mean response date", "multiple blanks", "enrichment branch", "proportion correct"),
                    R2 = c(r2_of(ld$mean_day), r2_of(ld$multi_blank), r2_of(ld$enrichment), r2_of(ld$p_correct)))
  fwrite(ld, file.path(DATA_DIR, "secondary_loadings.csv")); fwrite(src, file.path(DATA_DIR, "source_diagnostics.csv"))
  ok_items <- function(r) r[, .(n = .N, p = mean(correct)), by = item_id][n >= EMP_MIN_RESP & p > .02 & p < .98, item_id]
  samples <- list()
  samples[["fillin_full"]] <- write_sample("fillin_full", resp, intersect(fill_ids, ok_items(resp[item_id %in% fill_ids])))
  samples[["mc"]] <- write_sample("mc", resp, intersect(mc_ids, ok_items(resp[item_id %in% mc_ids])))
  restr <- list()
  for (sc in src[source != "difficulty" & R2 >= SOURCE_MIN_R2, source]) {
    r_r <- switch(sc,
      time   = resp[item_id %in% fill_ids & day <= median(resp[item_id %in% fill_ids, day])],
      blanks = resp[item_id %in% meta[item_type_mc == 0 & n_answers == 1, item_id]],
      branch = resp[item_id %in% meta[item_type_mc == 0 & kc_level1 %in% enrich_code, item_id]])
    nm <- paste0("fillin_", sc)
    stamp("Sample definition: dimensionality check of the restricted sample (%s)", sc)
    d_r <- dim_check(r_r, paste0("fill-in restricted (", sc, ")"))
    dims <- rbind(dims, d_r$table)
    restr[[nm]] <- d_r$table[, .(sample = nm, factor_cor, dBIC_pct,
                                 acceptable = isTRUE(factor_cor >= ACCEPT_FCOR) || isTRUE(dBIC_pct <= ACCEPT_DBIC_PCT))]
    samples[[nm]] <- write_sample(nm, r_r, ok_items(r_r))
  }
  restr <- rbindlist(restr)
  top <- src[which.max(R2)]
  n_mc_ok <- samples[["mc"]]$items
  if (nrow(restr) && any(restr$acceptable)) {
    primary <- restr[acceptable == TRUE][which.max(factor_cor), sample]
    reason <- sprintf("restricted sample %s meets the unidimensionality criterion", primary)
  } else if (n_mc_ok >= MC_MIN_ITEMS) {
    primary <- "mc"; reason <- sprintf("no acceptable restricted fill-in sample; %d multiple-choice items with >= %d responses", n_mc_ok, EMP_MIN_RESP)
  } else {
    primary <- "fillin_full"
    reason <- if (top$source == "difficulty")
      sprintf("fallback rule: second factor most associated with difficulty (R2 = %.2f); no acceptable restricted sample; %d multiple-choice items with >= %d responses (< %d); full fill-in bank used as a working unidimensional approximation",
              top$R2, n_mc_ok, EMP_MIN_RESP, MC_MIN_ITEMS)
      else sprintf("fallback rule: no acceptable restricted sample; %d multiple-choice items with >= %d responses (< %d); full fill-in bank used as a working unidimensional approximation", n_mc_ok, EMP_MIN_RESP, MC_MIN_ITEMS)
  }
  dec <- rbindlist(samples)[, role := fifelse(sample == primary, "primary", "sensitivity")][, reason := fifelse(role == "primary", reason, "")]
  fwrite(dims, file.path(DATA_DIR, "dimensionality_checks.csv")); fwrite(dec, file.path(DATA_DIR, "sample_decision.csv"))
  cat("\nDimensionality checks:\n"); print(dims)
  cat("\nSecond-factor source diagnostics (fill-in):\n"); print(src)
  cat("\nSample decision:\n"); print(dec)
  invisible(dec)
}

## =============================================================================
## 3. SIMULATION: DATA-GENERATING MECHANISM
## =============================================================================
## Latent item features Z ~ N(0, I_p); six generate the parameters (difficulty:
## Z1-Z4; log discrimination: Z2, Z5, Z6).
##   nonlinear: b     = s (0.6 Z1 - 0.5 Z2 + 0.4 Z1 Z3 + 0.3 tanh Z4) + e_b    (Z3: no main effect)
##              log a = s (0.3 Z5 - 0.25 Z2 + 0.2 1[Z6 > 0])            + e_a
##   linear:    b     = s (0.6 Z1 - 0.5 Z2 + 0.4 Z3 + 0.3 Z4)           + e_b
##              log a = s (0.3 Z5 - 0.25 Z2 + 0.2 Z6)                    + e_a
## e_b ~ N(0, 0.4^2), or heteroscedastic SD 0.2 / 0.6 by the sign of Z7 (Z7 does not
## affect the conditional mean but is informative for item-level uncertainty);
## e_a ~ N(0, 0.25^2). Difficulty is clipped to [-2.5, 2.5]; the R2 ceiling is the
## share of the variance of the clipped parameter explained by the systematic part.
## Observed features X = Z ("continuous") or coarsened ("mixed": odd features
## binary, split at zero; even features in quartile codes 1-4 used as numeric),
## mimicking classification codes.
## Response design: theta ~ N(0, 1) for SIM_PERSONS examinees; each examinee
## answers a simple random sample of round(resp_per_item / SIM_PERSONS * bank)
## items (15% of the bank; missing completely at random), so each item receives
## about resp_per_item responses and the length of an examinee's record grows
## with the bank (30 items at 200 items, 450 at 3,000).
simulate_data <- function(cfg) {
  n <- cfg$bank; p <- cfg$n_feat; s <- cfg$signal
  Z <- matrix(rnorm(n * p), n, p)
  if (identical(cfg$relation, "nonlinear")) {
    sig_b  <- s * (0.6 * Z[, 1] - 0.5 * Z[, 2] + 0.4 * Z[, 1] * Z[, 3] + 0.3 * tanh(Z[, 4]))
    sig_la <- s * (0.3 * Z[, 5] - 0.25 * Z[, 2] + 0.2 * (Z[, 6] > 0))
  } else {
    sig_b  <- s * (0.6 * Z[, 1] - 0.5 * Z[, 2] + 0.4 * Z[, 3] + 0.3 * Z[, 4])
    sig_la <- s * (0.3 * Z[, 5] - 0.25 * Z[, 2] + 0.2 * Z[, 6])
  }
  sd_b <- if (isTRUE(cfg$hetero)) ifelse(Z[, 7] > 0, 0.6, 0.2) else cfg$noise_b
  b  <- pmin(pmax(sig_b + rnorm(n, 0, sd_b), -2.5), 2.5)
  la <- sig_la + rnorm(n, 0, cfg$noise_la)
  X <- Z
  if (identical(cfg$feature_type, "mixed")) for (j in seq_len(p))
    X[, j] <- if (j %% 2 == 1) as.numeric(Z[, j] > 0) else as.numeric(cut(Z[, j], c(-Inf, qnorm(c(.25, .5, .75)), Inf)))
  colnames(X) <- paste0("f", seq_len(p))
  n_persons <- SIM_PERSONS
  frac <- min(1, cfg$resp_per_item / n_persons)
  n_each <- max(5, round(frac * n))
  theta <- rnorm(n_persons); a <- exp(la)
  resp <- rbindlist(lapply(seq_len(n_persons), function(pp) {
    its <- sample.int(n, n_each)
    data.table(UserId = pp, QuestionId = its, IsCorrect = rbinom(n_each, 1, plogis(a[its] * (theta[pp] - b[its]))))
  }))
  list(responses = resp, features = data.table(QuestionId = seq_len(n), X),
       truth = data.table(QuestionId = seq_len(n), b_true = b, la_true = la),
       r2_ceiling = c(b = var(sig_b) / var(b), loga = var(sig_la) / var(la)))
}

## ---- empirical data loader (responses.csv + item_features.csv) ----
clean_name <- function(x) gsub("^_+|_+$", "", gsub("[^A-Za-z0-9]+", "_", tolower(as.character(x))))

## Writes small example files showing the expected format (does not overwrite).
load_csv_dataset <- function(cfg) {
  r <- fread(cfg$csv_responses)
  miss <- setdiff(c("person_id", "item_id", "correct"), names(r))
  if (length(miss)) stop(cfg$csv_responses, " is missing column(s): ", paste(miss, collapse = ", "))
  r <- r[!is.na(correct), .(person_id = as.character(person_id), item_id = as.character(item_id),
                             correct = as.integer(as.numeric(correct) > 0))]
  it <- fread(cfg$csv_items)
  if (!"item_id" %in% names(it)) stop(cfg$csv_items, " needs an item_id column")
  it[, item_id := as.character(item_id)]
  it <- it[!duplicated(item_id)]
  ## integer ids for the pipeline; labels kept for interpretation
  imap <- data.table(item_id = intersect(it$item_id, unique(r$item_id)))
  imap[, QuestionId := seq_len(.N)]
  pmap <- data.table(person_id = unique(r$person_id)); pmap[, UserId := seq_len(.N)]
  r[, row_order := .I]
  r <- merge(merge(r, imap, by = "item_id"), pmap, by = "person_id")
  setorder(r, row_order)
  resp <- unique(r[, .(UserId, QuestionId, IsCorrect = correct)], by = c("UserId", "QuestionId"))  # first answer
  pc <- resp[, .N, by = UserId];     resp <- resp[UserId %in% pc[N >= cfg$min_person_resp, UserId]]
  ic <- resp[, .N, by = QuestionId]; resp <- resp[QuestionId %in% ic[N >= cfg$min_responses, QuestionId]]

  ## item features: numeric kept (NA -> mean), categorical one-hot, text skipped
  f <- merge(imap, it, by = "item_id")
  out <- f[, .(QuestionId)]
  for (v in setdiff(names(f), c("item_id", "QuestionId"))) {
    x <- f[[v]]
    if (is.numeric(x) || is.logical(x)) {
      x <- as.numeric(x); x[is.na(x)] <- mean(x, na.rm = TRUE)
      out[, (clean_name(v)) := x]
    } else {
      x <- as.character(x); n_lev <- uniqueN(x[!is.na(x)])
      if (n_lev > cfg$csv_max_levels) { cat(sprintf("  skipping column '%s' (%d distinct values; treated as text)\n", v, n_lev)); next }
      tab <- table(x); lev <- names(tab)[tab >= cfg$min_feature_items]
      for (l in lev) out[, paste0(clean_name(v), "_", clean_name(l)) := as.integer(!is.na(x) & x == l)]
    }
  }
  zv <- names(out)[-1][sapply(out[, -1], function(v) sd(v) == 0)]
  if (length(zv)) out[, (zv) := NULL]
  if (ncol(out) < 3) stop("Fewer than 2 usable item features in ", cfg$csv_items)
  out <- out[QuestionId %in% unique(resp$QuestionId)]
  resp <- resp[QuestionId %in% out$QuestionId]
  cat(sprintf("CSV data: %d persons, %d items, %d responses, %d item features.\n",
              uniqueN(resp$UserId), uniqueN(resp$QuestionId), nrow(resp), ncol(out) - 1))
  if (uniqueN(resp$QuestionId) < 200)
    cat("  NOTE: fewer than 200 items -- the dual-net trains on half of them; treat results as illustrative.\n")
  list(responses = resp, features = out, truth = NULL, theta_true = NULL,
       item_labels = imap[, .(QuestionId, label = item_id)])
}


## =============================================================================
## 4. ITEM CALIBRATION: MARGINAL (FIXED-ITEM-PARAMETER) MAXIMUM A POSTERIORI
## =============================================================================
## Principle: a new (pretest) item is calibrated with the parameters of all
## other items held FIXED at their reference values, and each examinee's
## ability is INTEGRATED OUT over its posterior given his/her responses to the
## other items (no plug-in ability point estimates). With a quadrature grid
## theta_q and posterior weights W[i, q] = p(theta_q | responses of i to fixed
## items), the marginal likelihood of the new item's responses is
##     L(b, a) = prod_i sum_q W[i, q] * P(y_i | theta_q; a, b),
## which is exactly p(y_new | y_fixed) under the 2PL with a N(0, 1) population
## (the reference scale). This is fixed-item-parameter calibration for one
## item, the standard operational approach for pretest items.
## The same estimator, optimizer, bounds and quadrature are used for the
## weak-prior baseline and for every prior-based calibration, so the fits of an
## item differ ONLY in the prior. The baseline is a regularized MAP estimate.
GRID      <- seq(-5, 5, length.out = 41)            # quadrature points (reference N(0,1) scale)
LOG_PRIOR <- dnorm(GRID, log = TRUE)
ROBUST_DF <- 4                                      # Student-t prior degrees of freedom
PAR_LOWER <- c(-6, log(0.2)); PAR_UPPER <- c(6, log(5))   # optimizer bounds for (b, log a)
## sensitivity baseline: same weak prior on b, wider prior on log a
BASELINE_WIDE <- list(type = "baseline", sd_b = 3, sd_la = 2)

## log-likelihood contributions of responses y to items (a, b) on the grid (n x Q)
item_loglik_grid <- function(y, a, b) {
  P <- plogis(outer(a, GRID) - a * b); P <- pmin(pmax(P, 1e-9), 1 - 1e-9)
  lp <- log1p(-P); one <- y == 1
  lp[one, ] <- log(P[one, , drop = FALSE])
  lp
}
## normalised posterior weights from unnormalised log posterior rows
normalise_rows <- function(lp) {
  m <- lp[cbind(seq_len(nrow(lp)), max.col(lp, ties.method = "first"))]
  W <- exp(lp - m); W / rowSums(W)
}
## prior penalty (negative log prior up to a constant)
##   NULL       : weak-prior baseline b ~ N(0, 3^2), log a ~ N(0, 1)
##   "baseline" : b ~ N(0, sd_b^2), log a ~ N(0, sd_la^2) (sensitivity baseline)
##   "normal"   : N(mean, tau^2) on b and on log a
##   "t"        : Student-t(df) with location mean and scale tau (same location
##                and scale as the normal prior; variance df / (df - 2) * tau^2)
prior_penalty <- function(b, la, prior) {
  if (is.null(prior)) return(0.5 * (b / 3)^2 + 0.5 * la^2)
  if (identical(prior$type, "baseline")) return(0.5 * (b / prior$sd_b)^2 + 0.5 * (la / prior$sd_la)^2)
  zb <- (b - prior$b) / prior$tau_b; zl <- (la - prior$la) / prior$tau_la
  if (identical(prior$type, "t")) {
    df <- prior$df
    pen_b  <- if (isTRUE(prior$b_vague))  0.5 * (b / 3)^2 else 0.5 * (df + 1) * log1p(zb^2 / df)
    pen_la <- if (isTRUE(prior$la_vague)) 0.5 * la^2       else 0.5 * (df + 1) * log1p(zl^2 / df)
  } else {
    pen_b  <- if (isTRUE(prior$b_vague))  0.5 * (b / 3)^2 else 0.5 * zb^2
    pen_la <- if (isTRUE(prior$la_vague)) 0.5 * la^2       else 0.5 * zl^2
  }
  pen_b + pen_la
}
neg_log_post_marg <- function(par, W, y, prior) {
  b <- par[1]; la <- par[2]; a <- exp(la)
  P <- plogis(a * (GRID - b)); P <- pmin(pmax(P, 1e-9), 1 - 1e-9)
  p1 <- as.vector(W %*% P)
  li <- ifelse(y == 1, p1, 1 - p1)
  -sum(log(pmax(li, 1e-300))) + prior_penalty(b, la, prior)
}
## Bounded MAP with diagnostics; optional observed-information covariance (inverse
## Hessian). Returned diagnostics:
##   conv    : optimizer code (0 = converged; 99 = the optimizer stopped with an
##             error, in which case the starting values are returned and flagged)
##   bound   : 1 if b or log a is at an optimizer bound (within 1e-6)
##   hess_ok : 1 if the inverse Hessian is finite with positive variances
##             (NA when no Hessian was requested)
## The bounds limit extreme numerical solutions in sparse samples; inverse-Hessian
## variances are unreliable at a bound, so boundary estimates are counted.
calibrate_marg <- function(W, y, prior = NULL, start = c(0, 0), hessian = FALSE) {
  start <- pmin(pmax(start, c(-5.9, log(0.21))), c(5.9, log(4.9)))
  o <- tryCatch(optim(start, neg_log_post_marg, W = W, y = y, prior = prior, method = "L-BFGS-B",
                      lower = PAR_LOWER, upper = PAR_UPPER),
                error = function(e) NULL)
  if (is.null(o)) o <- list(par = start, convergence = 99L)
  at_bound <- any(abs(o$par - PAR_LOWER) < 1e-6 | abs(o$par - PAR_UPPER) < 1e-6)
  out <- c(b = o$par[1], loga = o$par[2], var_b = NA_real_, var_la = NA_real_,
           conv = as.numeric(o$convergence), bound = as.numeric(at_bound), hess_ok = NA_real_)
  if (hessian) {
    H <- tryCatch(optimHess(o$par, neg_log_post_marg, W = W, y = y, prior = prior), error = function(e) NULL)
    V <- if (!is.null(H)) tryCatch(solve(H), error = function(e) NULL) else NULL
    ok <- !is.null(V) && all(is.finite(V)) && V[1, 1] > 0 && V[2, 2] > 0
    if (ok) out[c("var_b", "var_la")] <- c(V[1, 1], V[2, 2])
    out["hess_ok"] <- as.numeric(ok)
  }
  out
}

## =============================================================================
## 5. REFERENCE CALIBRATION + DATASET PREPARATION
## =============================================================================
make_wide <- function(resp, item_ids) {
  wide <- dcast(resp[QuestionId %in% item_ids], UserId ~ QuestionId, value.var = "IsCorrect",
                fun.aggregate = function(x) x[1])
  ids <- wide$UserId; m <- as.matrix(wide[, -1]); rownames(m) <- ids
  m[rowSums(!is.na(m)) >= 5, , drop = FALSE]
}
## person x grid log-likelihood of each person's responses to items with known
## parameters (rows = persons, rownames = UserId)
person_loglik_grid <- function(resp, par, chunk = 2e5) {
  r <- merge(resp[, .(UserId, QuestionId, IsCorrect)], par[, .(QuestionId, a_ref, b_ref)], by = "QuestionId")
  pid <- sort(unique(resp$UserId))
  L <- matrix(0, length(pid), length(GRID), dimnames = list(as.character(pid), NULL))
  for (s in seq(1, nrow(r), by = chunk)) {
    rr <- r[s:min(nrow(r), s + chunk - 1)]
    rs <- rowsum(item_loglik_grid(rr$IsCorrect, rr$a_ref, rr$b_ref), rr$UserId)
    L[rownames(rs), ] <- L[rownames(rs), ] + rs
  }
  L
}
## worker: marginal calibration of non-anchor items given the anchor posterior REF_LOGPOST
ref_worker <- function(dt) {
  dt[, {
    W <- normalise_rows(REF_LOGPOST[as.character(UserId), , drop = FALSE])
    e <- calibrate_marg(W, IsCorrect)
    .(a_ref = exp(e[["loga"]]), b_ref = e[["b"]])
  }, by = QuestionId]
}
## anchor design (large banks): mirt 2PL on core items (N(0,1) scale), then all
## other items by marginal fixed-item-parameter calibration on the core posterior
reference_calibration <- function(resp, n_core, person_frac, simulated, ref_mode = "anchor") {
  if (!simulated && identical(ref_mode, "all_items")) return(reference_calibration_all(resp, person_frac))
  counts <- resp[, .N, by = QuestionId][order(-N)]
  core <- head(counts$QuestionId, min(n_core, nrow(counts)))
  cat(sprintf("Anchor 2PL (mirt, MML) on %d core items...\n", length(core)))
  wide <- make_wide(resp, core)
  ok <- apply(wide, 2, function(x) length(unique(na.omit(x))) == 2)
  wide <- wide[, ok, drop = FALSE]
  fit <- mirt(as.data.frame(wide), 1, itemtype = "2PL", verbose = FALSE, technical = list(NCYCLES = 1000))
  cf <- coef(fit, IRTpars = TRUE, simplify = TRUE)$items
  core_par <- data.table(QuestionId = as.integer(rownames(cf)), a_ref = cf[, "a"], b_ref = cf[, "b"], core = TRUE)
  persons <- sort(unique(resp$UserId))
  pool_persons <- if (simulated) integer(0) else sample(persons, round(person_frac * length(persons)))
  ref_persons  <- setdiff(persons, pool_persons)
  rref <- resp[UserId %in% ref_persons]
  REF_LOGPOST <- sweep(person_loglik_grid(rref[QuestionId %in% core_par$QuestionId], core_par), 2, LOG_PRIOR, "+")
  missing_p <- setdiff(as.character(unique(rref$UserId)), rownames(REF_LOGPOST))
  if (length(missing_p)) REF_LOGPOST <- rbind(REF_LOGPOST, matrix(LOG_PRIOR, length(missing_p), length(GRID), byrow = TRUE,
                                                                    dimnames = list(missing_p, NULL)))
  clusterExport(cl, "REF_LOGPOST", envir = environment())
  rest <- setdiff(counts$QuestionId, core_par$QuestionId)
  cat(sprintf("Calibrating %d non-core items by marginal fixed-item-parameter MAP...\n", length(rest)))
  r2 <- rref[QuestionId %in% rest]
  ids <- unique(r2$QuestionId)
  chunks <- split(ids, cut(seq_along(ids), min(length(ids), 4 * N_CORES), labels = FALSE))
  rest_par <- rbindlist(parLapplyLB(cl, lapply(chunks, function(ch) r2[QuestionId %in% ch, .(QuestionId, UserId, IsCorrect)]), ref_worker))
  rest_par[, core := FALSE]
  invisible(clusterEvalQ(cl, { REF_LOGPOST <- NULL; gc() }))
  list(par = rbind(core_par, rest_par), pool_persons = as.integer(pool_persons))
}
## single assessment (~200 items): mirt 2PL (MML) on ALL items using the
## reference persons only; pretest pool persons are held out entirely
reference_calibration_all <- function(resp, person_frac) {
  persons <- unique(resp$UserId)
  pool <- sample(persons, round(person_frac * length(persons)))
  refp <- setdiff(persons, pool)
  wide_ref <- make_wide(resp[UserId %in% refp], sort(unique(resp$QuestionId)))
  ok <- apply(wide_ref, 2, function(x) length(unique(na.omit(x))) == 2)
  wide_ref <- wide_ref[, ok, drop = FALSE]
  cat(sprintf("2PL (mirt, MML) on all %d items using %d reference persons...\n", ncol(wide_ref), nrow(wide_ref)))
  fit <- mirt(as.data.frame(wide_ref), 1, itemtype = "2PL", verbose = FALSE, technical = list(NCYCLES = 1000))
  cf <- coef(fit, IRTpars = TRUE, simplify = TRUE)$items
  list(par = data.table(QuestionId = as.integer(rownames(cf)), a_ref = cf[, "a"], b_ref = cf[, "b"], core = FALSE),
       pool_persons = as.integer(pool))
}
## expected per-response sampling variance of b and log a (inverse Fisher
## information per response, theta ~ N(0,1)); used for effective prior n
per_response_var <- function(a, b, nq = 41) {
  q <- seq(-4, 4, length.out = nq); w <- dnorm(q); w <- w / sum(w)
  t(sapply(seq_along(a), function(i) {
    P <- plogis(a[i] * (q - b[i])); pq <- P * (1 - P)
    c(s1_b = 1 / sum(w * a[i]^2 * pq), s1_la = 1 / sum(w * a[i]^2 * (q - b[i])^2 * pq))
  }))
}

## Builds all dataset-level objects in the global environment:
## dat, ref, items, feat_cols, X, Y, d, tX, tY, tS1b, tS1l, resp_dt (pretest
## pool responses) and PERSON_LL (pool persons x grid log-likelihood of their
## responses to all items with reference parameters; leave-one-item-out is
## applied when an item is pretested).
prepare_dataset <- function(dat, cfg) {
  pv <- dat$responses[, .(p = mean(IsCorrect)), by = QuestionId]
  good <- pv[p > 0.02 & p < 0.98, QuestionId]
  dat$responses <- dat$responses[QuestionId %in% good]
  dat$features  <- dat$features[QuestionId %in% good]
  cat(sprintf("Items: %d   Persons: %d   Responses: %d\n", uniqueN(dat$responses$QuestionId),
              uniqueN(dat$responses$UserId), nrow(dat$responses)))
  n_core <- min(cfg$core_items, round(cfg$core_frac * uniqueN(dat$responses$QuestionId)))   # anchor = 30% of items, max 400
  ref <- reference_calibration(dat$responses, n_core, cfg$pretest_person_frac, cfg$use_simulated, cfg$ref_mode)
  ref_par <- ref$par[is.finite(a_ref) & is.finite(b_ref) & a_ref > 0.2 & a_ref < 5 & abs(b_ref) < 5]
  pr_var <- per_response_var(ref_par$a_ref, ref_par$b_ref)
  ref_par[, `:=`(s1_b = pr_var[, "s1_b"], s1_la = pr_var[, "s1_la"])]
  items <- merge(ref_par, dat$features, by = "QuestionId")
  if (!is.null(dat$truth)) items <- merge(items, dat$truth, by = "QuestionId")
  feat_cols <- setdiff(names(dat$features), "QuestionId")
  X <- scale(as.matrix(items[, ..feat_cols]))
  Y <- cbind(b = items$b_ref, loga = log(items$a_ref))
  resp_dt <- dat$responses[QuestionId %in% items$QuestionId]
  if (!cfg$use_simulated) resp_dt <- resp_dt[UserId %in% ref$pool_persons]
  PERSON_LL <- person_loglik_grid(resp_dt, items[, .(QuestionId, a_ref, b_ref)])
  resp_dt <- copy(resp_dt); setkey(resp_dt, QuestionId)
  cat(sprintf("Pretest pool: %d persons (marginal calibration over a %d-point ability grid).\n", nrow(PERSON_LL), length(GRID)))
  list2env(list(dat = dat, ref = ref, items = items, feat_cols = feat_cols, X = X, Y = Y, d = ncol(X),
                tX = torch_tensor(X, dtype = torch_float()), tY = torch_tensor(Y, dtype = torch_float()),
                tS1b = torch_tensor(items$s1_b, dtype = torch_float()),
                tS1l = torch_tensor(items$s1_la, dtype = torch_float()),
                resp_dt = resp_dt, PERSON_LL = PERSON_LL), envir = .GlobalEnv)
  invisible(NULL)
}

## =============================================================================
## 6. DUAL-NETWORK PREDICTOR
## =============================================================================
gaussian_nll <- function(pred, y) {
  nll_b  <- 0.5 * (torch_exp(-pred$logvar_b)  * (y[, 1] - pred$mu_b)^2  + pred$logvar_b)
  nll_la <- 0.5 * (torch_exp(-pred$logvar_la) * (y[, 2] - pred$mu_la)^2 + pred$logvar_la)
  torch_mean(nll_b + nll_la)
}

## Model classes are created by a function so that parallel workers can
## build them locally (torch module generators should not be serialized).
define_models <- function() {
Operator <<- nn_module(
  initialize = function(d, hidden = 128, dropout = 0.1) {
    self$body <- nn_sequential(nn_linear(2 * d, hidden), nn_relu(), nn_dropout(dropout),
                               nn_linear(hidden, hidden), nn_relu())
    self$head <- nn_linear(hidden, 4)
  },
  forward = function(x, m) {
    out <- self$head(self$body(torch_cat(list(x * m, m), dim = 2)))
    list(mu_b = out[, 1], logvar_b = torch_clamp(out[, 2], -8, 4),
         mu_la = out[, 3], logvar_la = torch_clamp(out[, 4], -8, 4))
  }
)
Selector <<- nn_module(
  initialize = function(d, hidden = 128) {
    self$net <- nn_sequential(nn_linear(d, hidden), nn_relu(),
                              nn_linear(hidden, hidden), nn_relu(), nn_linear(hidden, 1))
  },
  forward = function(m) self$net(m)$squeeze(2)
)
invisible(NULL)
}
define_models()
clone_state <- function(module) lapply(module$state_dict(), function(t) t$clone())
random_mask <- function(d, k) { m <- numeric(d); m[sample.int(d, k)] <- 1; m }
mask_batch  <- function(mask, n) torch_tensor(matrix(mask, n, length(mask), byrow = TRUE), dtype = torch_float())

## Calibrated evaluation of a mask:
## n_prior_i = sigma1_i^2 / (sigma_pred_i^2 * k), k = mean squared standardized error
mask_eval <- function(op, mask, ids, cfg) {
  op$eval()
  out <- with_no_grad({
    pr <- op(tX[ids, ], mask_batch(mask, length(ids)))
    var_b <- torch_exp(pr$logvar_b); var_la <- torch_exp(pr$logvar_la)
    k_b  <- torch_mean((tY[ids, 1] - pr$mu_b)^2  / var_b)
    k_la <- torch_mean((tY[ids, 2] - pr$mu_la)^2 / var_la)
    nb <- torch_mean(torch_clamp(tS1b[ids] / (var_b  * k_b),  max = cfg$n_prior_cap))
    nl <- torch_mean(torch_clamp(tS1l[ids] / (var_la * k_la), max = cfg$n_prior_cap))
    list(nll = as.numeric(gaussian_nll(pr, tY[ids, ])), nprior_b = as.numeric(nb),
         nprior_la = as.numeric(nl), k_b = as.numeric(k_b), k_la = as.numeric(k_la))
  })
  op$train(); out
}
score_mask <- function(op, mask, ids, cfg) {
  ev <- mask_eval(op, mask, ids, cfg)
  if (cfg$score_type == "accuracy") ev$nll else -(ev$nprior_b + cfg$w_loga * ev$nprior_la)
}
train_operator <- function(op, opt, masks, ids, steps, batch = 256) {
  for (s in seq_len(steps)) {
    mk <- masks[[sample.int(length(masks), 1)]]
    bid <- ids[sample.int(length(ids), min(batch, length(ids)))]
    opt$zero_grad()
    loss <- gaussian_nll(op(tX[bid, ], mask_batch(mk, length(bid))), tY[bid, ])
    loss$backward(); opt$step()
  }
}
train_selector <- function(sel, opt, M, S, steps) {
  tM <- torch_tensor(M, dtype = torch_float()); tS <- torch_tensor(S, dtype = torch_float())
  for (s in seq_len(steps)) { opt$zero_grad(); loss <- nnf_mse_loss(sel(tM), tS); loss$backward(); opt$step() }
}
propose_swap <- function(sel, mask, eps = 0.3) {
  ins <- which(mask == 1); outs <- which(mask == 0); new <- mask
  if (runif(1) < eps) { new[sample(ins, 1)] <- 0; new[sample(outs, 1)] <- 1; return(new) }
  tm <- torch_tensor(matrix(mask, 1), dtype = torch_float(), requires_grad = TRUE)
  g  <- as.numeric(autograd_grad(sel(tm), tm)[[1]]$squeeze(1))
  new[ins[which.max(g[ins])]] <- 0; new[outs[which.min(g[outs])]] <- 1
  new
}

run_dualnet <- function(cfg, split, verbose = TRUE) {
  op <- Operator(d, cfg$hidden, cfg$dropout); sel <- Selector(d, cfg$hidden)
  opt_op <- optim_adam(op$parameters, lr = 1e-3, weight_decay = cfg$weight_decay)
  opt_sel <- optim_adam(sel$parameters, lr = 1e-3)
  M_hist <- matrix(nrow = 0, ncol = d); S_hist <- numeric(0)
  best_mask <- random_mask(d, cfg$k_features); best_score <- Inf
  best_ever <- Inf; stale <- 0; stable <- 0; last_key <- ""
  trace <- data.table()
  for (ep in seq_len(cfg$n_epochs)) {
    half <- cfg$masks_per_epoch %/% 2
    pool <- c(replicate(half, random_mask(d, cfg$k_features), simplify = FALSE),
              replicate(cfg$masks_per_epoch - half, propose_swap(sel, best_mask, eps = 1), simplify = FALSE))
    train_operator(op, opt_op, c(pool, list(best_mask)), split$train, cfg$operator_steps)
    best_score <- score_mask(op, best_mask, split$val, cfg)      # re-score incumbent fairly
    S <- sapply(pool, score_mask, op = op, ids = split$val, cfg = cfg)
    M_hist <- rbind(M_hist, do.call(rbind, pool)); S_hist <- c(S_hist, S)
    train_selector(sel, opt_sel, M_hist, (S_hist - mean(S_hist)) / (sd(S_hist) + 1e-8), cfg$selector_steps)
    i_best <- which.min(S)
    if (S[i_best] < best_score) { best_score <- S[i_best]; best_mask <- pool[[i_best]] }
    for (ls in seq_len(cfg$local_search)) {
      cand <- propose_swap(sel, best_mask)
      sc <- score_mask(op, cand, split$val, cfg)
      M_hist <- rbind(M_hist, cand); S_hist <- c(S_hist, sc)
      if (sc < best_score) { best_score <- sc; best_mask <- cand }
    }
    ev <- mask_eval(op, best_mask, split$val, cfg)
    key <- paste(which(best_mask == 1), collapse = ",")
    trace <- rbind(trace, data.table(epoch = ep, best_score = best_score, nprior_b = ev$nprior_b,
                                     nprior_la = ev$nprior_la, k_b = ev$k_b, k_la = ev$k_la,
                                     mask = paste(feat_cols[best_mask == 1], collapse = ",")))
    ## stopping rules: mask unchanged, or best-ever score not improved by > improve_tol
    stable <- if (key == last_key) stable + 1 else 0; last_key <- key
    if (!is.finite(best_ever) || best_score < best_ever - cfg$improve_tol * abs(best_ever)) {
      best_ever <- best_score; stale <- 0
    }
    else stale <- stale + 1
    if (verbose && ep %% 10 == 0)
      cat(sprintf("  epoch %3d  score %.3f  k_b %.2f  k_la %.2f  features: %s\n", ep, best_score,
                  ev$k_b, ev$k_la, paste(feat_cols[best_mask == 1], collapse = ", ")))
    if (ep >= cfg$min_epochs && (stable >= cfg$patience || stale >= cfg$patience)) {
      if (verbose) cat(sprintf("  Early stop at epoch %d (%s).\n", ep,
                               if (stable >= cfg$patience) "mask stable" else "no improvement"))
      break
    }
  }
  search_state <- clone_state(op)                                 # mask-neutral weights
  ## fine-tune on the chosen mask with early stopping on validation NLL
  best_nll <- Inf; best_state <- search_state; bad <- 0
  for (chunk in seq_len(cfg$finetune_max_chunks)) {
    train_operator(op, opt_op, list(best_mask), split$train, steps = 10)
    nll <- mask_eval(op, best_mask, split$val, cfg)$nll
    if (nll < best_nll - 1e-4) { best_nll <- nll; best_state <- clone_state(op); bad <- 0 }
    else { bad <- bad + 1; if (bad >= cfg$finetune_patience) break }
  }
  op$load_state_dict(best_state)
  list(op = op, sel = sel, mask = best_mask, trace = trace, search_state = search_state)
}

predict_dualnet <- function(op, mask, ids) {
  op$eval()
  out <- with_no_grad({
    pr <- op(tX[ids, ], mask_batch(mask, length(ids)))
    data.table(QuestionId = items$QuestionId[ids],
               b_hat = as.numeric(pr$mu_b),  sd_b  = as.numeric(torch_exp(0.5 * pr$logvar_b)),
               la_hat = as.numeric(pr$mu_la), sd_la = as.numeric(torch_exp(0.5 * pr$logvar_la)))
  })
  op$train(); out
}
grad_importance <- function(sel, mask) {
  tm <- torch_tensor(matrix(mask, 1), dtype = torch_float(), requires_grad = TRUE)
  g <- as.numeric(autograd_grad(sel(tm), tm)[[1]]$squeeze(1))
  data.table(feature = feat_cols, selected = mask == 1, grad_importance = -g)
}
drop_one_importance <- function(fit, cfg, split, steps = 80) {
  final_state <- clone_state(fit$op)
  tune_and_score <- function(m) {
    fit$op$load_state_dict(fit$search_state)
    opt2 <- optim_adam(fit$op$parameters, lr = 5e-4)
    train_operator(fit$op, opt2, list(m), split$train, steps)
    score_mask(fit$op, m, split$val, cfg)
  }
  base <- tune_and_score(fit$mask)
  out <- rbindlist(lapply(which(fit$mask == 1), function(j) {
    m <- fit$mask; m[j] <- 0
    data.table(feature = feat_cols[j], drop_one_delta = tune_and_score(m) - base)
  }))
  fit$op$load_state_dict(final_state)
  out
}

## operator trained on a FIXED feature mask (all features, or a random subset),
## with early stopping on validation NLL (ablations: no selection / random subset)
train_fixed_mask <- function(cfg, split, mask) {
  op <- Operator(d, cfg$hidden, cfg$dropout)
  opt <- optim_adam(op$parameters, lr = 1e-3, weight_decay = cfg$weight_decay)
  best_nll <- Inf; best_state <- clone_state(op); bad <- 0
  for (chunk in seq_len(cfg$fixed_mask_max_chunks)) {
    train_operator(op, opt, list(mask), split$train, steps = 20)
    nll <- mask_eval(op, mask, split$val, cfg)$nll
    if (nll < best_nll - 1e-4) { best_nll <- nll; best_state <- clone_state(op); bad <- 0 }
    else { bad <- bad + 1; if (bad >= cfg$finetune_patience) break }
  }
  op$load_state_dict(best_state)
  op
}
auto_hidden <- function(n_train) if (n_train < 500) 32 else if (n_train < 2000) 64 else 128

## =============================================================================
## 7. BASELINE PREDICTORS (standard internal tuning; homoscedastic prior SD
##    from validation residuals, then the same conformal step as the dual-net)
## =============================================================================
##   lasso      : glmnet, lambda by 10-fold CV
##   lasso_int  : glmnet on main effects + all pairwise interactions, lambda by CV
##   rf         : ranger, mtry and min.node.size chosen by out-of-bag error
##   gbm        : xgboost (squared error, learning rate 0.05, subsample 0.8,
##                column subsample 0.8, min child weight 3); tree depth and number
##                of rounds chosen by 5-fold CV on the training items with early stopping
baseline_predict <- function(method, split, k_report) {
  Xtr <- X[split$train, , drop = FALSE]
  mm <- function(M) model.matrix(~ .^2 - 1, data = as.data.frame(M))
  fit_one <- function(y) {
    if (method == "lasso") {
      m <- glmnet::cv.glmnet(Xtr, y, alpha = 1)
      cf <- as.matrix(coef(m, s = "lambda.min"))[-1, 1]
      list(pred = function(ids) as.numeric(predict(m, X[ids, , drop = FALSE], s = "lambda.min")), imp = abs(cf))
    } else if (method == "lasso_int") {
      Mtr <- mm(Xtr); m <- glmnet::cv.glmnet(Mtr, y, alpha = 1)
      cf <- as.matrix(coef(m, s = "lambda.min"))[-1, 1]
      imp <- setNames(numeric(ncol(Xtr)), colnames(Xtr))
      for (nm in names(cf)[cf != 0]) for (f in strsplit(nm, ":", fixed = TRUE)[[1]]) imp[f] <- imp[f] + abs(cf[nm])
      list(pred = function(ids) as.numeric(predict(m, mm(X[ids, , drop = FALSE]), s = "lambda.min")), imp = imp)
    } else if (method == "gbm") {
      dtr <- xgboost::xgb.DMatrix(Xtr, label = y)
      par0 <- list(objective = "reg:squarederror", eta = GB_ETA, subsample = 0.8, colsample_bytree = 0.8,
                   min_child_weight = 3, nthread = N_CORES)
      cvres <- lapply(GB_DEPTHS, function(dep) {
        cv <- xgboost::xgb.cv(params = c(par0, list(max_depth = dep)), data = dtr, nrounds = GB_MAX_ROUNDS, nfold = 5,
                              early_stopping_rounds = GB_EARLY_STOP, verbose = 0)
        ev <- as.data.frame(cv$evaluation_log); col <- grep("^test.*rmse.*mean$", names(ev), value = TRUE)[1]
        data.table(depth = dep, rounds = which.min(ev[[col]]), rmse = min(ev[[col]]))
      })
      best <- rbindlist(cvres)[which.min(rmse)]
      m <- xgboost::xgb.train(params = c(par0, list(max_depth = best$depth)), data = dtr, nrounds = best$rounds, verbose = 0)
      gi <- xgboost::xgb.importance(feature_names = colnames(Xtr), model = m)
      imp <- setNames(numeric(ncol(Xtr)), colnames(Xtr)); imp[gi$Feature] <- gi$Gain
      list(pred = function(ids) as.numeric(predict(m, xgboost::xgb.DMatrix(X[ids, , drop = FALSE]))), imp = imp)
    } else {
      p <- ncol(Xtr); grid <- CJ(mtry = unique(pmax(1, floor(c(sqrt(p), p / 3, p / 2)))), node = c(5, 20))
      oob <- sapply(seq_len(nrow(grid)), function(i)
        ranger::ranger(x = as.data.frame(Xtr), y = y, num.trees = 300, mtry = grid$mtry[i],
                       min.node.size = grid$node[i], num.threads = N_CORES)$prediction.error)
      best <- grid[which.min(oob)]
      m <- ranger::ranger(x = as.data.frame(Xtr), y = y, num.trees = 500, mtry = best$mtry, min.node.size = best$node,
                          importance = "permutation", num.threads = N_CORES)
      list(pred = function(ids) predict(m, as.data.frame(X[ids, , drop = FALSE]))$predictions, imp = m$variable.importance)
    }
  }
  fb <- fit_one(Y[split$train, "b"]); fl <- fit_one(Y[split$train, "loga"])
  sd_b  <- sqrt(mean((fb$pred(split$val) - Y[split$val, "b"])^2))
  sd_la <- sqrt(mean((fl$pred(split$val) - Y[split$val, "loga"])^2))
  mk <- function(ids) data.table(QuestionId = items$QuestionId[ids], b_hat = fb$pred(ids), sd_b = sd_b,
                                 la_hat = fl$pred(ids), sd_la = sd_la)
  imp <- data.table(feature = feat_cols, imp_b = as.numeric(fb$imp[feat_cols]), imp_la = as.numeric(fl$imp[feat_cols]))
  imp[is.na(imp_b), imp_b := 0][is.na(imp_la), imp_la := 0]
  ## reported selection: lasso = non-zero in either model; others = top-k by combined importance
  sel <- if (method == "lasso") imp[imp_b > 0 | imp_la > 0, feature] else {
    sc <- imp$imp_b / max(imp$imp_b, 1e-12) + imp$imp_la / max(imp$imp_la, 1e-12)
    imp$feature[order(-sc)][seq_len(min(k_report, nrow(imp)))]
  }
  list(pred_cal = mk(split$cal), pred_test = mk(split$test), selected = sel, importance = imp)
}

## =============================================================================
## 8. ITEM SPLITS, CONFORMAL CALIBRATION, PREDICTION METRICS
## =============================================================================
## Single split (simulation): 50% train / 15% validation / 15% conformal / 20% test
make_split <- function(n_items) {
  idx <- sample(n_items)
  n_tr <- round(0.50 * n_items); n_va <- round(0.15 * n_items); n_ca <- round(0.15 * n_items)
  list(train = idx[1:n_tr], val = idx[(n_tr + 1):(n_tr + n_va)],
       cal = idx[(n_tr + n_va + 1):(n_tr + n_va + n_ca)], test = idx[(n_tr + n_va + n_ca + 1):n_items])
}
## K-fold cross-fitting (empirical): fold k = test items; the other items are
## split 70% train / 15% validation / 15% conformal calibration
make_cv_splits <- function(n_items, K) {
  fold <- sample(rep(seq_len(K), length.out = n_items))
  lapply(seq_len(K), function(f) {
    rest <- sample(which(fold != f)); nr <- length(rest)
    n_tr <- round(0.70 * nr); n_va <- round(0.15 * nr)
    list(train = rest[1:n_tr], val = rest[(n_tr + 1):(n_tr + n_va)], cal = rest[(n_tr + n_va + 1):nr],
         test = which(fold == f))
  })
}
## train_frac < 1 (training-size curve): training items are subsampled AFTER all
## folds are formed, so test, validation and calibration items are identical to
## the full-training analysis with the same seed (results pair by replication)
make_splits <- function(n_items, cfg) {
  sp <- if (cfg$cv_folds > 1) make_cv_splits(n_items, cfg$cv_folds) else list(make_split(n_items))
  if (isTRUE(cfg$train_frac < 1)) for (f in seq_along(sp))
    sp[[f]]$train <- sort(sample(sp[[f]]$train, max(30, round(cfg$train_frac * length(sp[[f]]$train)))))
  sp
}

conformal_factor <- function(pred, y, sd, alpha) {
  sc <- abs(y - pred) / sd; n <- length(sc)
  q <- quantile(sc, probs = min(1, ceiling((n + 1) * (1 - alpha)) / n), names = FALSE)
  q / qnorm(1 - alpha / 2)
}
## test-item predictions of one fold, with conformal prior SDs from that fold's calibration items
fold_predictions <- function(pred_cal, pred_test, split, cfg) {
  cf_b  <- conformal_factor(pred_cal$b_hat,  Y[split$cal, "b"],    pred_cal$sd_b,  cfg$alpha_conformal)
  cf_la <- conformal_factor(pred_cal$la_hat, Y[split$cal, "loga"], pred_cal$sd_la, cfg$alpha_conformal)
  pt <- copy(pred_test)
  pt[, `:=`(tau_b = sd_b * cf_b, tau_la = sd_la * cf_la, cf_b = cf_b, cf_la = cf_la,
            b_ref = Y[split$test, "b"], la_ref = Y[split$test, "loga"],
            s1_b = items$s1_b[split$test], s1_la = items$s1_la[split$test], core = items$core[split$test])]
  if (!is.null(dat$truth)) pt[, `:=`(b_true = items$b_true[split$test], la_true = items$la_true[split$test])]
  pt[, `:=`(nprior_b_item = pmin(s1_b / tau_b^2, cfg$n_prior_cap),
            nprior_la_item = pmin(s1_la / tau_la^2, cfg$n_prior_cap))]
  pt
}
## metrics on pooled (out-of-fold) predictions
pooled_metrics <- function(pt, cfg) {
  z <- qnorm(1 - cfg$alpha_conformal / 2)
  r2 <- function(y, yh) 1 - sum((yh - y)^2) / sum((y - mean(y))^2)
  m <- pt[, .(n_items_eval = .N,
              rmse_b = sqrt(mean((b_hat - b_ref)^2)), r2_b = r2(b_ref, b_hat), cor_b = cor(b_ref, b_hat),
              rmse_loga = sqrt(mean((la_hat - la_ref)^2)), r2_loga = r2(la_ref, la_hat), cor_loga = cor(la_ref, la_hat),
              cover_b = mean(abs(b_hat - b_ref) <= z * tau_b), cover_la = mean(abs(la_hat - la_ref) <= z * tau_la),
              nprior_b_mean = mean(nprior_b_item), nprior_b_median = median(nprior_b_item),
              nprior_b_q90 = quantile(nprior_b_item, 0.9, names = FALSE),
              nprior_la_mean = mean(nprior_la_item), nprior_la_median = median(nprior_la_item),
              cf_b = mean(cf_b), cf_la = mean(cf_la),
              ## proper scores of the conformal prior: interval score (90%) and Gaussian log score
              iscore_b  = mean(2 * z * tau_b  + (2 / cfg$alpha_conformal) * (pmax(b_hat - z * tau_b - b_ref, 0) + pmax(b_ref - b_hat - z * tau_b, 0))),
              iscore_la = mean(2 * z * tau_la + (2 / cfg$alpha_conformal) * (pmax(la_hat - z * tau_la - la_ref, 0) + pmax(la_ref - la_hat - z * tau_la, 0))),
              logscore_b  = -mean(dnorm(b_ref, b_hat, tau_b, log = TRUE)),
              logscore_la = -mean(dnorm(la_ref, la_hat, tau_la, log = TRUE)))]
  if ("b_true" %in% names(pt))
    m[, `:=`(r2_b_true = pt[, r2(b_true, b_hat)], r2_loga_true = pt[, r2(la_true, la_hat)])]
  m
}

## =============================================================================
## 9. PRETEST SIMULATION (marginal calibration; common random numbers; priors)
## =============================================================================
## A pretest item is a held-out test item that has reference parameters. The
## ability posterior of each pool examinee is built from the responses to ALL
## items with reference parameters (PERSON_LL); when an item is pretested, its
## own term, evaluated at its reference parameters, is removed, so the pretested
## item never informs its own respondents' abilities. The posterior weights
## depend on the fixed items alone and are reused for every prior and subsample.
## For each pretest item, subsamples of n pool responses are drawn ONCE per
## replication, independently at each pretest size (not nested), and shared by
## all methods and priors (common random numbers). Each subsample is calibrated
## with the weak-prior baseline, the sensitivity baseline and every prior.
choose_pretest_items <- function(cand_idx, cfg) {
  max_n <- max(cfg$pretest_sizes)
  cnt <- resp_dt[, .N, by = QuestionId]
  q <- items$QuestionId[cand_idx][!items$core[cand_idx]]
  elig <- intersect(q, cnt[N >= 3 * max_n, QuestionId])
  if (length(elig) < 10) {
    cat(sprintf("Only %d items with >= 3*max(n) responses; relaxing to >= max(n).\n", length(elig)))
    elig <- intersect(q, cnt[N >= max_n, QuestionId])
  }
  sample(elig, min(cfg$pretest_items, length(elig)))
}
## leave-one-item-out posterior weights of the respondents of one item
loo_weights <- function(ids, y, a, b) {
  lp <- PERSON_LL[as.character(ids), , drop = FALSE] - item_loglik_grid(y, rep(a, length(y)), rep(b, length(y)))
  normalise_rows(sweep(lp, 2, LOG_PRIOR, "+"))
}
pt_worker_empirical <- function(it, sizes, reps, seed) {
  set.seed(seed * 10000 + it$i)
  W <- loo_weights(it$ids, it$y, it$a_ref, it$b_ref)
  smp <- list(); emp <- vector("list", length(sizes) * reps); k <- 0
  for (n in sizes) for (r in seq_len(reps)) {
    idx <- sample.int(length(it$y), n); key <- paste(n, r, sep = "_"); smp[[key]] <- idx
    e  <- calibrate_marg(W[idx, , drop = FALSE], it$y[idx], prior = NULL, hessian = TRUE)   # weak-prior baseline
    ew <- calibrate_marg(W[idx, , drop = FALSE], it$y[idx], prior = BASELINE_WIDE)          # sensitivity baseline
    k <- k + 1
    emp[[k]] <- data.table(QuestionId = it$q, n = n, rep = r, b_est = e[["b"]], la_est = e[["loga"]],
                           var_b = e[["var_b"]], var_la = e[["var_la"]],
                           conv = e[["conv"]], bound = e[["bound"]], hess_ok = e[["hess_ok"]],
                           b_wide = ew[["b"]], la_wide = ew[["loga"]], bound_wide = ew[["bound"]])
  }
  list(samples = smp, emp = rbindlist(emp))
}
## all prior variants of one item in one worker call (W built once)
pt_worker_prior <- function(task, sizes, reps) {
  W <- loo_weights(task$ids, task$y, task$a_ref, task$b_ref)
  out <- list()
  for (vn in names(task$priors)) {
    pv <- task$priors[[vn]]
    for (n in sizes) for (r in seq_len(reps)) {
      key <- paste(n, r, sep = "_"); idx <- task$samples[[key]]
      pri <- pv$prior
      if (!is.null(pv$lam_b)) { pri$tau_b <- max(pri$tau_b * pv$lam_b[[key]], 1e-3); pri$tau_la <- max(pri$tau_la * pv$lam_la[[key]], 1e-3) }
      p <- calibrate_marg(W[idx, , drop = FALSE], task$y[idx], prior = pri, start = c(pri$b, pri$la))
      out[[length(out) + 1]] <- list(vn, n, r, p[["b"]], p[["loga"]], p[["conv"]], p[["bound"]])
    }
  }
  num <- function(j) vapply(out, function(z) as.numeric(z[[j]]), numeric(1))
  data.table(QuestionId = task$q, prior_variant = vapply(out, `[[`, "", 1), n = num(2),
             rep = as.integer(num(3)), b_est = num(4), la_est = num(5), conv = num(6), bound = num(7))
}
precompute_pretest <- function(qids, cfg, seed) {
  ref_ab <- items[match(qids, QuestionId), .(QuestionId, a_ref, b_ref)]
  tasks <- lapply(seq_along(qids), function(i) {
    rr <- resp_dt[.(qids[i])]
    list(i = i, q = qids[i], ids = rr$UserId, y = rr$IsCorrect, a_ref = ref_ab$a_ref[i], b_ref = ref_ab$b_ref[i])
  })
  out <- parLapplyLB(cl, tasks, pt_worker_empirical, sizes = cfg$pretest_sizes, reps = cfg$pretest_reps, seed = seed)
  names(out) <- as.character(qids)
  list(samples = lapply(out, `[[`, "samples"), emp = rbindlist(lapply(out, `[[`, "emp")), qids = qids,
       tasks = setNames(lapply(tasks, function(t) t[c("ids", "y", "a_ref", "b_ref")]), as.character(qids)))
}

## Empirical-Bayes scale factor lambda of the prior SDs, estimated from ONE pretest
## batch (all pretested items with the same n and subsample index):
## b_base_i ~ N(b_hat_i, lambda^2 tau_i^2 + v_i), lambda^2 >= 0 by maximum likelihood
## (random-effects / Fay-Herriot estimator). Working approximations: the baseline
## estimate is treated as unbiased with sampling variance v_i from the inverse
## Hessian (items with an invalid Hessian are left out). The factor is estimated
## in-sample, from the same batch of items to which the rescaled prior is applied.
## lambda = 1 confirms the conformal prior SDs; lambda > 1 widens the prior;
## lambda < 1 narrows it.
eb_lambda <- function(e, h, tau, v) {
  ok <- is.finite(e) & is.finite(v) & v > 0 & is.finite(tau) & tau > 0
  if (sum(ok) < 10) return(1)
  r2 <- (e[ok] - h[ok])^2; t2 <- tau[ok]^2; v <- v[ok]
  nll <- function(l2) 0.5 * sum(log(l2 * t2 + v) + r2 / (l2 * t2 + v))
  sqrt(optimize(nll, c(0, 25))$minimum)
}
## prior specification of a variant for one item
make_prior <- function(r, variant) {
  base <- list(b = r$b_hat, tau_b = r$tau_b, la = r$la_hat, tau_la = r$tau_la,
               type = variant$family, df = ROBUST_DF, la_vague = identical(variant$target, "b_only"))
  if (isTRUE(base$la_vague)) { base$la <- 0; base$tau_la <- 1 }
  base
}
run_prior_pretest <- function(pred_test, pre, cfg, variants) {
  pt <- pred_test[QuestionId %in% pre$qids]
  emp <- merge(pre$emp, pt[, .(QuestionId, b_hat, la_hat, tau_b, tau_la)], by = "QuestionId")
  ## EB scale factors per (n, rep) batch
  lam <- emp[, .(lam_b = eb_lambda(b_est, b_hat, tau_b, var_b), lam_la = eb_lambda(la_est, la_hat, tau_la, var_la)),
             by = .(n, rep)][, key := paste(n, rep, sep = "_")]
  tasks <- lapply(seq_len(nrow(pt)), function(i) {
    r <- pt[i]; tk <- pre$tasks[[as.character(r$QuestionId)]]
    pri <- lapply(variants, function(v) {
      out <- list(prior = make_prior(r, v))
      if (isTRUE(v$eb)) { out$lam_b <- setNames(lam$lam_b, lam$key); out$lam_la <- setNames(lam$lam_la, lam$key) }
      out
    })
    c(tk, list(q = r$QuestionId, priors = pri, samples = pre$samples[[as.character(r$QuestionId)]]))
  })
  fits <- rbindlist(parLapplyLB(cl, tasks, pt_worker_prior, sizes = cfg$pretest_sizes, reps = cfg$pretest_reps))
  ## evaluation targets: true parameters (simulation) or reference parameters (empirical study)
  tg <- if ("b_true" %in% names(pt)) pt[, .(QuestionId, tb = b_true, tl = la_true)] else pt[, .(QuestionId, tb = b_ref, tl = la_ref)]
  emp_pt <- pre$emp[QuestionId %in% pt$QuestionId]
  ## sensitivity baseline (wider prior on log a): RMSE by pretest size
  wide <- merge(emp_pt[, .(QuestionId, n, rep, b_wide, la_wide)], tg, by = "QuestionId")
  wide_rmse <- wide[, .(rmse_wide = sqrt(mean((b_wide - tb)^2)), rmse_loga_wide = sqrt(mean((la_wide - tl)^2))), by = n]
  ## calibration diagnostics of the baseline fits: share not converged, at a bound, with an invalid Hessian
  diag_base <- emp_pt[, .(conv_fail_base = mean(conv != 0), bound_base = mean(bound == 1), hess_fail_base = mean(hess_ok == 0),
                          bound_base_wide = mean(bound_wide == 1), n_fits = .N), by = n]
  base <- rbind(pre$emp[QuestionId %in% pt$QuestionId, .(QuestionId, n, rep, method = "empirical_only", b_est, la_est)],
                pre$emp[QuestionId %in% pt$QuestionId, .(QuestionId, n, rep)][pt, on = "QuestionId",
                  .(QuestionId, n, rep, method = "prediction_only", b_est = b_hat, la_est = la_hat)])
  summ_list <- list(); saved_list <- list(); item_list <- list()
  for (vn in names(variants)) {
    sim <- rbind(base, fits[prior_variant == vn, .(QuestionId, n, rep, method = "prediction_as_prior", b_est, la_est)])
    sim <- merge(sim, tg, by = "QuestionId"); sim[, `:=`(err_b = b_est - tb, err_la = la_est - tl)]
    summary <- sim[, .(rmse_b = sqrt(mean(err_b^2)), mad_b = median(abs(err_b)), bias_b = mean(err_b),
                       rmse_loga = sqrt(mean(err_la^2)), mad_loga = median(abs(err_la))), by = .(method, n)][order(method, n)]
    ## item-level RMSE over the subsamples of an item: harm rate (share of items less accurate
    ## with the prior than with the baseline) and harm magnitude (size of the RMSE increase)
    per_item <- sim[, .(rmse = sqrt(mean(err_b^2))), by = .(QuestionId, n, method)]
    hw <- dcast(per_item, QuestionId + n ~ method, value.var = "rmse")
    harm <- hw[, .(harm_rate = mean(prediction_as_prior > empirical_only),
                   median_gain = median(empirical_only - prediction_as_prior),
                   harm_rate_5pct = mean(prediction_as_prior > 1.05 * empirical_only),
                   harm_p90 = as.numeric(quantile(pmax(prediction_as_prior - empirical_only, 0), 0.90)),
                   harm_max = max(prediction_as_prior - empirical_only)), by = n]
    item_list[[vn]] <- cbind(prior_variant = vn, hw[, .(QuestionId, n, rmse_prior = prediction_as_prior, rmse_base = empirical_only)])
    diag_prior <- fits[prior_variant == vn, .(conv_fail_prior = mean(conv != 0), bound_prior = mean(bound == 1)), by = n]
    e0 <- summary[method == "empirical_only"][order(n)]
    n_for_rmse <- function(r) { if (r < min(e0$rmse_b) || r > max(e0$rmse_b)) return(NA_real_)
      exp(approx(log(rev(e0$rmse_b)), log(rev(e0$n)), xout = log(r))$y) }
    saved <- summary[method == "prediction_as_prior",
                     .(n, rmse_prior = rmse_b, rmse_empirical = e0$rmse_b, pct_rmse_reduction = 100 * (1 - rmse_b / e0$rmse_b),
                       rmse_loga_prior = rmse_loga, rmse_loga_empirical = e0$rmse_loga, n_equiv = sapply(rmse_b, n_for_rmse))]
    saved[, examinees_saved := n_equiv - n]
    for (extra in list(harm, wide_rmse, diag_base, diag_prior)) saved <- merge(saved, extra, by = "n")
    ## gains relative to the sensitivity baseline
    saved[, `:=`(pct_rmse_reduction_wide = 100 * (1 - rmse_prior / rmse_wide),
                 pct_loga_reduction_wide = 100 * (1 - rmse_loga_prior / rmse_loga_wide))]
    summ_list[[vn]] <- cbind(prior_variant = vn, summary)
    saved_list[[vn]] <- cbind(prior_variant = vn, saved)
  }
  list(summary = rbindlist(summ_list), saved = rbindlist(saved_list), lambda = lam[, .(n, rep, lam_b, lam_la)],
       item = rbindlist(item_list))
}
variants_for <- function(cond)
  switch(cond$variants, all = PRETEST_VARIANTS, core = PRETEST_VARIANTS[c("standard", "eb_t")],
         standard = PRETEST_VARIANTS["standard"], list())
attach_pretest <- function(res, cond, pre) {
  vs <- variants_for(cond)
  if (!length(vs) || is.null(pre)) return(res)
  pr <- run_prior_pretest(res$pred_test, pre, CONFIG, vs)
  res$pretest_summary <- cbind(data.table(condition = cond$name, seed = res$seed), pr$summary)
  res$saved  <- cbind(data.table(condition = cond$name, seed = res$seed), pr$saved)
  res$lambda <- cbind(data.table(condition = cond$name, seed = res$seed), pr$lambda)
  res$item_level <- cbind(data.table(condition = cond$name, seed = res$seed), pr$item)
  res
}

## =============================================================================
## 10. ONE CONDITION IN ONE FOLD; COMBINING FOLDS
## =============================================================================
## returns a LIST of fold results (the main dual-net also returns the derived
## shared-SD ablation, which uses the same predictions with one SD for all items)
run_condition_fold <- function(cond, split, seed, fold) {
  set.seed(seed * 1000 + fold * 10 + 1); torch_manual_seed(seed * 1000 + fold * 10 + 1)
  cfg <- CONFIG
  if (identical(cfg$hidden, "auto")) cfg$hidden <- auto_hidden(length(split$train))
  k <- if (is.na(cond$k)) cfg$k_features else min(cond$k, d - 1)
  out <- list(); base <- list(seed = seed, fold = fold)
  finish <- function(name, method, pred_cal, pred_test, selected, extra = list())
    c(base, list(name = name, method = method, selected = selected,
                 pred_test = data.table(fold = fold, fold_predictions(pred_cal, pred_test, split, cfg))), extra)
  if (cond$method == "mean_only") {      # population prior: training-item mean, no features
    m_b <- mean(Y[split$train, "b"]); m_la <- mean(Y[split$train, "loga"])
    s_b <- sqrt(mean((m_b - Y[split$val, "b"])^2)); s_la <- sqrt(mean((m_la - Y[split$val, "loga"])^2))
    mk <- function(ids) data.table(QuestionId = items$QuestionId[ids], b_hat = m_b, sd_b = s_b, la_hat = m_la, sd_la = s_la)
    out[[1]] <- finish(cond$name, "mean_only", mk(split$cal), mk(split$test), character(0))
  } else if (cond$method == "dualnet") {
    cfg$score_type <- cond$score_type; cfg$w_loga <- cond$w_loga; cfg$k_features <- k
    fit <- run_dualnet(cfg, split, verbose = FALSE)
    pc <- predict_dualnet(fit$op, fit$mask, split$cal); pt <- predict_dualnet(fit$op, fit$mask, split$test)
    ev_val <- mask_eval(fit$op, fit$mask, split$val, cfg); ev_te <- mask_eval(fit$op, fit$mask, split$test, cfg)
    imp <- grad_importance(fit$sel, fit$mask)
    if (isTRUE(cond$drop_one)) imp <- merge(imp, drop_one_importance(fit, cfg, split), by = "feature", all.x = TRUE)
    out[[1]] <- finish(cond$name, "dualnet", pc, pt, feat_cols[fit$mask == 1], list(
      trace = data.table(fold = fold, fit$trace), importance = data.table(fold = fold, imp),
      val_test = data.table(fold = fold, set = c("validation", "test"), nprior_b = c(ev_val$nprior_b, ev_te$nprior_b),
                            nprior_la = c(ev_val$nprior_la, ev_te$nprior_la), k_b = c(ev_val$k_b, ev_te$k_b),
                            k_la = c(ev_val$k_la, ev_te$k_la))))
    if (isTRUE(cond$shared_sd)) {            # ablation: same predictions, one SD for all items
      pv <- predict_dualnet(fit$op, fit$mask, split$val)
      s_b <- sqrt(mean((pv$b_hat - Y[split$val, "b"])^2)); s_la <- sqrt(mean((pv$la_hat - Y[split$val, "loga"])^2))
      out[[2]] <- finish("dualnet_shared_sd", "derived", copy(pc)[, `:=`(sd_b = s_b, sd_la = s_la)],
                         copy(pt)[, `:=`(sd_b = s_b, sd_la = s_la)], feat_cols[fit$mask == 1])
    }
  } else if (cond$method %in% c("nn_all", "dualnet_random")) {
    mask <- if (cond$method == "nn_all") rep(1, d) else random_mask(d, k)
    op <- train_fixed_mask(cfg, split, mask)
    out[[1]] <- finish(cond$name, cond$method, predict_dualnet(op, mask, split$cal), predict_dualnet(op, mask, split$test),
                       feat_cols[mask == 1])
  } else {
    bl <- baseline_predict(cond$method, split, k)
    out[[1]] <- finish(cond$name, cond$method, bl$pred_cal, bl$pred_test, bl$selected,
                       list(importance = data.table(fold = fold, bl$importance)))
  }
  out
}
combine_folds <- function(fr, name, method, seed) {
  pt <- rbindlist(lapply(fr, `[[`, "pred_test"), fill = TRUE)
  m <- pooled_metrics(pt, CONFIG)
  sel <- rbindlist(lapply(fr, function(r) if (length(r$selected))
    data.table(condition = name, seed = seed, fold = r$fold, feature = r$selected)))
  met <- cbind(data.table(condition = name, seed = seed, method = method, n_folds = length(fr),
                          n_selected = mean(vapply(fr, function(r) as.numeric(length(r$selected)), 0))), m)
  if (!is.null(dat$truth) && nrow(sel) && !method %in% c("nn_all", "mean_only")) {
    tp <- sel[, .(tp = sum(feature %in% TRUE_FEATURES), fp = sum(!feature %in% TRUE_FEATURES), f3 = as.numeric("f3" %in% feature)), by = fold]
    met[, `:=`(true_pos = mean(tp$tp), false_pos = mean(tp$fp), f3_rate = mean(tp$f3))]
  }
  getl <- function(nm) rbindlist(lapply(fr, `[[`, nm), fill = TRUE)
  list(name = name, method = method, seed = seed, metrics = met, pred_test = pt, selections = sel,
       trace = getl("trace"), importance = getl("importance"), val_test = getl("val_test"))
}
## feature groups for selection stability
feature_group <- function(f, simulated) {
  if (simulated) return(fcase(f %in% paste0("f", 1:4), "true: difficulty (f1-f4)",
                              f %in% paste0("f", 5:6), "true: discrimination (f5-f6)", default = "noise"))
  fcase(f %in% c("item_type_mc", "n_options", "n_answers", "content_subquestions", "answer_numeric",
                 "answer_log_magnitude"), "Format and answer",
        startsWith(f, "content_"), "Question text",
        startsWith(f, "analysis_"), "Solution text",
        startsWith(f, "kc_"), "Concept hierarchy",
        startsWith(f, "emb_question"), "Question embedding",
        startsWith(f, "emb_analysis"), "Solution embedding", default = "Other")
}
save_detail <- function(res, dir) {
  dir.create(dir, showWarnings = FALSE, recursive = TRUE)
  fwrite(res$metrics, file.path(dir, "prediction_metrics.csv"))
  fwrite(res$pred_test, file.path(dir, "out_of_fold_predictions.csv"))
  if (nrow(res$importance)) fwrite(res$importance, file.path(dir, "feature_importance_by_fold.csv"))
  if (nrow(res$trace)) fwrite(res$trace, file.path(dir, "search_trace.csv"))
  if (!is.null(res$pretest_summary)) fwrite(res$pretest_summary, file.path(dir, "pretest_summary.csv"))
}
## ---- parallel worker (one condition in one fold) ----
worker_run_fold <- function(task, payload, seed) {
  torch_set_num_threads(1); define_models()
  list2env(list(X = payload$X, Y = payload$Y, items = payload$items, feat_cols = payload$feat_cols,
                d = ncol(payload$X), dat = list(truth = payload$truth), N_CORES = 1,
                tX = torch_tensor(payload$X, dtype = torch_float()), tY = torch_tensor(payload$Y, dtype = torch_float()),
                tS1b = torch_tensor(payload$items$s1_b, dtype = torch_float()),
                tS1l = torch_tensor(payload$items$s1_la, dtype = torch_float())), envir = .GlobalEnv)
  cond <- payload$grid[task$ci]
  tryCatch(run_condition_fold(cond, payload$splits[[task$fold]], seed, task$fold),
           error = function(e) list(list(name = cond$name, seed = seed, fold = task$fold, error = conditionMessage(e))))
}
par_fold_task <- function(task, payload, seed) worker_run_fold(task, payload, seed)

## =============================================================================
## 11. STUDY RUNNER (one simulation cell or one empirical sample)
## =============================================================================
run_study <- function(study, settings, grid, seeds) {
  cat(sprintf("\n\n==================== %s ====================\n", study))
  CONFIG <<- modifyList(BASE_CONFIG, settings)
  od <- CONFIG$out_dir; dir.create(od, showWarnings = FALSE, recursive = TRUE)
  clusterExport(cl, "CONFIG")
  t0 <- Sys.time(); design <- list(); split_counts <- list()
  if (!CONFIG$use_simulated) {
    set.seed(seeds[1])
    real <- load_csv_dataset(CONFIG)
    prepare_dataset(real, CONFIG); clusterExport(cl, "PERSON_LL")
    fwrite(data.table(sample = study, items = nrow(items), features = length(feat_cols),
                      persons = uniqueN(dat$responses$UserId), responses = nrow(dat$responses),
                      pool_persons = length(ref$pool_persons), b_mean = mean(items$b_ref), b_sd = sd(items$b_ref),
                      a_median = median(items$a_ref)), file.path(od, "dataset_description.csv"))
    fwrite(items[, .(QuestionId, a_ref, b_ref)], file.path(od, "reference_item_parameters.csv"))
  }
  n_feat_now <- if (CONFIG$use_simulated) CONFIG$n_feat else length(feat_cols)
  grid <- grid[!(method == "lasso_int" & n_feat_now > LASSO_INT_MAX_P)]
  grid <- grid[is.na(k) | k < n_feat_now]
  results <- list()
  for (seed in seeds) {
    stamp("%s | replication %d of %d: start", study, which(seeds == seed), length(seeds))
    set.seed(seed); torch_manual_seed(seed)
    if (CONFIG$use_simulated) {
      simdat <- simulate_data(CONFIG); stamp("  data simulated; reference calibration")
      design[[length(design) + 1]] <- data.table(study = study, seed = seed,
                                                 r2_ceiling_b = simdat$r2_ceiling[["b"]], r2_ceiling_loga = simdat$r2_ceiling[["loga"]])
      prepare_dataset(simdat, CONFIG); clusterExport(cl, "PERSON_LL")
    }
    splits <- make_splits(nrow(items), CONFIG)
    test_all <- sort(unique(unlist(lapply(splits, `[[`, "test"))))
    pre <- NULL; n_pretest <- 0
    set_size <- function(nm) mean(vapply(splits, function(sp) as.numeric(length(sp[[nm]])), numeric(1)))
    if (any(grid$variants != "none")) {
      set.seed(seed * 100 + 7)
      qids <- choose_pretest_items(test_all, CONFIG)
      cat(sprintf("Pretest: %d items, n = %s, %d subsamples each\n", length(qids), paste(CONFIG$pretest_sizes, collapse = "/"), CONFIG$pretest_reps))
      pre <- precompute_pretest(qids, CONFIG, seed); stamp("  baseline pretest calibrations done")
      n_pretest <- length(qids)
    }
    ## items per set (mean over folds), anchor items and pretest items of this replication
    split_counts[[length(split_counts) + 1]] <- data.table(study = study, seed = seed, items = nrow(items),
      anchor_items = sum(items$core), train = set_size("train"), validation = set_size("val"),
      calibration = set_size("cal"), test = set_size("test"), pretest_items = n_pretest)
    run_rows <- which(grid$method != "derived")
    tasks <- unlist(lapply(run_rows, function(ci) lapply(seq_along(splits), function(f) list(ci = ci, fold = f))), recursive = FALSE)
    payload <- list(X = X, Y = Y, items = items, feat_cols = feat_cols, truth = dat$truth, splits = splits, grid = grid)
    stamp("  training %d conditions x %d folds = %d tasks on %d cores", length(run_rows), length(splits), length(tasks), N_CORES)
    fold_res <- unlist(parLapplyLB(cl, tasks, par_fold_task, payload = payload, seed = seed), recursive = FALSE)
    errs <- Filter(function(r) !is.null(r$error), fold_res)
    for (e in errs) cat(sprintf("  ERROR %s fold %s: %s\n", e$name, e$fold, e$error))
    fold_res <- Filter(function(r) is.null(r$error), fold_res)
    stamp("  training done; evaluating conditions and prior-based pretest calibration")
    for (ci in seq_len(nrow(grid))) {
      fr <- Filter(function(r) identical(r$name, grid$name[ci]), fold_res)
      if (length(fr) < length(splits)) next
      res <- combine_folds(fr, grid$name[ci], grid$method[ci], seed)
      res <- attach_pretest(res, grid[ci], pre)
      if (grid$variants[ci] != "none") stamp("    condition %d/%d (%s): pretest priors done", ci, nrow(grid), grid$name[ci])
      results[[length(results) + 1]] <- res
      if (seed == seeds[1]) save_detail(res, file.path(od, "detail", sprintf("%s_rep%s", res$name, seed)))
    }
    progress_tick(study, sprintf("%s replication %d/%d done (study time %s)", study, which(seeds == seed), length(seeds),
                                 fmt_dur(as.numeric(difftime(Sys.time(), t0, units = "secs")))))
  }
  ## ---- aggregation ----
  design <- rbindlist(design)
  bind <- function(nm) rbindlist(lapply(results, `[[`, nm), fill = TRUE)
  metrics_all <- bind("metrics"); saved_all <- bind("saved"); sel_all <- bind("selections"); lambda_all <- bind("lambda")
  val_all <- rbindlist(lapply(results, function(r) if (nrow(r$val_test)) data.table(condition = r$name, seed = r$seed, r$val_test)), fill = TRUE)
  fwrite(metrics_all, file.path(od, "all_prediction_metrics.csv")); fwrite(saved_all, file.path(od, "all_pretest_savings.csv"))
  fwrite(sel_all, file.path(od, "all_selected_features.csv")); fwrite(lambda_all, file.path(od, "all_eb_lambda.csv"))
  fwrite(val_all, file.path(od, "all_val_vs_test.csv"))
  item_all <- bind("item_level")
  if (nrow(item_all)) fwrite(item_all, file.path(od, "all_pretest_item_level.csv"))
  fwrite(rbindlist(split_counts), file.path(od, "split_counts.csv"))
  if (nrow(design)) fwrite(design, file.path(od, "design_r2_ceilings.csv"))
  num <- names(metrics_all)[sapply(metrics_all, is.numeric) & !names(metrics_all) %in% c("seed", "n_folds")]
  agg <- metrics_all[, c(lapply(.SD, mean, na.rm = TRUE),
                         setNames(lapply(.SD, sd, na.rm = TRUE), paste0(names(.SD), "_sd")),
                         setNames(lapply(.SD, function(x) sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x)))), paste0(names(.SD), "_mcse")),
                         list(n_reps = .N)), by = condition, .SDcols = num]
  fwrite(agg, file.path(od, "summary_prediction_metrics.csv"))
  if (nrow(saved_all)) {
    aggs <- saved_all[, .(pct_rmse_reduction = mean(pct_rmse_reduction), pct_sd = sd(pct_rmse_reduction),
                          pct_mcse = sd(pct_rmse_reduction) / sqrt(.N), harm_rate = mean(harm_rate),
                          rmse_prior = mean(rmse_prior), rmse_empirical = mean(rmse_empirical),
                          rmse_loga_prior = mean(rmse_loga_prior), rmse_loga_empirical = mean(rmse_loga_empirical),
                          median_gain = mean(median_gain), harm_rate_5pct = mean(harm_rate_5pct),
                          harm_p90 = mean(harm_p90), harm_max = max(harm_max),
                          conv_fail_base = mean(conv_fail_base), bound_base = mean(bound_base),
                          hess_fail_base = mean(hess_fail_base), conv_fail_prior = mean(conv_fail_prior),
                          bound_prior = mean(bound_prior), n_reps = .N),
                      by = .(condition, prior_variant, n)]
    fwrite(aggs, file.path(od, "summary_pretest_savings.csv"))
  }
  if (nrow(sel_all)) {
    n_fits <- length(seeds) * max(1, CONFIG$cv_folds)
    fwrite(sel_all[, .(selection_rate = .N / n_fits), by = .(condition, feature)][order(condition, -selection_rate)],
           file.path(od, "selection_stability.csv"))
    sel_all[, group := feature_group(feature, CONFIG$use_simulated)]
    g <- unique(sel_all[, .(condition, seed, fold, group)])[, .(selection_rate = .N / n_fits), by = .(condition, group)]
    fwrite(g, file.path(od, "selection_stability_by_group.csv"))
  }
  cell <- as.data.table(CONFIG[intersect(names(CONFIG), c("bank", "relation", "n_feat", "signal", "hetero", "feature_type",
                                                          "resp_per_item", "use_simulated", "train_frac"))])
  fwrite(cbind(study = study, cell), file.path(od, "cell_settings.csv"))
  saveRDS(list(config = CONFIG, grid = grid, seeds = seeds, completed = Sys.time()), file.path(od, "run_info.rds"))
  cat(sprintf("[%s] finished in %.1f min\n", study, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  invisible(TRUE)
}
run_or_skip <- function(study, settings, grid, seeds) {
  od <- settings$out_dir
  if (SKIP_COMPLETED && file.exists(file.path(od, "run_info.rds"))) {
    cat(sprintf("\n%s: already completed -- skipped.\n", study)); note_status(study, "SKIPPED (completed)", od)
    progress_finish(study); progress_report(paste(study, "skipped (completed earlier)")); return(invisible())
  }
  r <- tryCatch(run_study(study, settings, grid, seeds), error = function(e) e)
  progress_finish(study)
  if (inherits(r, "error")) { cat(sprintf("\n*** %s FAILED: %s\n", study, conditionMessage(r))); note_status(study, "FAILED", conditionMessage(r)) }
  else note_status(study, "DONE", od)
}
## settings of a simulation cell
sim_settings <- function(name, cell, reference = FALSE) {
  s <- modifyList(REF_CELL, cell)
  sizes <- if (reference) REF_PRETEST_SIZES else OTHER_PRETEST_SIZES; sizes <- sizes[3 * sizes <= s$resp_per_item]
  c(s, list(use_simulated = TRUE, pretest_sizes = sizes, out_dir = file.path(DIR_SIM, name)))
}
## number of replications from the pilot's Monte Carlo variability
determine_reps <- function(pilot_dir) {
  f <- file.path(DIR_SIM, "replications_decision.csv")
  if (file.exists(f)) return(fread(f)$R_final)
  m <- fread(file.path(pilot_dir, "all_prediction_metrics.csv"))
  s <- fread(file.path(pilot_dir, "all_pretest_savings.csv"))
  dn <- m[condition == "dualnet_decision", .(seed, r2_dn = r2_b)]; rf <- m[condition == "random_forest", .(seed, r2_rf = r2_b)]
  dd <- merge(dn, rf, by = "seed")[, diff := r2_dn - r2_rf]
  sd_r2 <- sd(dn$r2_dn); sd_diff <- sd(dd$diff)
  s0 <- s[prior_variant == "standard" & n == min(n)]
  sd_pct <- sd(s0[condition == "dualnet_decision", pct_rmse_reduction])
  fc <- merge(s0[condition == "dualnet_decision", .(seed, a = pct_rmse_reduction)],
              s0[condition == "population_prior", .(seed, p = pct_rmse_reduction)], by = "seed")
  sd_fc <- sd(fc$a - fc$p)
  req <- ceiling(max((sd_r2 / MCSE_TARGET_R2)^2, (sd_diff / MCSE_TARGET_R2)^2, (sd_pct / MCSE_TARGET_PCT)^2,
                     (sd_fc / MCSE_TARGET_PCT)^2, na.rm = TRUE))
  R <- min(MAX_REPS, max(MIN_REPS, req))
  fwrite(data.table(sd_r2 = sd_r2, sd_diff_r2 = sd_diff, sd_pct = sd_pct, sd_feature_contribution = sd_fc,
                    R_required = req, R_final = R), f)
  cat(sprintf("Pilot: SD(R2) = %.4f, SD(diff) = %.4f, SD(%%red) = %.2f, SD(feature contribution) = %.2f -> required R = %d, used R = %d\n",
              sd_r2, sd_diff, sd_pct, sd_fc, req, R))
  R
}

## =============================================================================
## 12. RUN EVERYTHING
## =============================================================================
if (!ONLY_OUTPUTS && RUN_PREP) {
  stamp("XES3G5M preparation / sample definition (skipped where outputs exist)")
  if (FORCE_PREP || !file.exists(file.path(DATA_DIR, "responses_all.csv"))) {
    ok <- tryCatch(prepare_xes(), error = function(e) e)
    if (inherits(ok, "error")) { note_status("XES3G5M preparation", "FAILED", conditionMessage(ok)); RUN_EMPIRICAL <- FALSE
    } else note_status("XES3G5M preparation", "DONE", DATA_DIR)
  }
  samples_complete <- function() {      # all candidate samples required by the protocol exist
    fd <- file.path(DATA_DIR, "sample_decision.csv"); fs <- file.path(DATA_DIR, "source_diagnostics.csv")
    if (!file.exists(fd) || !file.exists(fs)) return(FALSE)
    d <- fread(fd); sr <- fread(fs)
    need <- c("fillin_full", "mc", paste0("fillin_", sr[source != "difficulty" & R2 >= SOURCE_MIN_R2, source]))
    all(need %in% d$sample) && all(file.exists(file.path(d$dir, "responses.csv")))
  }
  if (RUN_EMPIRICAL && (FORCE_PREP || !samples_complete())) {
    ok <- tryCatch(define_samples(), error = function(e) e)
    if (inherits(ok, "error")) { note_status("Sample definition", "FAILED", conditionMessage(ok)); RUN_EMPIRICAL <- FALSE
    } else note_status("Sample definition", "DONE", file.path(DATA_DIR, "sample_decision.csv"))
  }
}
emp_settings <- function(sample_dir, out, train_frac = 1)
  list(use_simulated = FALSE, csv_responses = file.path(sample_dir, "responses.csv"),
       csv_items = file.path(sample_dir, "item_features.csv"), ref_mode = "anchor", min_responses = EMP_MIN_RESP,
       pretest_sizes = EMP_PRETEST_SIZES, train_frac = train_frac, out_dir = file.path(DIR_EMP, out))
if (!ONLY_OUTPUTS && (RUN_SIMULATION || RUN_EMPIRICAL)) {
  ## ---- progress plan ----
  folds <- BASE_CONFIG$cv_folds; prr <- BASE_CONFIG$pretest_reps; pri <- BASE_CONFIG$pretest_items
  SIM_STUDIES <- character(0)
  if (RUN_SIMULATION) {
    progress_add("sim_pilot", PILOT_REPS, study_weight(SIM_GRID_CORE, REF_CELL$bank, folds, OTHER_PRETEST_SIZES, prr, pri))
    progress_add("sim_ref", MIN_REPS, study_weight(SIM_GRID_FULL, REF_CELL$bank, folds, REF_PRETEST_SIZES, prr, pri))
    for (nb in CORE_BANKS) for (rl in CORE_RELATIONS) if (!(nb == REF_CELL$bank && rl == REF_CELL$relation))
      progress_add(sprintf("sim_n%d_%s_p%d", nb, rl, REF_CELL$n_feat), MIN_REPS,
                   study_weight(SIM_GRID_CORE, nb, folds, OTHER_PRETEST_SIZES, prr, pri))
    for (p in NOISE_NFEAT) progress_add(sprintf("sim_noise_p%d", p), MIN_REPS,
                                        study_weight(SIM_GRID_CORE, REF_CELL$bank, folds, OTHER_PRETEST_SIZES, prr, pri) * (0.5 + p / 120))
    progress_add(sprintf("sim_noise_n%d_p%d", NOISE_SMALL_BANK$bank, NOISE_SMALL_BANK$n_feat), MIN_REPS,
                 study_weight(SIM_GRID_CORE, NOISE_SMALL_BANK$bank, folds, OTHER_PRETEST_SIZES, prr, pri) * (0.5 + NOISE_SMALL_BANK$n_feat / 120))
    for (ex in names(EXTENSIONS)) progress_add(paste0("sim_ext_", ex), MIN_REPS,
                                               study_weight(SIM_GRID_CORE, REF_CELL$bank, folds, OTHER_PRETEST_SIZES, prr, pri))
    for (nb in SIM_TRAIN_CONTROL) progress_add(sprintf("sim_ctrl_train%04d", nb), MIN_REPS,
                                               study_weight(SIM_GRID_CORE, nb, folds, OTHER_PRETEST_SIZES, prr, pri))
    SIM_STUDIES <- setdiff(PROG$plan$study, "sim_pilot")
  }
  if (RUN_EMPIRICAL && file.exists(file.path(DATA_DIR, "sample_decision.csv"))) {
    dec0 <- fread(file.path(DATA_DIR, "sample_decision.csv"))
    for (i in seq_len(nrow(dec0))) {
      prim <- dec0$role[i] == "primary"
      progress_add(paste0("xes3g5m_", dec0$sample[i]), if (prim) length(EMP_SEEDS_PRIMARY) else length(EMP_SEEDS_SENS),
                   study_weight(if (prim) EMP_GRID_FULL else EMP_GRID_SENS, dec0$items[i], folds, EMP_PRETEST_SIZES, prr, pri))
      if (prim) for (tf in EMP_TRAIN_FRACS)
        progress_add(sprintf("xes3g5m_%s_train%02d", dec0$sample[i], round(100 * tf)), length(EMP_SEEDS_SENS),
                     study_weight(EMP_GRID_CURVE, dec0$items[i] * tf, folds, EMP_PRETEST_SIZES, prr, pri))
    }
  }
  if (file.exists(file.path(DIR_SIM, "replications_decision.csv"))) progress_set_reps(SIM_STUDIES, fread(file.path(DIR_SIM, "replications_decision.csv"))$R_final)
  stamp("Progress plan: %d studies", nrow(PROG$plan)); progress_report("start")

  if (exists("cl")) try(stopCluster(cl), silent = TRUE)
  cl <- makePSOCKcluster(N_CORES, outfile = file.path(ROOT_OUT, "worker_log.txt"))
  invisible(clusterEvalQ(cl, suppressPackageStartupMessages({ library(data.table); library(torch) })))
  clusterExport(cl, c("BASE_CONFIG", "CONFIG", "TRUE_FEATURES", "N_CORES", "GRID", "LOG_PRIOR", "ROBUST_DF",
                      "PAR_LOWER", "PAR_UPPER", "BASELINE_WIDE",
                      "GB_DEPTHS", "GB_ETA", "GB_MAX_ROUNDS", "GB_EARLY_STOP",
                      "item_loglik_grid", "normalise_rows", "prior_penalty", "neg_log_post_marg", "calibrate_marg",
                      "loo_weights", "ref_worker", "pt_worker_empirical", "pt_worker_prior", "define_models", "gaussian_nll",
                      "clone_state", "random_mask", "mask_batch", "mask_eval", "score_mask", "train_operator", "train_selector",
                      "propose_swap", "run_dualnet", "predict_dualnet", "grad_importance", "drop_one_importance",
                      "train_fixed_mask", "auto_hidden", "baseline_predict", "conformal_factor", "fold_predictions",
                      "pooled_metrics", "run_condition_fold", "worker_run_fold", "par_fold_task"))
  tryCatch({
    if (RUN_SIMULATION) {
      pilot <- sim_settings("sim_pilot", list())
      run_or_skip("sim_pilot", pilot, SIM_GRID_CORE, seq_len(PILOT_REPS))
      R <- if (file.exists(file.path(pilot$out_dir, "all_prediction_metrics.csv"))) determine_reps(pilot$out_dir) else MIN_REPS
      SIM_SEEDS <- seq_len(R)
      progress_set_reps(SIM_STUDIES, R); progress_report(sprintf("replications per simulation condition set to %d", R))
      run_or_skip("sim_ref", sim_settings("sim_ref", list(), reference = TRUE), SIM_GRID_FULL, SIM_SEEDS)
      for (nb in CORE_BANKS) for (rl in CORE_RELATIONS) {
        if (nb == REF_CELL$bank && rl == REF_CELL$relation) next
        nm <- sprintf("sim_n%d_%s_p%d", nb, rl, REF_CELL$n_feat)
        run_or_skip(nm, sim_settings(nm, list(bank = nb, relation = rl)), SIM_GRID_CORE, SIM_SEEDS)
      }
      for (p in NOISE_NFEAT) {
        nm <- sprintf("sim_noise_p%d", p)
        run_or_skip(nm, sim_settings(nm, list(n_feat = p)), SIM_GRID_CORE, SIM_SEEDS)
      }
      nm <- sprintf("sim_noise_n%d_p%d", NOISE_SMALL_BANK$bank, NOISE_SMALL_BANK$n_feat)
      run_or_skip(nm, sim_settings(nm, NOISE_SMALL_BANK), SIM_GRID_CORE, SIM_SEEDS)
      for (ex in names(EXTENSIONS)) {
        nm <- paste0("sim_ext_", ex)
        run_or_skip(nm, sim_settings(nm, EXTENSIONS[[ex]]), SIM_GRID_CORE, SIM_SEEDS)
      }
      for (nb in SIM_TRAIN_CONTROL) {        # training-size control at the reference bank
        nm <- sprintf("sim_ctrl_train%04d", nb)
        run_or_skip(nm, sim_settings(nm, list(train_frac = nb / REF_CELL$bank)), SIM_GRID_CORE, SIM_SEEDS)
      }
    }
    if (RUN_EMPIRICAL && file.exists(file.path(DATA_DIR, "sample_decision.csv"))) {
      dec <- fread(file.path(DATA_DIR, "sample_decision.csv"))
      for (i in order(dec$role != "primary")) {            # primary sample first
        prim <- dec$role[i] == "primary"; nm <- paste0("xes3g5m_", dec$sample[i])
        run_or_skip(nm, emp_settings(dec$dir[i], nm), if (prim) EMP_GRID_FULL else EMP_GRID_SENS,
                    if (prim) EMP_SEEDS_PRIMARY else EMP_SEEDS_SENS)
        if (prim) for (tf in EMP_TRAIN_FRACS) {
          nm2 <- sprintf("%s_train%02d", nm, round(100 * tf))
          run_or_skip(nm2, emp_settings(dec$dir[i], nm2, tf), EMP_GRID_CURVE, EMP_SEEDS_SENS)
        }
      }
    }
  }, finally = { try(stopCluster(cl), silent = TRUE) })
  cat(sprintf("\nAnalyses finished in %s.\n", fmt_dur(as.numeric(difftime(Sys.time(), t_all, units = "secs")))))
}

## =============================================================================
## 13. TABLES AND FIGURES (from saved results only)
## =============================================================================
cat("\n==================== TABLES AND FIGURES ====================\n")
PRED_LAB <- c(population_prior = "Population prior (no features)", lasso = "Lasso",
              lasso_interactions = "Lasso + interactions", random_forest = "Random forest", gradient_boosting = "Gradient boosting",
              nn_all_features = "Neural network, all features", dualnet_decision = "Dual-network selection",
              dualnet_accuracy = "Dual-network selection (accuracy score)", dualnet_shared_sd = "Dual-network, shared SD",
              dualnet_random_subset = "Random feature subset", dualnet_decision_w0 = "Dual-network, w = 0",
              dualnet_decision_w1 = "Dual-network, w = 1")
FEATURE_PRED <- c("lasso", "lasso_interactions", "random_forest", "gradient_boosting", "nn_all_features", "dualnet_decision")
ALL_PRED <- c("population_prior", FEATURE_PRED)
plab <- function(x) { o <- PRED_LAB[x]; ks <- is.na(o) & grepl("_k[0-9]+$", x)
  o[ks] <- paste0("Dual-network, k = ", sub(".*_k", "", x[ks])); o[is.na(o)] <- x[is.na(o)]; unname(o) }
COLS <- c("Population prior (no features)" = "grey45", "Lasso" = "#7570b3", "Lasso + interactions" = "#e7298a",
          "Random forest" = "#d95f02", "Gradient boosting" = "#a6761d", "Neural network, all features" = "#e6ab02", "Dual-network selection" = "#1b9e77",
          "Dual-network, shared SD" = "#a6d854", "Random feature subset" = "#b3b3b3",
          "Dual-network selection (accuracy score)" = "#66a61e")
VARIANT_LAB <- c(standard = "Conformal normal", b_only = "Difficulty-only", robust_t = "Student-t",
                 eb = "Empirical-Bayes normal", eb_t = "Empirical-Bayes Student-t")
COND_LAB <- c(sim_ref = "Reference (3,000 items, nonlinear, 60 features)", sim_ext_heteroscedastic = "Heteroscedastic residuals",
              sim_ext_signal_weak = "Weak signal", sim_ext_coarse_features = "Coarsened features",
              sim_noise_p20 = "3,000 items, 20 features", sim_noise_p200 = "3,000 items, 200 features",
              sim_noise_n500_p200 = "500 items, 200 features")
clab <- function(x) { o <- COND_LAB[x]; m <- is.na(o) & grepl("^sim_n[0-9]+_", x)
  o[m] <- sub("^sim_n([0-9]+)_([a-z]+)_p([0-9]+)$", "\\1 items, \\2, \\3 features", x[m])
  k <- is.na(o) & grepl("^sim_ctrl_train[0-9]+$", x)
  o[k] <- sprintf("Reference bank, training set of a %d-item bank", as.integer(sub("^sim_ctrl_train", "", x[k])))
  o[is.na(o)] <- x[is.na(o)]; unname(o) }
theme_paper <- function(base = 15) theme_bw(base_size = base) +
  theme(panel.grid.minor = element_blank(), strip.background = element_rect(fill = "grey95"),
        legend.position = "bottom", plot.title.position = "plot")
save_fig <- function(p, name, w = 13, h = 7.5) {
  ggsave(file.path(DIR_FIG, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white"); cat("  figure", name, "\n") }
fmt <- function(m, s, d = 3) ifelse(is.na(m), "", ifelse(is.na(s), formatC(m, d, format = "f"), sprintf(paste0("%.", d, "f (%.", d, "f)"), m, s)))
fmt_ci <- function(m, lo, hi, d = 1) ifelse(is.na(m), "", sprintf(paste0("%.", d, "f [%.", d, "f, %.", d, "f]"), m, lo, hi))
safe <- function(label, expr) tryCatch(expr, error = function(e) message("  (skipped ", label, ": ", conditionMessage(e), ")"))
ci_summary <- function(d, by) d[, .(m = mean(v), lo = mean(v) - qt(.975, max(.N - 1, 1)) * sd(v) / sqrt(.N),
                                    hi = mean(v) + qt(.975, max(.N - 1, 1)) * sd(v) / sqrt(.N), ahead = sum(v > 0), R = .N), by = by]
to_md <- function(dt, title, note = NULL) {
  dt <- as.data.frame(dt)
  for (j in seq_along(dt)) { if (is.numeric(dt[[j]])) dt[[j]] <- ifelse(is.na(dt[[j]]), "", format(round(dt[[j]], 3), trim = TRUE))
    dt[[j]] <- gsub("\\|", "/", as.character(dt[[j]])) }
  c(paste0("**", title, "**"), "", paste0("| ", paste(gsub("\\|", "/", names(dt)), collapse = " | "), " |"),
    paste0("|", paste(rep("---", ncol(dt)), collapse = "|"), "|"),
    if (nrow(dt)) apply(dt, 1, function(r) paste0("| ", paste(r, collapse = " | "), " |")),
    if (!is.null(note)) c("", paste0("*Note.* ", note)), "")
}
TABLES <- list()
add_table <- function(id, title, dt, note = NULL) {
  if (is.null(dt) || !nrow(dt)) return(invisible())
  TABLES[[id]] <<- list(title = title, dt = as.data.table(dt), note = note)
  writeLines(to_md(dt, paste(id, title, sep = ". "), note), file.path(DIR_TAB, paste0(id, ".md"))); cat("  table", id, "\n")
}
read_dirs <- function(base, file, exclude = "sim_pilot") {
  ds <- setdiff(list.dirs(base, full.names = FALSE, recursive = FALSE), exclude)
  rbindlist(lapply(ds, function(s) { f <- file.path(base, s, file); if (file.exists(f)) fread(f)[, study := s] }), fill = TRUE)
}
cells  <- read_dirs(DIR_SIM, "cell_settings.csv")
s_summ <- read_dirs(DIR_SIM, "summary_prediction_metrics.csv"); s_seed <- read_dirs(DIR_SIM, "all_prediction_metrics.csv")
s_sav  <- read_dirs(DIR_SIM, "summary_pretest_savings.csv");   s_savs <- read_dirs(DIR_SIM, "all_pretest_savings.csv")
s_des  <- read_dirs(DIR_SIM, "design_r2_ceilings.csv");        s_lam  <- read_dirs(DIR_SIM, "all_eb_lambda.csv")
e_summ <- read_dirs(DIR_EMP, "summary_prediction_metrics.csv"); e_seed <- read_dirs(DIR_EMP, "all_prediction_metrics.csv")
e_sav  <- read_dirs(DIR_EMP, "summary_pretest_savings.csv");   e_savs <- read_dirs(DIR_EMP, "all_pretest_savings.csv")
e_lam  <- read_dirs(DIR_EMP, "all_eb_lambda.csv");             e_grp  <- read_dirs(DIR_EMP, "selection_stability_by_group.csv")
e_desc <- read_dirs(DIR_EMP, "dataset_description.csv")
dec <- if (file.exists(file.path(DATA_DIR, "sample_decision.csv"))) fread(file.path(DATA_DIR, "sample_decision.csv")) else data.table(sample = character(), role = character())
dict <- if (file.exists(file.path(DATA_DIR, "feature_dictionary.csv"))) fread(file.path(DATA_DIR, "feature_dictionary.csv"), encoding = "UTF-8") else data.table()
EMP_PRIMARY <- if (nrow(dec)) paste0("xes3g5m_", dec[role == "primary", sample]) else NA_character_
EMP_SAMPLES <- if (nrow(dec)) paste0("xes3g5m_", dec$sample) else character(0)
SLAB <- function(x) { o <- x; for (i in seq_along(x)) {
  sm <- sub("^xes3g5m_", "", x[i]); r <- dec[sample == sm, role]
  o[i] <- if (length(r)) sprintf("XES3G5M %s (%s)", gsub("_", " ", sm), r) else if (x[i] == "sim_ref") "Simulation (reference)" else x[i] }; o }
core_cells <- if (nrow(cells)) cells[grepl("^sim_n[0-9]|^sim_ref$", study)] else data.table()
## feature contribution: gain of a feature-based prior minus gain of the population prior, paired by
## replication (benchmark-relative contrast of the complete feature-based prior; not a causal decomposition)
feature_contrib <- function(savs, variant = "standard") {
  x <- savs[prior_variant == variant]
  p <- x[condition == "population_prior", .(study, seed, n, pop = pct_rmse_reduction)]
  d <- merge(x[condition != "population_prior", .(study, seed, n, condition, v = pct_rmse_reduction)], p, by = c("study", "seed", "n"))
  d[, v := v - pop]; ci_summary(d, c("study", "condition", "n"))
}
paired_diff <- function(m, a, b, value) {
  x <- m[condition == a, .(study, seed, va = get(value))]; y <- m[condition == b, .(study, seed, vb = get(value))]
  d <- merge(x, y, by = c("study", "seed"))[, v := va - vb]; ci_summary(d, "study")[, contrast := paste(plab(a), "minus", plab(b))]
}
feat_label <- function(f) {
  out <- f
  m3 <- grepl("^kc_level[123]_l[123]_[0-9]+$", f); code <- toupper(sub("^kc_level[123]_", "", f[m3]))
  if (nrow(dict) && any(m3)) out[m3] <- paste0("Concept: ", dict$label_en[match(code, dict$code)])
  ma <- grepl("^kc_any_l1_[0-9]+$", f); ca <- toupper(sub("^kc_any_", "", f[ma]))
  if (nrow(dict) && any(ma)) out[ma] <- paste0("Any route in: ", dict$label_en[match(ca, dict$code)])
  out
}
FC_SIM <- if (nrow(s_savs)) feature_contrib(s_savs) else data.table()
FC_EMP <- if (nrow(e_savs)) feature_contrib(e_savs) else data.table()

## ============================== TABLES ==============================
cat("\nTables\n")
safe("Table 1", {
  des <- s_des[, .(r2_ceiling_b = mean(r2_ceiling_b), r2_ceiling_loga = mean(r2_ceiling_loga), R = .N), by = study]
  t1 <- merge(cells, des, by = "study")[order(-grepl("ref", study), bank, relation, n_feat)]
  add_table("Table_1", "Simulation conditions, R2 ceilings and replications",
            t1[, .(Condition = clab(study), `Bank size` = bank, Relation = relation, Features = n_feat, Signal = signal,
                   Heteroscedastic = hetero, `Feature type` = feature_type, `R2 ceiling b` = round(r2_ceiling_b, 2),
                   `R2 ceiling log a` = round(r2_ceiling_loga, 2), Replications = R)],
            "Six candidate features generate the parameters; about 1,200 responses per item; R chosen from the pilot so that Monte Carlo SEs meet the targets.")
})
safe("Table 2", {
  dims <- fread(file.path(DATA_DIR, "dimensionality_checks.csv")); src <- fread(file.path(DATA_DIR, "source_diagnostics.csv"))
  add_table("Table_2a", "XES3G5M dimensionality checks (1- vs 2-factor 2PL, most answered items)",
            dims[, .(Sample = sample, Students = students, Items = items, `BIC 1F` = round(BIC_1f), `BIC 2F` = round(BIC_2f),
                     `BIC difference` = round(BIC_1f - BIC_2f), `BIC gain (%)` = round(dBIC_pct, 2),
                     `Factor correlation` = round(factor_cor, 2),
                     `2F converged` = ifelse(converged, "yes", "no"))],
            "Two-factor solutions rotated obliquely (oblimin). BIC difference = one-factor minus two-factor BIC; BIC gain = that difference as a percentage of the one-factor BIC. A two-factor model that reached the EM cycle limit did not converge, and its indices are inconclusive.")
  add_table("Table_2b", "Fill-in second factor: variance of its loadings explained by each candidate source",
            src[, .(Source = variable, R2 = round(R2, 3))])
  t2c <- merge(dec, e_desc[, .(sample = sub("^xes3g5m_", "", study), persons, b_mean, b_sd, a_median)], by = "sample", all.x = TRUE)
  add_table("Table_2c", "XES3G5M analysis samples (pre-specified decision rules)",
            t2c[order(role != "primary"), .(Sample = sample, Role = role, Items = items, Responses = responses, Persons = persons,
                    `Mean b (SD)` = sprintf("%.2f (%.2f)", b_mean, b_sd), `Median a` = round(a_median, 2), Reason = reason)])
})
gain_table <- function(sv, st) {
  x <- sv[study == st & prior_variant == "standard" & condition %in% c(ALL_PRED, "dualnet_shared_sd")]
  w <- dcast(x, condition ~ n, value.var = "pct_rmse_reduction")[order(match(condition, c(ALL_PRED, "dualnet_shared_sd")))]
  for (cc in setdiff(names(w), "condition")) set(w, j = cc, value = sprintf("%.1f", w[[cc]]))
  setnames(w, c("condition", setdiff(names(w), "condition")), c("Predictor", paste0("n = ", setdiff(names(w), "condition"))))
  w[, Predictor := plab(Predictor)]
}
safe("Table 3", {
  add_table("Table_3a", "RQ1: % reduction in calibration RMSE of difficulty vs the weak-prior baseline, reference condition (conformal normal prior)",
            gain_table(s_sav, "sim_ref"), "Population prior: mean and SD of training items, no item features.")
  add_table("Table_3b", "RQ1: % reduction in calibration RMSE of difficulty, XES3G5M primary sample (conformal normal prior)", gain_table(e_sav, EMP_PRIMARY))
})
safe("Table 4", {
  ns <- sort(unique(FC_SIM$n)); n_use <- c(min(ns), max(ns))
  t4 <- merge(FC_SIM[condition %in% FEATURE_PRED & n %in% n_use], cells[, .(study, bank, relation, n_feat)], by = "study")
  pop <- s_sav[condition == "population_prior" & prior_variant == "standard" & n %in% n_use, .(study, n, pop = pct_rmse_reduction)]
  t4 <- merge(t4, pop, by = c("study", "n"))
  add_table("Table_4", "RQ2-RQ3: population-prior gain and feature contribution by simulation condition (percentage points, mean [95% Monte Carlo interval], replications with a positive value)",
            t4[order(-grepl("ref", study), bank, relation, n_feat, n, match(condition, FEATURE_PRED)),
               .(Condition = clab(study), n, `Population prior gain` = sprintf("%.1f", pop), Predictor = plab(condition),
                 `Feature contribution` = fmt_ci(m, lo, hi), Positive = sprintf("%d of %d", ahead, R))],
            "Feature contribution = % RMSE reduction of the feature-based prior minus that of the population prior, both relative to the weak-prior baseline and paired by replication (a benchmark-relative contrast). Positive: replications with a positive contribution.")
})
safe("Table 5", {
  ## Feature contribution regressed on bank size and relation, by predictor. log2(bank) is
  ## centred at 1,000 items, so the intercept and the relation effect refer to a bank size
  ## inside the design; standard errors are heteroscedasticity-robust (HC3), because the
  ## variance of the contribution differs between bank sizes.
  n0 <- min(FC_SIM$n)
  d <- merge(s_savs[prior_variant == "standard" & n == n0], core_cells[n_feat == 60, .(study, bank, relation)], by = "study")
  p <- d[condition == "population_prior", .(study, seed, pop = pct_rmse_reduction)]
  d <- merge(d[condition %in% FEATURE_PRED], p, by = c("study", "seed"))[, fc := pct_rmse_reduction - pop]
  d[, `:=`(lbank = log2(bank / 1000), nonlinear = as.numeric(relation == "nonlinear"))]
  hc3 <- function(fit) {
    X <- model.matrix(fit); w <- residuals(fit) / (1 - hatvalues(fit)); B <- solve(crossprod(X))
    B %*% crossprod(X * w) %*% B
  }
  term_lab <- c("Contribution at 1,000 items, linear effects", "Change per doubling of the bank, linear effects",
                "Nonlinear minus linear effects at 1,000 items", "Change per doubling, nonlinear minus linear effects",
                "Change per doubling of the bank, nonlinear effects")
  fd <- rbindlist(lapply(split(d, d$condition), function(z) {
    if (uniqueN(z$bank) < 2 || uniqueN(z$relation) < 2) return(NULL)
    fit <- lm(fc ~ lbank * nonlinear, data = z); V <- hc3(fit); est <- unname(coef(fit)); tq <- qt(.975, fit$df.residual)
    est <- c(est, est[2] + est[4]); se <- c(sqrt(diag(V)), sqrt(V[2, 2] + V[4, 4] + 2 * V[2, 4]))
    data.table(condition = z$condition[1], term = term_lab, est = est, se = unname(se), lo = est - tq * unname(se),
               hi = est + tq * unname(se), n_obs = nrow(z)) }))
  add_table("Table_5", sprintf("RQ3: dependence of the feature contribution (n = %d) on bank size and relation (OLS with robust standard errors, 60 features)", n0),
            fd[order(match(condition, FEATURE_PRED)), .(Predictor = plab(condition), Term = term, Estimate = round(est, 2),
               `Robust SE` = round(se, 2), `95% interval` = sprintf("[%.2f, %.2f]", lo, hi), Observations = n_obs)],
            "Replication-level contributions as outcome; log2(bank size) centred at 1,000 items; HC3 standard errors. Bank size also changes the length of the examinee records (see the training-size control).")
})
safe("Table 6", {
  x <- merge(s_summ[condition %in% FEATURE_PRED], cells[, .(study, bank, relation, n_feat)], by = "study")
  for (par in c("b", "loga")) {
    mc <- paste0("r2_", par); sc <- paste0("r2_", par, "_mcse")
    x[, cell := fmt(get(mc), get(sc))]
    w <- dcast(x, study + bank + relation + n_feat ~ condition, value.var = "cell")
    w <- w[order(-grepl("ref", study), bank, relation, n_feat)]
    out <- w[, c("study", intersect(FEATURE_PRED, names(w))), with = FALSE]
    out[, study := clab(study)]; setnames(out, names(out), c("Condition", plab(setdiff(names(out), "study"))))
    add_table(if (par == "b") "Table_6a" else "Table_6b",
              sprintf("RQ4: out-of-sample R2 for %s by simulation condition and predictor, mean (MCSE)", if (par == "b") "difficulty" else "log discrimination"), out)
  }
})
PAIRS <- list(c("dualnet_decision", "lasso_interactions"), c("dualnet_decision", "random_forest"), c("dualnet_decision", "gradient_boosting"),
              c("dualnet_decision", "lasso"), c("gradient_boosting", "random_forest"), c("lasso_interactions", "gradient_boosting"),
              c("lasso_interactions", "random_forest"), c("random_forest", "lasso"), c("dualnet_decision", "nn_all_features"))
safe("Table 7", {
  rows <- list()
  for (src in list(list(m = s_seed, s = s_savs, st = "sim_ref"), list(m = e_seed, s = e_savs, st = EMP_PRIMARY))) {
    n0 <- min(src$s[study == src$st]$n)
    sv <- src$s[study == src$st & prior_variant == "standard" & n == n0, .(study, seed, condition, gain = pct_rmse_reduction)]
    for (pr in PAIRS) {
      r2 <- paired_diff(src$m[study == src$st], pr[1], pr[2], "r2_b")
      gn <- paired_diff(sv, pr[1], pr[2], "gain")
      if (nrow(r2) && nrow(gn)) rows[[length(rows) + 1]] <- data.table(Study = SLAB(src$st), Contrast = r2$contrast,
        `R2 b difference` = fmt_ci(r2$m, r2$lo, r2$hi, 3), `Gain difference (n = 25)` = fmt_ci(gn$m, gn$lo, gn$hi, 1),
        Positive = sprintf("%d / %d of %d", r2$ahead, gn$ahead, r2$R))
    }
  }
  add_table("Table_7", "RQ4: paired comparisons of predictors (R2 for difficulty; % RMSE reduction at the smallest pretest size)", rbindlist(rows),
            "Positive: replications (simulation) or item partitions (XES3G5M) with a positive difference (R2 / gain). Intervals are Monte Carlo intervals for the simulation and partition-variability intervals for XES3G5M; they are not adjusted for multiple comparisons.")
})
safe("Table 8", {
  rows <- list()
  for (src in list(list(s = s_sav, st = "sim_ref"), list(s = e_sav, st = EMP_PRIMARY))) {
    x <- src$s[study == src$st & condition %in% c(ALL_PRED) & n %in% range(src$s[study == src$st]$n)]
    if (!nrow(x)) next
    w <- dcast(x, condition + n ~ prior_variant, value.var = "pct_rmse_reduction")
    vcols <- intersect(names(VARIANT_LAB), names(w))
    for (cc in vcols) set(w, j = cc, value = ifelse(is.na(w[[cc]]), "", sprintf("%.1f", w[[cc]])))
    w <- w[order(match(condition, ALL_PRED), n), c("condition", "n", vcols), with = FALSE]
    setnames(w, c("condition", "n", vcols), c("Predictor", "Pretest n", VARIANT_LAB[vcols]))
    w[, Predictor := plab(Predictor)]
    rows[[length(rows) + 1]] <- cbind(Study = SLAB(src$st), w)
  }
  add_table("Table_8", "RQ5: % RMSE reduction by prior family, predictor and pretest size", rbindlist(rows, fill = TRUE),
            "Descriptive comparison of mean gains. Difficulty-only: feature-based prior on b, weak baseline prior on log a. Student-t: same location and scale as the normal prior (variance twice as large). Empirical-Bayes priors rescale prior SDs by the scale factor lambda estimated from each pretest batch. Blank cells: prior family not evaluated for that predictor.")
})
safe("Table 9", {
  rows <- list()
  for (src in list(list(m = s_seed, s = s_savs, st = intersect(c("sim_ref", "sim_ext_heteroscedastic"), unique(s_seed$study))),
                   list(m = e_seed, s = e_savs, st = EMP_PRIMARY))) for (st in src$st) {
    m <- src$m[study == st]; n0 <- min(src$s[study == st]$n)
    a <- paired_diff(m, "dualnet_shared_sd", "dualnet_decision", "iscore_b")
    b <- paired_diff(m, "dualnet_shared_sd", "dualnet_decision", "logscore_b")
    g <- paired_diff(src$s[study == st & prior_variant == "standard" & n == n0, .(study, seed, condition, gain = pct_rmse_reduction)],
                     "dualnet_decision", "dualnet_shared_sd", "gain")
    rows[[length(rows) + 1]] <- data.table(Study = if (st == EMP_PRIMARY) SLAB(st) else clab(st),
      `Interval score gain` = fmt_ci(a$m, a$lo, a$hi, 3), `Log score gain` = fmt_ci(b$m, b$lo, b$hi, 3),
      `Calibration gain difference (n = 25)` = fmt_ci(g$m, g$lo, g$hi, 2), Positive = sprintf("%d of %d", g$ahead, g$R))
  }
  add_table("Table_9", "RQ4: value of item-specific prior uncertainty (dual-network vs the same predictions with one shared SD)", rbindlist(rows),
            "Positive values favor item-specific SDs.")
})
safe("Table 10", {
  x <- rbind(s_summ[study == "sim_ref"], e_summ[study == EMP_PRIMARY], fill = TRUE)[condition %in% c(ALL_PRED, "dualnet_shared_sd")]
  add_table("Table_10", "Prior calibration: coverage of 90% intervals, interval and log scores, approximate response-equivalent prior strength",
            x[order(study != "sim_ref", match(condition, c(ALL_PRED, "dualnet_shared_sd"))),
              .(Study = SLAB(study), Predictor = plab(condition), `Coverage b` = sprintf("%.2f", cover_b), `Coverage log a` = sprintf("%.2f", cover_la),
                `Interval score b` = fmt(iscore_b, iscore_b_mcse), `Log score b` = fmt(logscore_b, logscore_b_mcse),
                `Response-equivalent prior strength b (median)` = sprintf("%.1f", nprior_b_median))],
            "Coverage is marginal over items, for the reference parameter. Prior strength: per-response variance divided by prior variance, from the diagonal information with the other item parameter treated as known; an approximate index, not an exact number of respondents.")
})
safe("Table 11", {
  h <- rbind(s_sav[study == "sim_ref"], e_sav[study == EMP_PRIMARY])[prior_variant == "standard" & condition %in% ALL_PRED]
  hw <- dcast(h, study + condition ~ n, value.var = "harm_rate")
  ncols <- setdiff(names(hw), c("study", "condition"))
  for (cc in ncols) set(hw, j = cc, value = ifelse(is.na(hw[[cc]]), "\u2013", sprintf("%.0f%%", 100 * hw[[cc]])))
  hw <- hw[order(study != "sim_ref", match(condition, ALL_PRED))]
  hw[, `:=`(study = SLAB(study), condition = plab(condition))]
  setnames(hw, c("study", "condition", ncols), c("Study", "Predictor", paste0("n = ", ncols)))
  add_table("Table_11", "Harm rate: share of items whose prior-based estimate was less accurate than the weak-prior baseline (conformal normal prior)", hw)
})
safe("Table 12", {
  x <- merge(s_summ[condition %in% c("dualnet_decision", "dualnet_random_subset", "lasso", "lasso_interactions", "random_forest", "gradient_boosting")],
             core_cells[n_feat == 60, .(study, bank, relation)], by = "study")
  sel <- s_seed[condition %in% c("dualnet_decision", "nn_all_features")]
  vs <- paired_diff(sel, "dualnet_decision", "nn_all_features", "r2_b")
  add_table("Table_12a", "RQ4: feature recovery (60 candidate features): generating features selected (of 6), irrelevant features, interaction-only feature f3",
            x[order(relation, bank, match(condition, names(PRED_LAB))), .(Relation = relation, `Bank size` = bank, Predictor = plab(condition),
              `True (of 6)` = fmt(true_pos, true_pos_mcse, 2), Irrelevant = fmt(false_pos, false_pos_mcse, 2), `f3 selected` = fmt(f3_rate, f3_rate_mcse, 2))],
            "Random forest, gradient boosting and lasso with interactions: top-10 features by importance; lasso: features with non-zero coefficients.")
  add_table("Table_12b", "RQ4: value of feature selection within the neural network (dual-network minus network on all features, R2 for difficulty)",
            vs[order(-grepl("ref", study), study), .(Condition = clab(study), Difference = fmt_ci(m, lo, hi, 3), Positive = sprintf("%d of %d", ahead, R))])
})
safe("Table 13", {
  x <- FC_EMP[study %in% EMP_SAMPLES & condition %in% FEATURE_PRED]
  pop <- e_sav[study %in% EMP_SAMPLES & condition == "population_prior" & prior_variant == "standard", .(study, n, pop = pct_rmse_reduction)]
  x <- merge(x, pop, by = c("study", "n"))
  add_table("Table_13", "RQ2: XES3G5M population-prior gain and feature contribution by sample and pretest size (percentage points, mean [95% partition-variability interval])",
            x[order(study != EMP_PRIMARY, study, n, match(condition, FEATURE_PRED)),
              .(Sample = SLAB(study), n, `Population prior gain` = sprintf("%.1f", pop), Predictor = plab(condition),
                `Feature contribution` = fmt_ci(m, lo, hi), Positive = sprintf("%d of %d", ahead, R))])
})
safe("Table 14", {
  curve <- grep(paste0("^", EMP_PRIMARY, "_train[0-9]+$"), unique(e_savs$study), value = TRUE)
  st_all <- c(curve, EMP_PRIMARY)
  sv <- e_savs[study %in% st_all & seed %in% EMP_SEEDS_SENS]
  fc <- feature_contrib(sv)[condition %in% c("lasso", "random_forest", "gradient_boosting", "dualnet_decision") & n == min(n)]
  r2 <- e_seed[study %in% st_all & seed %in% EMP_SEEDS_SENS & condition %in% c("lasso", "random_forest", "gradient_boosting", "dualnet_decision"),
               .(r2 = mean(r2_b), r2_se = sd(r2_b) / sqrt(.N)), by = .(study, condition)]
  x <- merge(fc, r2, by = c("study", "condition"))
  x[, frac := suppressWarnings(fifelse(study == EMP_PRIMARY, 100, as.numeric(sub(".*_train", "", study))))]
  add_table("Table_14", "RQ3 (empirical): training-bank size curve, primary sample (R2 for difficulty and feature contribution at the smallest pretest size)",
            x[order(match(condition, FEATURE_PRED), frac), .(Predictor = plab(condition), `Training items (%)` = frac,
              `R2 b` = fmt(r2, r2_se), `Feature contribution` = fmt_ci(m, lo, hi))],
            "Same item partitions, test items and pretest subsamples at every training fraction (replications 1-3).")
})
safe("Table 15", {
  lam <- rbind(s_lam[study == "sim_ref"], e_lam[study == EMP_PRIMARY])[condition %in% c("dualnet_decision", "random_forest", "gradient_boosting", "population_prior")]
  add_table("Table_15", "RQ5: empirical-Bayes scale factor lambda of the prior SDs, mean (SD) over pretest batches",
            lam[, .(`lambda b` = fmt(mean(lam_b), sd(lam_b), 2), `lambda log a` = fmt(mean(lam_la), sd(lam_la), 2)),
                by = .(Study = SLAB(study), Predictor = plab(condition), n)][order(Study, Predictor, n)])
})
safe("Table 16", {
  g <- e_grp[study == EMP_PRIMARY & condition %in% c("dualnet_decision", "dualnet_accuracy", "lasso", "lasso_interactions", "random_forest", "gradient_boosting")]
  gw <- dcast(g, group ~ condition, value.var = "selection_rate", fill = 0)
  setnames(gw, setdiff(names(gw), "group"), plab(setdiff(names(gw), "group"))); setnames(gw, "group", "Feature group")
  add_table("Table_16a", "XES3G5M primary sample: feature-group selection stability (share of fits selecting at least one feature of the group)", gw)
  f <- file.path(DIR_EMP, EMP_PRIMARY, "detail", "dualnet_decision_rep1", "feature_importance_by_fold.csv")
  imp <- fread(f)[selected == TRUE & !is.na(drop_one_delta)]
  t <- imp[, .(folds = .N, loss = mean(drop_one_delta)), by = feature][order(-loss)][seq_len(min(15, .N))]
  add_table("Table_16b", "XES3G5M primary sample: most important features selected by the dual-network (drop-one loss, replication 1)",
            t[, .(Feature = feat_label(feature), `Folds selected` = folds, `Mean drop-one loss` = round(loss, 2))])
})
safe("Table 17", {
  x <- rbind(s_summ[study == "sim_ref"], e_summ[study == EMP_PRIMARY], fill = TRUE)[grepl("^dualnet_decision|^dualnet_accuracy", condition)]
  x[, ord := fcase(condition == "dualnet_decision", 1, condition == "dualnet_accuracy", 2,
                   grepl("_w0$", condition), 3, grepl("_w1$", condition), 4,
                   default = 5 + suppressWarnings(as.numeric(sub(".*_k", "", condition))))]
  add_table("Table_17", "Dual-network settings: selection score, discrimination weight w and subset size k (R2, mean (MCSE))",
            x[order(study != "sim_ref", ord), .(Study = SLAB(study), Setting = plab(condition), `R2 b` = fmt(r2_b, r2_b_mcse),
              `R2 log a` = fmt(r2_loga, r2_loga_mcse))], "Default: decision score, w = 0.5, k = 10.")
})
## ---- Table 18: calibration accuracy for log discrimination --------------------------------
## Gains, population-prior gain and feature contribution for log a, from the RMSE of
## log a under each prior and under the weak-prior baseline (replication level).
safe("Table 18", {
  need <- c("rmse_loga_prior", "rmse_loga_empirical")
  if (!nrow(s_savs) || !all(need %in% names(s_savs))) stop("no pretest results for log discrimination")
  add_gain_a <- function(x) { x <- copy(x); x[, gain_a := 100 * (1 - rmse_loga_prior / rmse_loga_empirical)]; x }
  sa <- add_gain_a(s_savs)
  ea <- if (nrow(e_savs) && all(need %in% names(e_savs))) add_gain_a(e_savs) else data.table()
  preds <- c(ALL_PRED, "dualnet_shared_sd")
  ## (a, b) mean gain (MCSE) by predictor and pretest size, conformal normal prior
  gain_a_table <- function(x, st) {
    y <- x[study == st & prior_variant == "standard" & condition %in% preds,
           .(g = mean(gain_a), se = sd(gain_a) / sqrt(.N)), by = .(condition, n)]
    y[, cell := sprintf("%.1f (%.1f)", g, se)]
    w <- dcast(y, condition ~ n, value.var = "cell")[order(match(condition, preds))]
    old <- setdiff(names(w), "condition")
    setnames(w, c("condition", old), c("Predictor", paste0("n = ", old)))
    w[, Predictor := plab(Predictor)]
    w
  }
  add_table("Table_18a", "% reduction in calibration RMSE of log discrimination vs the weak-prior baseline, reference condition (conformal normal prior), mean (MCSE)",
            gain_a_table(sa, "sim_ref"), "Gain = 100 * (1 - RMSE of log a with the prior / RMSE of log a with the weak-prior baseline), computed within replication.")
  if (nrow(ea) && !is.na(EMP_PRIMARY))
    add_table("Table_18b", "% reduction in calibration RMSE of log discrimination, XES3G5M primary sample (conformal normal prior), mean (SE over partitions)",
              gain_a_table(ea, EMP_PRIMARY))
  ## (c, d) population-prior gain and feature contribution for log discrimination, paired by replication
  fc_a <- function(x) {
    x <- x[prior_variant == "standard"]
    p <- x[condition == "population_prior", .(study, seed, n, pop = gain_a)]
    d <- merge(x[condition %in% FEATURE_PRED, .(study, seed, n, condition, v = gain_a)], p, by = c("study", "seed", "n"))
    d[, v := v - pop]
    merge(ci_summary(d, c("study", "condition", "n")), p[, .(pop = mean(pop)), by = .(study, n)], by = c("study", "n"))
  }
  fs <- fc_a(sa); ns <- sort(unique(fs$n))
  add_table("Table_18c", "Log discrimination: population-prior gain and feature contribution by simulation condition (percentage points, mean [95% Monte Carlo interval], replications with a positive value)",
            fs[n %in% c(min(ns), max(ns))][order(study != "sim_ref", study, n, match(condition, FEATURE_PRED)),
               .(Condition = clab(study), n, `Population prior gain` = sprintf("%.1f", pop), Predictor = plab(condition),
                 `Feature contribution` = fmt_ci(m, lo, hi), Positive = sprintf("%d of %d", ahead, R))],
            "Feature contribution = gain of the feature-based prior minus gain of the population prior for log a, paired by replication.")
  if (nrow(ea)) {
    fe <- fc_a(ea)
    add_table("Table_18d", "Log discrimination: XES3G5M population-prior gain and feature contribution by sample and pretest size (percentage points, mean [95% partition-variability interval])",
              fe[order(match(study, EMP_SAMPLES), n, match(condition, FEATURE_PRED)),
                 .(Sample = SLAB(study), n, `Population prior gain` = sprintf("%.1f", pop), Predictor = plab(condition),
                   `Feature contribution` = fmt_ci(m, lo, hi), Positive = sprintf("%d of %d", ahead, R))])
  }
  ## (e) gain for log discrimination by prior family (smallest and largest pretest size)
  rows <- list()
  for (src in list(list(x = sa, st = "sim_ref"), list(x = ea, st = EMP_PRIMARY))) {
    if (!nrow(src$x) || is.na(src$st)) next
    y <- src$x[study == src$st & condition %in% ALL_PRED]
    if (!nrow(y)) next
    y <- y[n %in% range(y$n), .(g = mean(gain_a)), by = .(condition, n, prior_variant)]
    w <- dcast(y, condition + n ~ prior_variant, value.var = "g")
    vcols <- intersect(names(VARIANT_LAB), names(w))
    for (cc in vcols) set(w, j = cc, value = ifelse(is.na(w[[cc]]), "", sprintf("%.1f", w[[cc]])))
    w <- w[order(match(condition, ALL_PRED), n), c("condition", "n", vcols), with = FALSE]
    setnames(w, c("condition", "n", vcols), c("Predictor", "Pretest n", unname(VARIANT_LAB[vcols])))
    w[, Predictor := plab(Predictor)]
    rows[[length(rows) + 1]] <- cbind(Study = SLAB(src$st), w)
  }
  if (length(rows))
    add_table("Table_18e", "% reduction in calibration RMSE of log discrimination by prior family, predictor and pretest size", rbindlist(rows, fill = TRUE),
              "Difficulty-only: prediction-based prior on b and the weak baseline prior on log a, so its gain for log a is expected to be near zero.")
})
## ---- Table 19: out-of-sample R2 by predictor (main-text table) ----------------------------------
## Mean (MCSE) R2 for difficulty and log discrimination against the reference parameters,
## simulation reference condition and XES3G5M primary sample, all predictors incl. the population prior.
safe("Table 19", {
  preds <- c(ALL_PRED, "dualnet_shared_sd")
  rows <- list()
  for (src in list(list(x = s_summ, st = "sim_ref"), list(x = e_summ, st = EMP_PRIMARY))) {
    if (!nrow(src$x) || is.na(src$st)) next
    y <- src$x[study == src$st & condition %in% preds]
    if (!nrow(y)) next
    y <- y[order(match(condition, preds)),
           .(Study = SLAB(study), Predictor = plab(condition),
             `R2 difficulty` = fmt(r2_b, r2_b_mcse), `R2 log discrimination` = fmt(r2_loga, r2_loga_mcse))]
    rows[[length(rows) + 1]] <- y
  }
  if (length(rows))
    add_table("Table_19", "Out-of-sample R2 for difficulty and log discrimination by predictor, simulation reference condition and XES3G5M primary sample, mean (MCSE)",
              rbindlist(rows),
              "R2 against the reference parameters on pooled out-of-fold predictions. The population prior predicts the training mean for every item, so its R2 is zero or slightly negative by construction.")
})
## ---- Table 20: training-size control (simulation) ---------------------------------------------
## Feature contribution and R2 when the training set of the reference bank is reduced to the
## size available in a smaller bank, next to the condition with a bank of that size.
safe("Table 20", {
  n0 <- min(FC_SIM$n)
  ctrl_sizes <- sort(as.integer(sub("^sim_ctrl_train", "", grep("^sim_ctrl_train[0-9]+$", unique(FC_SIM$study), value = TRUE))))
  if (!length(ctrl_sizes)) stop("no training-size control conditions")
  bank_st <- function(nb) if (nb == REF_CELL$bank) "sim_ref" else sprintf("sim_n%d_%s_p%d", nb, REF_CELL$relation, REF_CELL$n_feat)
  ctrl_st <- function(nb) if (nb == REF_CELL$bank) "sim_ref" else sprintf("sim_ctrl_train%04d", nb)
  sc <- read_dirs(DIR_SIM, "split_counts.csv")[, .(train = round(mean(train))), by = study]
  n_train <- function(st) { v <- sc[study == st, train]; if (length(v)) v[1] else NA_real_ }
  rows <- list()
  for (nb in c(ctrl_sizes, REF_CELL$bank)) {
    a <- FC_SIM[study == bank_st(nb) & n == n0 & condition %in% FEATURE_PRED, .(condition, fc_bank = fmt_ci(m, lo, hi))]
    b <- FC_SIM[study == ctrl_st(nb) & n == n0 & condition %in% FEATURE_PRED, .(condition, fc_ctrl = fmt_ci(m, lo, hi))]
    ra <- s_summ[study == bank_st(nb), .(condition, r2_bank = fmt(r2_b, r2_b_mcse))]
    rb <- s_summ[study == ctrl_st(nb), .(condition, r2_ctrl = fmt(r2_b, r2_b_mcse))]
    if (!nrow(a) || !nrow(b)) next
    x <- merge(merge(merge(a, b, by = "condition"), ra, by = "condition"), rb, by = "condition")
    rows[[length(rows) + 1]] <- cbind(bank = nb, train_bank = n_train(bank_st(nb)), train_ctrl = n_train(ctrl_st(nb)), x)
  }
  t20 <- rbindlist(rows)
  add_table("Table_20", sprintf("RQ3: training-size control at the reference bank (feature contribution at n = %d and R2 for difficulty)", n0),
            t20[order(match(condition, FEATURE_PRED), bank),
                .(Predictor = plab(condition), `Bank size matched` = bank, `Training items (bank of that size)` = train_bank,
                  `Training items (control)` = train_ctrl, `Feature contribution, bank of that size` = fc_bank,
                  `Feature contribution, control` = fc_ctrl, `R2 b, bank of that size` = r2_bank, `R2 b, control` = r2_ctrl)],
            "Control: 3,000-item reference bank whose training set is reduced to the share it has in the smaller bank; examinee records, reference calibration, validation, calibration and test items are those of the reference bank. The difference between the two columns reflects what changes with bank size other than the number of training items (shorter examinee records and smaller validation and calibration sets). Mean [95% Monte Carlo interval]; R2 mean (MCSE).")
})
## ---- Table 21: calibration diagnostics ------------------------------------------------------------
safe("Table 21", {
  need <- c("conv_fail_base", "bound_base", "hess_fail_base", "conv_fail_prior", "bound_prior")
  pc <- function(v) sprintf("%.2f%%", 100 * v)
  rows <- list()
  for (src in list(list(x = s_sav, st = "sim_ref"), list(x = e_sav, st = EMP_PRIMARY))) {
    if (!nrow(src$x) || is.na(src$st) || !all(need %in% names(src$x))) next
    x <- src$x[study == src$st & prior_variant == "standard" & condition %in% ALL_PRED]
    if (!nrow(x)) next
    base <- x[condition == "population_prior"][order(n), .(Study = SLAB(study), Estimator = "Weak-prior baseline", n,
              `Not converged` = pc(conv_fail_base), `At a bound` = pc(bound_base), `Invalid Hessian` = pc(hess_fail_base))]
    pri <- x[order(match(condition, ALL_PRED), n), .(Study = SLAB(study), Estimator = paste("Prior:", plab(condition)), n,
              `Not converged` = pc(conv_fail_prior), `At a bound` = pc(bound_prior), `Invalid Hessian` = "")]
    rows[[length(rows) + 1]] <- rbind(base, pri)
  }
  if (length(rows))
    add_table("Table_21a", "Calibration diagnostics by estimator and pretest size (conformal normal prior): share of calibrations not converged, at an optimizer bound, or with an invalid Hessian",
              rbindlist(rows), "Shares over items, subsamples and replications. Not converged: optimizer code other than 0, including calibrations that stopped with an error (starting values returned). At a bound: b or log a at a limit of the optimizer range. Invalid Hessian: inverse Hessian not finite or with a nonpositive variance; evaluated for the baseline, whose variances enter the empirical-Bayes priors.")
  allx <- rbind(s_sav, e_sav, fill = TRUE)
  if (nrow(allx) && all(need %in% names(allx))) {
    y <- allx[condition == "population_prior" & prior_variant == "standard"]
    y[, lab := ifelse(grepl("^sim_", study), clab(study), SLAB(study))]
    add_table("Table_21b", "Calibration diagnostics of the weak-prior baseline by study and pretest size",
              y[order(!grepl("^sim_", study), -grepl("ref", study), study, n),
                .(Study = lab, n, `Not converged` = pc(conv_fail_base), `At a bound` = pc(bound_base), `Invalid Hessian` = pc(hess_fail_base))])
  }
})
## ---- Table 22: absolute RMSE next to the percentage gains --------------------------------------
safe("Table 22", {
  rows <- list()
  for (src in list(list(x = s_savs, st = "sim_ref"), list(x = e_savs, st = EMP_PRIMARY))) {
    if (!nrow(src$x) || is.na(src$st)) next
    x <- src$x[study == src$st & prior_variant == "standard" & condition %in% ALL_PRED]
    if (!nrow(x)) next
    x[, gain_a := 100 * (1 - rmse_loga_prior / rmse_loga_empirical)]
    y <- x[, .(base_b = mean(rmse_empirical), prior_b = mean(rmse_prior), g_b = mean(pct_rmse_reduction),
               g_b_se = sd(pct_rmse_reduction) / sqrt(.N), base_a = mean(rmse_loga_empirical), prior_a = mean(rmse_loga_prior),
               g_a = mean(gain_a), g_a_se = sd(gain_a) / sqrt(.N)), by = .(study, condition, n)]
    rows[[length(rows) + 1]] <- y[order(match(condition, ALL_PRED), n),
      .(Study = SLAB(study), Predictor = plab(condition), n, `Baseline RMSE b` = sprintf("%.3f", base_b),
        `Prior RMSE b` = sprintf("%.3f", prior_b), `Gain b (%)` = fmt(g_b, g_b_se, 1),
        `Baseline RMSE log a` = sprintf("%.3f", base_a), `Prior RMSE log a` = sprintf("%.3f", prior_a),
        `Gain log a (%)` = fmt(g_a, g_a_se, 1))]
  }
  if (length(rows))
    add_table("Table_22", "Absolute calibration RMSE under the weak-prior baseline and under each prior, with % reduction, mean (MCSE or partition SE)",
              rbindlist(rows), "Conformal normal prior. RMSE against true parameters (simulation) or reference parameters (XES3G5M).")
})
## ---- Table 23: harm rate and harm magnitude ------------------------------------------------------
safe("Table 23", {
  need <- c("harm_rate_5pct", "harm_p90", "harm_max", "median_gain")
  h <- rbind(s_sav[study == "sim_ref"], e_sav[study == EMP_PRIMARY], fill = TRUE)
  if (!nrow(h) || !all(need %in% names(h))) stop("no harm-magnitude results")
  h <- h[prior_variant == "standard" & condition %in% ALL_PRED]
  add_table("Table_23", "Harm to individual items: rate and magnitude of the RMSE increase under a prior relative to the weak-prior baseline (conformal normal prior)",
            h[order(study != "sim_ref", match(condition, ALL_PRED), n),
              .(Study = SLAB(study), Predictor = plab(condition), n, `Harm rate` = sprintf("%.0f%%", 100 * harm_rate),
                `Harm rate (increase > 5%)` = sprintf("%.0f%%", 100 * harm_rate_5pct),
                `Median change in item RMSE` = sprintf("%.3f", -median_gain),
                `90th percentile of increase` = sprintf("%.3f", harm_p90), `Largest increase` = sprintf("%.3f", harm_max))],
            "Item RMSE over the 30 subsamples of an item. Harm rate: share of items with a larger RMSE under the prior. Median change: prior minus baseline (negative = improvement). 90th percentile of increase: over all items, with improvements counted as zero. Means over replications; largest increase is the maximum over replications.")
})
## ---- Table 24: feature contribution in each item partition (XES3G5M) -------------------------
safe("Table 24", {
  n0 <- min(e_savs$n)
  x <- e_savs[study %in% EMP_SAMPLES & prior_variant == "standard" & n == n0]
  p <- x[condition == "population_prior", .(study, seed, pop = pct_rmse_reduction)]
  d <- merge(x[condition %in% FEATURE_PRED, .(study, seed, condition, g = pct_rmse_reduction)], p, by = c("study", "seed"))[, v := g - pop]
  w <- rbind(dcast(p[, .(study, seed, condition = "population_prior", v = pop)], study + condition ~ seed, value.var = "v"),
             dcast(d, study + condition ~ seed, value.var = "v"), fill = TRUE)
  sc <- setdiff(names(w), c("study", "condition"))
  for (cc in sc) set(w, j = cc, value = ifelse(is.na(w[[cc]]), "", sprintf("%.1f", w[[cc]])))
  w <- w[order(match(study, EMP_SAMPLES), match(condition, ALL_PRED))]
  w[, `:=`(study = SLAB(study), condition = ifelse(condition == "population_prior", "Population prior gain (%)", plab(condition)))]
  setnames(w, c("study", "condition", sc), c("Sample", "Predictor", paste("Partition", sc)))
  add_table("Table_24", sprintf("XES3G5M: population-prior gain and feature contribution in each item partition (n = %d, percentage points)", n0), w,
            "Partitions reuse the same items and examinees, so their spread describes variation across item partitions and pretest subsamples, not sampling variation of items or examinees.")
})
## ---- Table 25: items per set in each study ------------------------------------------------------
safe("Table 25", {
  sc <- rbind(read_dirs(DIR_SIM, "split_counts.csv"), read_dirs(DIR_EMP, "split_counts.csv"), fill = TRUE)
  if (!nrow(sc)) stop("no split counts")
  y <- sc[, .(items = round(mean(items)), anchor = round(mean(anchor_items)), train = round(mean(train)), val = round(mean(validation)),
              cal = round(mean(calibration)), test = round(mean(test)), pretest = round(mean(pretest_items)), R = .N), by = study]
  y[, lab := ifelse(grepl("^sim_", study), clab(study), SLAB(study))]
  add_table("Table_25", "Items per set in each study (means over replications or partitions; sets are per fold)",
            y[order(!grepl("^sim_", study), -grepl("ref", study), study),
              .(Study = lab, `Items with reference parameters` = items, `Anchor items` = anchor, Training = train, Validation = val,
                `Conformal calibration` = cal, `Test (fold)` = test, `Pretest items` = pretest, `Replications or partitions` = R)],
            "Five-fold item cross-fitting: each fold is the test set in turn; of the remaining items 70% are training, 15% validation and 15% conformal-calibration items. Pretest items are non-anchor test items with enough pool responses, the same for every predictor and prior within a replication.")
})
## ---- Table 26: sensitivity to the baseline prior on log discrimination --------------------------
safe("Table 26", {
  rows <- list(); brow <- list()
  for (src in list(list(x = s_savs, st = "sim_ref"), list(x = e_savs, st = EMP_PRIMARY))) {
    if (!nrow(src$x) || is.na(src$st) || !("pct_rmse_reduction_wide" %in% names(src$x))) next
    x <- src$x[study == src$st & prior_variant == "standard" & condition %in% ALL_PRED]
    if (!nrow(x)) next
    n0 <- min(x$n)
    brow[[length(brow) + 1]] <- x[condition == "population_prior", .(b0 = mean(rmse_empirical), b1 = mean(rmse_wide),
        a0 = mean(rmse_loga_empirical), a1 = mean(rmse_loga_wide)), by = .(study, n)][order(n),
        .(Study = SLAB(study), n, `RMSE b, baseline` = sprintf("%.3f", b0), `RMSE b, wider baseline` = sprintf("%.3f", b1),
          `RMSE log a, baseline` = sprintf("%.3f", a0), `RMSE log a, wider baseline` = sprintf("%.3f", a1))]
    g <- x[n == n0, .(study, seed, condition, gb = pct_rmse_reduction, gbw = pct_rmse_reduction_wide,
                      ga = 100 * (1 - rmse_loga_prior / rmse_loga_empirical), gaw = pct_loga_reduction_wide)]
    g <- merge(g, g[condition == "population_prior", .(seed, pb = gb, pbw = gbw)], by = "seed")
    y <- g[, { k <- .N; hw <- function(v) qt(.975, max(k - 1, 1)) * sd(v) / sqrt(k); f0 <- gb - pb; f1 <- gbw - pbw
               .(gb = mean(gb), gbw = mean(gbw), ga = mean(ga), gaw = mean(gaw), fc0 = mean(f0), h0 = hw(f0), fc1 = mean(f1), h1 = hw(f1)) },
           by = .(study, condition)]
    rows[[length(rows) + 1]] <- y[order(match(condition, ALL_PRED)),
      .(Study = SLAB(study), Predictor = plab(condition), n = n0, `Gain b (%)` = sprintf("%.1f", gb),
        `Gain b (%), wider baseline` = sprintf("%.1f", gbw),
        `Feature contribution` = ifelse(condition == "population_prior", "", fmt_ci(fc0, fc0 - h0, fc0 + h0)),
        `Feature contribution, wider baseline` = ifelse(condition == "population_prior", "", fmt_ci(fc1, fc1 - h1, fc1 + h1)),
        `Gain log a (%)` = sprintf("%.1f", ga), `Gain log a (%), wider baseline` = sprintf("%.1f", gaw))]
  }
  if (length(rows))
    add_table("Table_26a", "Sensitivity to the baseline prior: gains and feature contribution relative to the weak-prior baseline (log a ~ N(0, 1)) and to a wider baseline (log a ~ N(0, 2^2)), smallest pretest size",
              rbindlist(rows), "Conformal normal prior. The prior-based estimates are the same in both columns; the baseline that defines the gain differs.")
  if (length(brow))
    add_table("Table_26b", "Calibration RMSE of the weak-prior baseline and of the wider baseline by pretest size", rbindlist(brow))
})
## ADEMP description
writeLines(c("# Simulation design (ADEMP)", "",
  "**Aims.** Quantify how much prediction-based priors improve small-sample 2PL item calibration, how much a complete feature-based prior adds to a population prior built from the calibrated bank alone (a benchmark-relative contrast), how this feature contribution depends on data conditions, and how predictors, prior families and prior components compare.", "",
  sprintf("**Data-generating mechanisms.** Partial factorial design. Bank size {%s} crossed with the feature-parameter relation {nonlinear, linear} at 60 candidate features; six generating features (f3 interaction-only in the nonlinear model). Number of candidate features {20, 60, 200} at 3,000 items and {60, 200} at 500 items; heteroscedastic residuals, weak signal (s = 0.5) and coarsened features varied from the reference condition (3,000 items, nonlinear, 60 features). Training-size control: reference bank with the training set reduced to the share it has in banks of {%s} items. Difficulty clipped to [-2.5, 2.5]. theta ~ N(0, 1); %d examinees, each answering a simple random 15%% of the bank (missing completely at random), about 1,200 responses per item; the examinee record therefore grows with the bank.",
          paste(CORE_BANKS, collapse = ", "), paste(SIM_TRAIN_CONTROL, collapse = ", "), SIM_PERSONS), "",
  "**Estimands.** Generated b and log a of each item, taken as the true parameters; identity of the generating features. Primary estimand: feature contribution for difficulty at the smallest pretest size with the conformal normal prior.", "",
  "**Methods.** Predictors: population prior (no features), lasso, lasso with pairwise interactions, random forest, gradient boosting, neural network on all features, dual-network feature selection (with a shared-SD ablation; in the reference condition also the accuracy score, w = 0 and 1, k sweep, random-subset ablation). Identical split-conformal recalibration for all predictors; marginal fixed-item-parameter MAP with the same optimizer, bounds and quadrature for every prior; weak-prior baseline b ~ N(0, 3^2), log a ~ N(0, 1), and a sensitivity baseline with log a ~ N(0, 2^2); conformal normal priors everywhere and all five prior families in the reference condition.", "",
  "**Performance measures.** % RMSE reduction vs the weak-prior baseline by pretest size; feature contribution (feature-based minus population prior, paired by replication); absolute RMSE; harm rate and magnitude; convergence, boundary and Hessian diagnostics; out-of-sample R2; coverage, interval and log scores; approximate response-equivalent prior strength (diagonal information, other parameter treated as known); feature recovery; empirical-Bayes scale factor. Means with Monte Carlo SEs; paired differences with 95% Monte Carlo t intervals, unadjusted for multiple comparisons; regression of the feature contribution on bank size (centred at 1,000 items) and relation with robust standard errors.", "",
  sprintf("**Replications.** Pilot of %d replications of the reference condition; R set so that MCSE <= %.2f for R2 and paired R2 differences and <= %.1f percentage points for %% RMSE reduction and feature contribution, bounded in [%d, %d].",
          PILOT_REPS, MCSE_TARGET_R2, MCSE_TARGET_PCT, MIN_REPS, MAX_REPS)), file.path(DIR_TAB, "ADEMP_simulation_design.md"))
if (length(TABLES)) {
  wb <- openxlsx::createWorkbook(); hs <- openxlsx::createStyle(textDecoration = "bold", fgFill = "#DDEBF7", border = "Bottom", wrapText = TRUE)
  for (id in names(TABLES)) { tb <- TABLES[[id]]; sh <- substr(id, 1, 31); openxlsx::addWorksheet(wb, sh)
    openxlsx::writeData(wb, sh, paste(id, tb$title, sep = ". "), startRow = 1)
    openxlsx::writeData(wb, sh, tb$dt, startRow = 3, headerStyle = hs)
    if (!is.null(tb$note)) openxlsx::writeData(wb, sh, paste("Note.", tb$note), startRow = nrow(tb$dt) + 5)
    openxlsx::setColWidths(wb, sh, cols = seq_len(ncol(tb$dt)), widths = "auto") }
  openxlsx::saveWorkbook(wb, file.path(DIR_TAB, "results_tables.xlsx"), overwrite = TRUE)
  writeLines(c("# Results tables", "", unlist(lapply(names(TABLES), function(id) to_md(TABLES[[id]]$dt, paste(id, TABLES[[id]]$title, sep = ". "), TABLES[[id]]$note)))),
             file.path(DIR_TAB, "results_tables.md"))
}

## ============================== FIGURES ==============================
cat("\nFigures\n")
safe("Figure 1", {
  f <- rbind(s_sav[study == "sim_ref"], e_sav[study == EMP_PRIMARY])[prior_variant == "standard" & condition %in% ALL_PRED]
  f[, `:=`(Study = SLAB(study), Predictor = factor(plab(condition), levels = plab(ALL_PRED)))]
  p <- ggplot(f, aes(n, pct_rmse_reduction, colour = Predictor)) + geom_hline(yintercept = 0, linetype = 2) +
    geom_ribbon(aes(ymin = pct_rmse_reduction - 1.96 * pct_mcse, ymax = pct_rmse_reduction + 1.96 * pct_mcse, fill = Predictor), alpha = .08, colour = NA) +
    geom_line(linewidth = 1) + geom_point(size = 2.6) + facet_wrap(~ Study, scales = "free") + scale_x_log10(breaks = REF_PRETEST_SIZES) +
    scale_colour_manual(values = COLS, name = NULL) + scale_fill_manual(values = COLS, guide = "none") +
    labs(x = "Pretest responses per item (log scale)", y = "% RMSE reduction vs the weak-prior baseline") + theme_paper() +
    guides(colour = guide_legend(nrow = 2))
  save_fig(p, "Figure_01_calibration_gain", 15, 7)
})
safe("Figure 2", {
  st <- c("sim_ref", EMP_SAMPLES)
  f <- rbind(s_sav, e_sav)[study %in% st & prior_variant == "standard" & condition %in% ALL_PRED]
  f <- f[, .SD[n == min(n)], by = study]
  f[, `:=`(Study = SLAB(study), Predictor = factor(plab(condition), levels = plab(ALL_PRED)))]
  p <- ggplot(f, aes(Predictor, pct_rmse_reduction, fill = Predictor)) + geom_col(width = .75) +
    geom_errorbar(aes(ymin = pct_rmse_reduction - 1.96 * pct_mcse, ymax = pct_rmse_reduction + 1.96 * pct_mcse), width = .25) +
    geom_hline(data = f[condition == "population_prior"], aes(yintercept = pct_rmse_reduction), linetype = 2) +
    facet_wrap(~ Study, scales = "free_y") + scale_fill_manual(values = COLS, guide = "none") +
    scale_x_discrete(labels = function(x) vapply(x, function(s) paste(strwrap(s, 16), collapse = "\n"), "")) +
    labs(x = NULL, y = "% RMSE reduction at n = 25 (dashed: population prior)") + theme_paper() +
    theme(axis.text.x = element_text(angle = 35, hjust = 1, vjust = 1, size = 11, lineheight = 0.9),
          plot.margin = margin(5.5, 5.5, 5.5, 30))
  save_fig(p, "Figure_02_gain_decomposition", 15, 8.5)
})
safe("Figure 3", {
  n0 <- min(FC_SIM$n)
  f <- merge(FC_SIM[condition %in% FEATURE_PRED & n == n0], core_cells[n_feat == 60, .(study, bank, relation)], by = "study")
  f[, `:=`(Predictor = factor(plab(condition), levels = plab(FEATURE_PRED)),
           relation = factor(relation, levels = c("nonlinear", "linear"), labels = c("Nonlinear effects", "Linear effects")))]
  p <- ggplot(f, aes(bank, m, colour = Predictor)) + geom_hline(yintercept = 0, linetype = 2) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = .05, position = position_dodge(.08)) +
    geom_line(position = position_dodge(.08)) + geom_point(size = 3, position = position_dodge(.08)) + facet_wrap(~ relation) +
    scale_x_log10(breaks = CORE_BANKS, labels = comma) + scale_colour_manual(values = COLS, name = NULL) +
    labs(x = "Item-bank size (log scale)", y = sprintf("Feature contribution at n = %d (percentage points)", n0)) + theme_paper() +
    guides(colour = guide_legend(nrow = 2))
  save_fig(p, "Figure_03_feature_contribution_bank_size", 14, 7)
})
safe("Figure 4", {
  n0 <- min(FC_SIM$n)
  st <- c("sim_noise_p20", "sim_ref", "sim_noise_p200", "sim_n500_nonlinear_p60", sprintf("sim_noise_n%d_p%d", NOISE_SMALL_BANK$bank, NOISE_SMALL_BANK$n_feat))
  f <- merge(FC_SIM[study %in% st & condition %in% FEATURE_PRED & n == n0], cells[, .(study, bank, n_feat)], by = "study")
  f[, `:=`(Predictor = factor(plab(condition), levels = plab(FEATURE_PRED)), Bank = paste(format(bank, big.mark = ","), "items"))]
  p <- ggplot(f, aes(n_feat, m, colour = Predictor)) + geom_hline(yintercept = 0, linetype = 2) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = .04, position = position_dodge(.06)) +
    geom_line(position = position_dodge(.06)) + geom_point(size = 3, position = position_dodge(.06)) + facet_wrap(~ Bank) +
    scale_x_log10(breaks = c(20, 60, 200)) + scale_colour_manual(values = COLS, name = NULL) +
    labs(x = "Number of candidate features (log scale; 6 relevant)", y = sprintf("Feature contribution at n = %d (percentage points)", n0)) + theme_paper() +
    guides(colour = guide_legend(nrow = 2))
  save_fig(p, "Figure_04_feature_contribution_irrelevant_features", 14, 7)
})
safe("Figure 5", {
  n0 <- min(FC_SIM$n)
  f <- FC_SIM[grepl("^sim_ext_|^sim_ref$", study) & condition %in% FEATURE_PRED & n == n0]
  f[, `:=`(Condition = clab(study), Predictor = factor(plab(condition), levels = plab(FEATURE_PRED)))]
  p <- ggplot(f, aes(m, Condition, colour = Predictor)) + geom_vline(xintercept = 0, linetype = 2) +
    geom_errorbar(aes(xmin = lo, xmax = hi), width = .3, orientation = "y", position = position_dodge(.6)) +
    geom_point(size = 3, position = position_dodge(.6)) + scale_colour_manual(values = COLS, name = NULL) +
    labs(x = sprintf("Feature contribution at n = %d (percentage points)", n0), y = NULL) + theme_paper() + guides(colour = guide_legend(nrow = 2))
  save_fig(p, "Figure_05_feature_contribution_conditions", 14, 7)
})
safe("Figure 6", {
  f <- merge(s_summ[condition %in% FEATURE_PRED], core_cells[n_feat == 60, .(study, bank, relation)], by = "study")
  f[, `:=`(Predictor = factor(plab(condition), levels = plab(FEATURE_PRED)),
           relation = factor(relation, levels = c("nonlinear", "linear"), labels = c("Nonlinear effects", "Linear effects")))]
  p <- ggplot(f, aes(bank, r2_b, colour = Predictor)) + geom_line(linewidth = 1) + geom_point(size = 2.8) +
    geom_errorbar(aes(ymin = r2_b - 1.96 * r2_b_mcse, ymax = r2_b + 1.96 * r2_b_mcse), width = .05) + facet_wrap(~ relation) +
    scale_x_log10(breaks = CORE_BANKS, labels = comma) + scale_colour_manual(values = COLS, name = NULL) +
    labs(x = "Item-bank size (log scale)", y = expression(paste("Out-of-sample ", R^2, " for difficulty (60 features)"))) + theme_paper() +
    guides(colour = guide_legend(nrow = 2))
  save_fig(p, "Figure_06_prediction_accuracy", 14, 7)
})
safe("Figure 7", {
  f <- rbind(s_sav[study == "sim_ref"], e_sav[study == EMP_PRIMARY])[condition %in% ALL_PRED]
  f <- f[, .SD[n == min(n)], by = study]
  f[, `:=`(Study = SLAB(study), Prior = factor(VARIANT_LAB[prior_variant], levels = rev(VARIANT_LAB)),
           Predictor = factor(plab(condition), levels = plab(ALL_PRED)))]
  p <- ggplot(f, aes(Predictor, Prior, fill = pct_rmse_reduction)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.1f", pct_rmse_reduction)), size = 4.2) + facet_wrap(~ Study) +
    scale_fill_gradient(low = "white", high = "#2166ac", name = "% RMSE\nreduction\n(n = 25)") + labs(x = NULL, y = NULL) +
    theme_paper() + theme(axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "right", panel.grid = element_blank())
  save_fig(p, "Figure_07_prior_families", 15, 7)
})
safe("Figure 8", {
  rows <- list()
  for (src in list(list(m = s_seed, st = intersect(c("sim_ref", "sim_ext_heteroscedastic"), unique(s_seed$study))), list(m = e_seed, st = EMP_PRIMARY)))
    for (st in src$st) rows[[length(rows) + 1]] <- rbind(
      paired_diff(src$m[study == st], "dualnet_shared_sd", "dualnet_decision", "iscore_b")[, measure := "Interval score gain"],
      paired_diff(src$m[study == st], "dualnet_shared_sd", "dualnet_decision", "logscore_b")[, measure := "Log score gain"])[, Condition := if (st == EMP_PRIMARY) SLAB(st) else clab(st)]
  f <- rbindlist(rows)
  p <- ggplot(f, aes(m, Condition, colour = measure)) + geom_vline(xintercept = 0, linetype = 2) +
    geom_errorbar(aes(xmin = lo, xmax = hi), width = .25, orientation = "y", position = position_dodge(.5)) +
    geom_point(size = 3.5, position = position_dodge(.5)) + scale_colour_manual(values = c("#1b9e77", "#7570b3"), name = NULL) +
    labs(x = "Improvement from item-specific prior SDs (mean and 95% CI)", y = NULL) + theme_paper()
  save_fig(p, "Figure_08_item_specific_uncertainty", 13, 6)
})
safe("Figure 9", {
  f <- rbind(s_sav[study == "sim_ref"], e_sav[study == EMP_PRIMARY])[prior_variant == "standard" & condition %in% ALL_PRED]
  f[, `:=`(Study = SLAB(study), Predictor = factor(plab(condition), levels = plab(ALL_PRED)))]
  p <- ggplot(f, aes(factor(n), harm_rate, fill = Predictor)) + geom_col(position = position_dodge(.85), width = .8) + facet_wrap(~ Study, scales = "free_x") +
    scale_y_continuous(labels = percent_format()) + scale_fill_manual(values = COLS, name = NULL) +
    labs(x = "Pretest responses per item", y = "Items where the prior hurt") + theme_paper() + guides(fill = guide_legend(nrow = 2))
  save_fig(p, "Figure_09_harm_rate", 15, 7)
})
safe("Figure 10", {
  f <- FC_EMP[study %in% EMP_SAMPLES & condition %in% FEATURE_PRED]
  f[, `:=`(Sample = SLAB(study), Predictor = factor(plab(condition), levels = plab(FEATURE_PRED)))]
  ## common y-axis for all samples (limits from all intervals, rounded to 2 points, always including 0)
  y_lim <- c(min(0, floor(min(f$lo, na.rm = TRUE) / 2) * 2), ceiling(max(f$hi, na.rm = TRUE) / 2) * 2)
  y_brk <- seq(y_lim[1], y_lim[2], by = 2)
  p <- ggplot(f, aes(factor(n), m, colour = Predictor)) + geom_hline(yintercept = 0, linetype = 2) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = .25, position = position_dodge(.6)) + geom_point(size = 3, position = position_dodge(.6)) +
    facet_wrap(~ Sample, scales = "free_y") +
    scale_y_continuous(limits = y_lim, breaks = y_brk, expand = expansion(mult = c(.02, .04))) +
    scale_colour_manual(values = COLS, name = NULL) +
    labs(x = "Pretest responses per item", y = "Feature contribution (percentage points)") + theme_paper() + guides(colour = guide_legend(nrow = 2))
  save_fig(p, "Figure_10_empirical_feature_contribution", 15, 7)
})
safe("Figure 11", {
  curve <- grep(paste0("^", EMP_PRIMARY, "_train[0-9]+$"), unique(e_savs$study), value = TRUE)
  st_all <- c(curve, EMP_PRIMARY)
  fc <- feature_contrib(e_savs[study %in% st_all & seed %in% EMP_SEEDS_SENS])[condition %in% c("lasso", "random_forest", "gradient_boosting", "dualnet_decision") & n == min(n)]
  fc[, `:=`(frac = suppressWarnings(fifelse(study == EMP_PRIMARY, 100, as.numeric(sub(".*_train", "", study)))), Predictor = plab(condition))]
  p <- ggplot(fc, aes(frac, m, colour = Predictor)) + geom_hline(yintercept = 0, linetype = 2) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 2, position = position_dodge(4)) + geom_line(position = position_dodge(4)) +
    geom_point(size = 3, position = position_dodge(4)) + scale_x_continuous(breaks = c(25, 50, 100)) + scale_colour_manual(values = COLS, name = NULL) +
    labs(x = "Training items used (% of available)", y = "Feature contribution at n = 25 (percentage points)") + theme_paper()
  save_fig(p, "Figure_11_training_size_curve", 12, 6.5)
})
safe("Figure 12", {
  f <- rbindlist(lapply(c("lasso", "random_forest", "gradient_boosting", "dualnet_decision"), function(cn) {
    p <- file.path(DIR_EMP, EMP_PRIMARY, "detail", paste0(cn, "_rep1"), "out_of_fold_predictions.csv")
    if (file.exists(p)) fread(p)[, Predictor := plab(cn)] }))
  lab <- f[, .(lab = sprintf("R\u00B2 = %.2f", 1 - sum((b_hat - b_ref)^2) / sum((b_ref - mean(b_ref))^2))), by = Predictor]
  p <- ggplot(f, aes(b_ref, b_hat)) + geom_abline(linetype = 2, colour = "grey50") + geom_point(aes(colour = Predictor), alpha = .35, size = 1.4) +
    geom_smooth(method = "lm", se = FALSE, colour = "black", linewidth = .6) +
    geom_text(data = lab, aes(label = lab), x = -Inf, y = Inf, hjust = -.1, vjust = 1.5, size = 5) + facet_wrap(~ Predictor) +
    scale_colour_manual(values = COLS, guide = "none") + coord_equal() + labs(x = "Reference difficulty", y = "Predicted difficulty (out-of-fold)") + theme_paper()
  save_fig(p, "Figure_12_empirical_predicted_vs_reference", 15, 6)
})
safe("Figure 13", {
  g <- e_grp[study == EMP_PRIMARY & condition %in% c("dualnet_decision", "lasso", "lasso_interactions", "random_forest", "gradient_boosting")][, Predictor := plab(condition)]
  p <- ggplot(g, aes(Predictor, group, fill = selection_rate)) + geom_tile(colour = "white") + geom_text(aes(label = sprintf("%.2f", selection_rate)), size = 4.5) +
    scale_fill_viridis_c(option = "mako", direction = -1, limits = c(0, 1), name = "Selection\nrate") + labs(x = NULL, y = NULL) +
    theme_paper() + theme(axis.text.x = element_text(angle = 25, hjust = 1), legend.position = "right")
  save_fig(p, "Figure_13_empirical_feature_groups", 12, 7)
})
safe("Figure 14", {
  lam <- rbind(s_lam[study == "sim_ref"], e_lam[study == EMP_PRIMARY])[condition == "dualnet_decision"][, Study := SLAB(study)]
  lam <- melt(lam, id.vars = c("Study", "n"), measure.vars = c("lam_b", "lam_la"))
  lam[, variable := fifelse(variable == "lam_b", "Difficulty", "Log discrimination")]
  p <- ggplot(lam, aes(factor(n), value, fill = variable)) + geom_hline(yintercept = 1, linetype = 2) + geom_boxplot(outlier.size = .6) +
    facet_wrap(~ Study) + labs(x = "Pretest responses per item", y = expression(paste("Empirical-Bayes scale factor ", lambda)), fill = NULL) + theme_paper()
  save_fig(p, "Figure_14_eb_lambda", 14, 6.5)
})
safe("Figure 15", {
  ld <- fread(file.path(DATA_DIR, "secondary_loadings.csv"))
  enr <- dict[variable == "L1" & label == "拓展思维", code]
  f <- rbind(ld[, .(x = mean_day, source = "Mean response date (days)", secondary)], ld[, .(x = p_correct, source = "Proportion correct", secondary)],
             ld[, .(x = jitter(as.numeric(n_answers > 1), .2), source = "Multiple blanks (0/1)", secondary)],
             ld[, .(x = jitter(as.numeric(kc_level1 %in% enr), .2), source = "Enrichment branch (0/1)", secondary)])
  p <- ggplot(f, aes(x, secondary)) + geom_point(alpha = .6, colour = "#2166ac") + geom_smooth(method = "lm", se = TRUE, colour = "black") +
    facet_wrap(~ source, scales = "free_x") + labs(x = NULL, y = "Loading on the second factor (fill-in items)") + theme_paper()
  save_fig(p, "Figure_15_dimensionality_diagnostic", 13, 8)
})
safe("Figure 16", {
  f <- rbind(s_summ[study == "sim_ref"], e_summ[study == EMP_PRIMARY], fill = TRUE)[grepl("^dualnet_decision($|_k[0-9]+$)", condition)][, Study := SLAB(study)]
  f[, k := suppressWarnings(fifelse(condition == "dualnet_decision", 10, as.numeric(sub(".*_k", "", condition))))]
  f <- melt(f, id.vars = c("Study", "k"), measure.vars = list(c("r2_b", "r2_loga"), c("r2_b_mcse", "r2_loga_mcse")), variable.name = "param", value.name = c("m", "s"))
  f[, param := c("Difficulty", "Log discrimination")[as.integer(param)]]
  p <- ggplot(f, aes(k, m, colour = param)) + geom_line(linewidth = 1) + geom_point(size = 3) +
    geom_errorbar(aes(ymin = m - 1.96 * s, ymax = m + 1.96 * s), width = .5) + facet_wrap(~ Study, scales = "free") +
    scale_colour_manual(values = c("#2166ac", "#b2182b"), name = NULL) + labs(x = "Number of selected features (k), dual-network", y = expression(R^2)) + theme_paper()
  save_fig(p, "Figure_16_dualnet_subset_size", 13, 6)
})
safe("Figure 17", {
  ## feature contribution against the number of training items: banks of different size
  ## versus the reference bank with a training set of the same size
  n0 <- min(FC_SIM$n)
  sc <- read_dirs(DIR_SIM, "split_counts.csv")[, .(train = mean(train)), by = study]
  ctrl <- grep("^sim_ctrl_train[0-9]+$", unique(FC_SIM$study), value = TRUE)
  if (!length(ctrl)) stop("no training-size control conditions")
  bank <- c(sprintf("sim_n%d_%s_p%d", setdiff(CORE_BANKS, REF_CELL$bank), REF_CELL$relation, REF_CELL$n_feat), "sim_ref")
  lab_bank <- "Item bank of that size"; lab_ctrl <- "Reference bank, reduced training set"
  f <- merge(FC_SIM[study %in% c(ctrl, bank) & n == n0 & condition %in% FEATURE_PRED], sc, by = "study")
  f[, Design := ifelse(study %in% ctrl, lab_ctrl, lab_bank)]
  f <- rbind(f, copy(f[study == "sim_ref"])[, Design := lab_ctrl])
  f[, Predictor := factor(plab(condition), levels = plab(FEATURE_PRED))]
  p <- ggplot(f, aes(train, m, colour = Design, linetype = Design)) + geom_hline(yintercept = 0, linetype = 2) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = .04, linetype = 1) + geom_line() + geom_point(size = 2.5) +
    facet_wrap(~ Predictor) + scale_x_log10(labels = comma) +
    scale_colour_manual(values = c("#2166ac", "#b2182b"), name = NULL) + scale_linetype_manual(values = c(1, 2), name = NULL) +
    labs(x = "Training items per fold (log scale)", y = sprintf("Feature contribution at n = %d (percentage points)", n0)) + theme_paper()
  save_fig(p, "Figure_17_training_size_control", 14, 8)
})

cat(sprintf("\nALL DONE (%s). Tables: %s  Figures: %s\n", fmt_dur(as.numeric(difftime(Sys.time(), t_all, units = "secs"))),
            normalizePath(DIR_TAB), normalizePath(DIR_FIG)))
cat("\n==================== RUN STATUS ====================\n"); print(STATUS)
if (!ONLY_OUTPUTS) fwrite(STATUS, file.path(ROOT_OUT, "run_status.csv"))
while (sink.number() > 0) sink()
close(RUN_LOG)
