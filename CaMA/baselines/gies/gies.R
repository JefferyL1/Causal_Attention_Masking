# GIES (Hauser & Buehlmann, JMLR 2012) through the authors' implementation, pcalg::gies, called exactly as the pcalg
# documentation does for interventional Gaussian data:
#   score <- new("GaussL0penIntScore", data, targets, target.index, lambda)   (l0-penalised Gaussian likelihood;
#                                                                              lambda = 0.5 log(n) = BIC by default)
#   fit   <- gies(score, phase = ..., iterate = ..., maxDegree = ...)
# Writes essgraph.csv (the estimated interventional essential graph: m[i, j] = 1 iff i -> j or i - j, so an
# undirected edge appears in both directions) and repr.csv (fit$repr, one DAG of that equivalence class).
#
# Usage: Rscript gies.R <in_dir> <out_dir> <n> <p> <lambda: "bic" or a number> <phases, comma-separated> <iterate 0/1>
#                       <maxDegree, 0 = none>
args <- commandArgs(trailingOnly = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(script_dir, "..", "r_common.R"))
suppressPackageStartupMessages(library(pcalg))

in_dir <- args[1]; out_dir <- args[2]; n <- as.integer(args[3]); p <- as.integer(args[4])
lambda_arg <- args[5]; phases <- strsplit(args[6], ",")[[1]]; iterate <- as.logical(as.integer(args[7]))
max_degree <- as.integer(args[8])

d <- read_input(in_dir, n, p)
# pcalg's interventional data: a list of target sets (1-based; the observational one is integer(0)) and, per row,
# the index of its target set in that list.
tvals <- sort(unique(d$target[d$target >= 0]))
targets <- c(list(integer(0)), lapply(tvals, function(v) as.integer(v + 1)))
target.index <- ifelse(d$target < 0, 1L, match(d$target, tvals) + 1L)
lambda <- if (lambda_arg == "bic") 0.5 * log(nrow(d$X)) else as.numeric(lambda_arg)
cat(sprintf("GIES: n=%d p=%d target sets=%d lambda=%g phases=%s iterate=%s maxDegree=%d\n",
            n, p, length(targets), lambda, paste(phases, collapse = ","), iterate, max_degree))

score <- new("GaussL0penIntScore", data = d$X, targets = targets, target.index = target.index, lambda = lambda)
t0 <- proc.time()[["elapsed"]]
fit <- gies(score, phase = phases, iterate = iterate,
            maxDegree = if (max_degree > 0) max_degree else integer(0))
cat(sprintf("gies() took %.1f s\n", proc.time()[["elapsed"]] - t0))
write_matrix(as(fit$essgraph, "matrix"), file.path(out_dir, "essgraph.csv"))
write_matrix(as(fit$repr, "matrix"), file.path(out_dir, "repr.csv"))
writeLines(sprintf("%.6f", proc.time()[["elapsed"]] - t0), file.path(out_dir, "gies_seconds.txt"))
