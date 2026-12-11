# Shared by gies/gies.R, icp/icp.R, cam/cam.R: reads what common.write_for_r wrote.
#   X.bin       raw little-endian float64, row-major, n x p
#   target.txt  one integer per row: -1 = observational, v = hard intervention on (0-based) node v
read_input <- function(in_dir, n, p) {
  con <- file(file.path(in_dir, "X.bin"), "rb")
  x <- readBin(con, what = "double", n = n * p, size = 8, endian = "little")
  close(con)
  stopifnot(length(x) == n * p)
  X <- matrix(x, nrow = n, ncol = p, byrow = TRUE)
  target <- scan(file.path(in_dir, "target.txt"), what = integer(), quiet = TRUE)
  stopifnot(length(target) == n)
  list(X = X, target = target)
}

write_matrix <- function(m, path) {
  write.table(m * 1, path, row.names = FALSE, col.names = FALSE, sep = ",")
}
