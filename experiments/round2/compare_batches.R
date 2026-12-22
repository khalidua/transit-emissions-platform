library(data.table)
setDTthreads(1)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: compare_batches.R RUN_A RUN_B")

read_run <- function(path) {
    manifest <- fread(file.path(path, "summary.csv"))
    files <- file.path(path, sprintf("batch-%05d.csv", manifest$batch))
    stopifnot(nrow(manifest) > 0L, !anyDuplicated(manifest$batch), all(file.exists(files)))
    rows <- rbindlist(lapply(files, fread, colClasses = c(trip = "character")))
    stopifnot(nrow(rows) == sum(manifest$segments), !anyDuplicated(rows[, .(trip, seq)]))
    setorder(rows, trip, seq)
    rows
}

a <- read_run(args[1L])
b <- read_run(args[2L])
stopifnot(identical(a$trip, b$trip), identical(a$seq, b$seq))
for (field in c("km", "speed", "g")) {
    cat(field, "maximum absolute difference:", max(abs(a[[field]] - b[[field]])), "\n")
    stopifnot(isTRUE(all.equal(a[[field]], b[[field]], tolerance = 1e-8)))
}
cat("Segment keys, distances, speeds and emissions agree.\n")
