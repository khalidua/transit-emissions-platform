# Verify each MOVES factor group against the installed package's public API.
library(gtfs2emis)
library(data.table)
setDTthreads(1)
stopifnot(packageVersion("gtfs2emis") == "0.2.0")

args <- commandArgs(TRUE)
if (length(args) != 1L) stop("Usage: catalogue.R OUTPUT.json")

data(ef_usa_moves_db, package = "gtfs2emis")
db <- as.data.table(ef_usa_moves_db)
keys <- c("fuel_type", "reference_year", "model_year", "pollutant")
groups <- db[, .(rows = list(.I)), by = keys]

accepted <- logical(nrow(groups))
comparisons <- 0L
for (i in seq_len(nrow(groups))) {
    group <- groups[i]
    factors <- db[group$rows[[1L]]][order(id_speed)]
    speeds <- units::set_units(as.numeric(factors$upper_speed_interval), "km/h")
    result <- tryCatch(
        ef_usa_moves(pollutant = group$pollutant,
                     model_year = as.numeric(group$model_year),
                     reference_year = as.numeric(group$reference_year),
                     speed = speeds, fuel = group$fuel_type, as_list = FALSE),
        error = function(e) NULL
    )
    if (is.null(result)) next
    actual <- as.numeric(result[[1L]])
    expected <- as.numeric(factors$ef)
    if (length(actual) != length(expected) ||
        any(!is.finite(actual)) ||
        !isTRUE(all.equal(actual, expected, tolerance = 1e-10))) {
        stop("Factor mismatch for ", paste(unlist(group[, ..keys]), collapse = "/"))
    }
    accepted[i] <- TRUE
    comparisons <- comparisons + length(actual)
}

catalogue <- groups[accepted, ..keys]
setorderv(catalogue, keys)
cat("Database combinations:", nrow(groups), "\n",
    "Verified usable combinations:", nrow(catalogue), "\n",
    "Verified CO2 combinations:", catalogue[pollutant == "CO2", .N], "\n",
    "Factor comparisons:", comparisons, "\n")
stopifnot(nrow(groups) == 12384L, nrow(catalogue) == 8870L,
          catalogue[pollutant == "CO2", .N] == 511L, comparisons == 141920L)
jsonlite::write_json(catalogue, args[1L], pretty = TRUE, dataframe = "rows")
