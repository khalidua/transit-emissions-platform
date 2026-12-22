# Independent MBTA partition benchmark; results are written to a local directory.
library(gtfs2emis)
library(gtfstools)
library(data.table)
setDTthreads(1)
stopifnot(packageVersion("gtfs2emis") == "0.2.0",
          packageVersion("gtfs2gps") == "3.0-0",
          packageVersion("gtfstools") == "2.0.1")

args <- commandArgs(TRUE)
if (length(args) != 5L) {
    stop("Usage: batches.R FEED.zip day|all BATCH_SIZE WORKERS OUTPUT_DIR")
}
mode <- match.arg(args[2L], c("day", "all"))
size <- as.numeric(args[3L])
workers <- as.numeric(args[4L])
stopifnot(is.finite(size), size >= 1, size == floor(size),
          is.finite(workers), workers >= 1, workers == floor(workers))
out <- args[5L]
stopifnot(!file.exists(out), dir.create(out, recursive = TRUE))

started <- proc.time()["elapsed"]
feed <- read_gtfs(args[1L], files = c("agency", "calendar", "calendar_dates",
                  "routes", "trips", "stops", "stop_times", "shapes"))
bus <- feed$routes[route_type %in% c(3, 700:716), route_id]
trips <- feed$trips[route_id %in% bus]
if (mode == "day") {
    service_date <- as.Date("2026-12-16")
    active <- feed$calendar[start_date <= service_date & end_date >= service_date &
                            wednesday == 1, service_id]
    exceptions <- feed$calendar_dates[date == service_date]
    active <- setdiff(union(active, exceptions[exception_type == 1, service_id]),
                      exceptions[exception_type == 2, service_id])
    trips <- trips[service_id %in% active]
}
ids <- sort(trips$trip_id)
stopifnot(length(ids) > 0L, !anyDuplicated(ids))
parts <- split(ids, (seq_along(ids) - 1L) %/% size)

vehicles <- data.frame(veh_type = "BUS_URBAN_D", model_year = c(2015, 2015),
                       fuel = c("D", "CNG"), fleet_composition = c(0.7, 0.3))
process_batch <- function(i) {
    input <- filter_by_trip_id(feed, trip_id = parts[[i]])
    activity <- transport_model(input, ncores = 1, spatial_resolution = 100)
    stopifnot(setequal(activity$trip_id, parts[[i]]))
    inventory <- emission_model(activity, "ef_usa_moves", vehicles, "CO2",
                                reference_year = 2020, ncores = 1)
    rows <- data.table(trip = activity$trip_id, seq = activity$stop_sequence,
                       km = as.numeric(activity$dist), speed = as.numeric(activity$speed),
                       g = rowSums(as.data.frame(lapply(inventory$emi, as.numeric))))
    stopifnot(all(is.finite(rows$g)), all(is.finite(rows$speed)),
              !anyDuplicated(rows[, .(trip, seq)]))
    fwrite(rows, file.path(out, sprintf("batch-%05d.csv", i)))
    data.table(batch = i, trips = length(parts[[i]]), segments = nrow(rows),
               km = sum(rows$km), g = sum(rows$g))
}

result <- parallel::mclapply(seq_along(parts), process_batch,
                             mc.cores = min(workers, length(parts)))
stopifnot(all(vapply(result, is.data.table, logical(1))))
summary <- rbindlist(result)
print(summary[, .(batches = .N, trips = sum(trips), segments = sum(segments),
                   km = sum(km), co2_kg = sum(g) / 1000)])
cat("Elapsed seconds:", proc.time()["elapsed"] - started, "\n")
fwrite(summary, file.path(out, "summary.csv"))
