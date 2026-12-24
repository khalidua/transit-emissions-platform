# gtfs2emis for one pilot agency: every distinct bus trip once, weighted by the days it runs in the fiscal year.
#   Rscript src/ai3/pilot_run.R <ntd_id> [output folder]     (after: python -m src.ai3.pilot prepare <ntd_id>)
suppressMessages({library(gtfs2emis); library(gtfstools); library(data.table); library(jsonlite)})
setDTthreads(1)
stopifnot(packageVersion("gtfs2emis") == "0.2.0")
args <- commandArgs(TRUE)
ntd <- args[1]
dir <- file.path(if (length(args) > 1) args[2] else "data/interim/ai3_step2", ntd)
info <- fromJSON(file.path(dir, "prepare.json"))
trips <- fread(file.path(dir, "trips.csv"), colClasses = list(character = c("trip_id", "route_id", "service_id", "shape_id")))
t0 <- Sys.time()

feed <- read_gtfs(info$zip)
stopifnot(all(trips$trip_id %in% feed$trips$trip_id))
fleet_of <- function(name) {
  f <- fread(file.path(dir, name))
  data.frame(veh_type = "Transit Bus", model_year = f$model_year, fuel = info$fuel, fleet_composition = f$share)
}
fleets <- list(co2 = fleet_of("fleet.csv"), co2_by_miles = fleet_of("fleet_by_miles.csv"))

parts <- split(trips$trip_id, (seq_along(trips$trip_id) - 1) %/% 1000)
res <- list()
for (i in seq_along(parts)) {
  tp <- transport_model(filter_by_trip_id(feed, trip_id = parts[[i]]), ncores = 1)
  one <- NULL
  for (n in names(fleets)) {
    em <- emission_model(tp_model = tp, ef_model = "ef_usa_moves", fleet_data = fleets[[n]], pollutant = "CO2", reference_year = 2020, ncores = 1)
    # em$emi: one column per model year, in grams, one row per road segment of each trip
    d <- data.table(trip_id = as.character(em$tp_model$trip_id), km = as.numeric(units::set_units(em$tp_model$dist, "km")),
                    kmh = as.numeric(units::set_units(em$tp_model$speed, "km/h")),
                    g = rowSums(sapply(as.data.table(em$emi), function(x) as.numeric(units::set_units(x, "g")))))
    s <- d[, .(km = sum(km), hours = sum(km / kmh), g = sum(g), at_limit_km = sum(km[kmh <= 2 | kmh >= 80]), na_rows = sum(is.na(g))), by = trip_id]
    if (is.null(one)) one <- s[, .(trip_id, km, hours, at_limit_km, na_rows)]
    one[s, on = "trip_id", (n) := i.g]
  }
  res[[i]] <- one
  rm(tp, em); invisible(gc())
  cat("part", i, "of", length(parts), nrow(one), "trips,", round(as.numeric(Sys.time() - t0, units = "secs")), "s\n")
}
r <- merge(trips, rbindlist(res), by = "trip_id", all.x = TRUE)
fwrite(r, file.path(dir, "trip_results.csv"))
missing <- r[is.na(km)]
out <- list(ntd_id = ntd, seconds = as.numeric(Sys.time() - t0, units = "secs"), trips = nrow(r), trips_missing = nrow(missing),
            trips_missing_share_of_year = sum(missing$days) / sum(r$days), na_rows = sum(r$na_rows, na.rm = TRUE),
            km_year = sum(r$km * r$days, na.rm = TRUE), hours_year = sum(r$hours * r$days, na.rm = TRUE),
            share_km_at_speed_limit = sum(r$at_limit_km * r$days, na.rm = TRUE) / sum(r$km * r$days, na.rm = TRUE),
            co2_t = sum(r$co2 * r$days, na.rm = TRUE) / 1e6, co2_t_fleet_by_miles = sum(r$co2_by_miles * r$days, na.rm = TRUE) / 1e6)
write_json(out, file.path(dir, "result.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
print(unlist(out))
