# Fleet-average gtfs2emis factors per speed band, and 20,000 trips through emission_model() itself to check the lookup in co2.py.
#   Rscript src/ai1/phase2_2/co2_factors.R [output folder]      (after: python -m src.ai1.phase2_2.co2 fleet)
suppressMessages({library(gtfs2emis); library(data.table); library(units)})
stopifnot(packageVersion("gtfs2emis") == "0.2.0")
args <- commandArgs(TRUE)
out <- if (length(args)) args[1] else "data/interim/ai1_phase2_2"
fleet <- fread(file.path(out, "co2_fleet.csv"))
pollutants <- c("CO2", "NOx", "PM25")

db <- as.data.table(ef_usa_moves_db)
upper <- sort(as.numeric(unique(db[reference_year == 2020 & pollutant == "CO2", upper_speed_interval])))
middle <- pmax(1.5, c(0, head(upper, -1)) + 0.5 * diff(c(0, upper)))
bands <- data.table(upper = upper)[middle <= 120]
middle <- middle[middle <= 120]
for (p in pollutants) {
  e <- ef_usa_moves(pollutant = p, model_year = fleet$model_year, reference_year = 2020, speed = set_units(middle, "km/h"),
                    fuel = fleet$fuel, as_list = FALSE)
  bands[[p]] <- as.numeric(as.matrix(as.data.frame(lapply(e, as.numeric))) %*% fleet$share)
}
fwrite(bands, file.path(out, "co2_ef.csv"))

x <- fread(file.path(out, "co2_parity_in.csv"))
kmh <- pmin(80, pmax(2, 3.6 * x$dist_m / x$act))
# emission_model() needs an sf table; the location does not enter the calculation
trips <- sf::st_sf(dist = set_units(x$dist_m / 1000, "km"), speed = set_units(kmh, "km/h"),
                   geometry = sf::st_sfc(rep(list(sf::st_point(c(-71, 42))), nrow(x)), crs = 4326))
vehicles <- data.frame(veh_type = "Transit Bus", model_year = fleet$model_year, fuel = fleet$fuel, fleet_composition = fleet$share)
for (p in pollutants) {
  em <- emission_model(trips, "ef_usa_moves", vehicles, p, reference_year = 2020, ncores = 1)
  x[[p]] <- rowSums(sapply(em$emi, function(z) as.numeric(set_units(z, "g"))))
}
fwrite(x, file.path(out, "co2_parity_out.csv"))
print(bands)
