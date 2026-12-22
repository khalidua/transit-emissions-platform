# Compare four mixed-fuel profiles and their reversed-order equivalents.
library(gtfs2emis)
library(data.table)
setDTthreads(1)
stopifnot(packageVersion("gtfs2emis") == "0.2.0",
          packageVersion("gtfs2gps") == "3.0-0",
          packageVersion("gtfstools") == "2.0.1")

args <- commandArgs(TRUE)
if (length(args) != 1L) stop("Usage: mixed_fuel.R SAMPLE.zip")
activity <- transport_model(args[1L], ncores = 1, spatial_resolution = 100)
stopifnot(length(unique(activity$trip_id)) == 6L, nrow(activity) == 138L)

calculate <- function(year, fuel, share) {
    vehicles <- data.frame(veh_type = "BUS_URBAN_D", model_year = year,
                           fuel = fuel, fleet_composition = share)
    inventory <- emission_model(activity, "ef_usa_moves", vehicles, "CO2",
                                reference_year = 2020, ncores = 1)
    mass <- rowSums(as.data.frame(lapply(inventory$emi, as.numeric)))
    stopifnot(length(mass) == nrow(activity), all(is.finite(mass)))
    mass
}

diesel <- calculate(2015, "D", 1)
cat("Diesel reference (kg):", sum(diesel) / 1000, "\n")
max_difference <- 0
for (cng_year in c(2015, 2018)) {
    cng <- calculate(cng_year, "CNG", 1)
    for (diesel_share in c(0.5, 0.7)) {
        years <- c(2015, cng_year)
        fuel <- c("D", "CNG")
        shares <- c(diesel_share, 1 - diesel_share)
        expected <- diesel * shares[1] + cng * shares[2]
        for (order in list(1:2, 2:1)) {
            actual <- calculate(years[order], fuel[order], shares[order])
            difference <- max(abs(actual - expected))
            max_difference <- max(max_difference, difference)
            cat("CNG year:", cng_year, "diesel share:", diesel_share,
                "first fuel:", fuel[order[1]], "CO2 (kg):", sum(actual) / 1000,
                "max segment difference (g):", difference, "\n")
            stopifnot(isTRUE(all.equal(actual, expected, tolerance = 1e-10)))
        }
    }
}
cat("Eight mixed-fuel checks passed. Maximum segment difference (g):",
    max_difference, "\n")
