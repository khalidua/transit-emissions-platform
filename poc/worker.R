# One local, trusted job per process. Each lane owns disjoint batches.
library(gtfs2emis)
library(gtfstools)
library(data.table)
setDTthreads(1)
stopifnot(as.character(getRversion())=="4.5.2",
          packageVersion("gtfs2emis")=="0.2.0", packageVersion("gtfs2gps")=="3.0-0",
          packageVersion("gtfstools")=="2.0.1")
args <- commandArgs(TRUE)
dir <- args[1]
lane <- as.integer(args[2])
settings <- readLines(file.path(dir, "ready"))
mode <- settings[1]
fleet <- settings[2]
lanes <- as.integer(settings[3])
network <- mode=="day"
if (network) {
  feed <- read_gtfs("data/day.zip", files=c("agency","calendar","calendar_dates",
                    "routes","trips","stops","stop_times","shapes"))
  date <- as.Date("2026-12-16")
  active <- feed$calendar[start_date<=date & end_date>=date & wednesday==1,service_id]
  ex <- feed$calendar_dates[date==as.Date("2026-12-16")]
  active <- setdiff(union(active,ex[exception_type==1,service_id]),ex[exception_type==2,service_id])
  bus <- feed$routes[route_type %in% c(3,700:716),route_id]
  ids <- sort(feed$trips[service_id %in% active & route_id %in% bus,trip_id])
  stopifnot(length(ids)==14693,!anyDuplicated(ids))
  parts <- split(ids,(seq_along(ids)-1)%/%2600)
} else {
  parts <- list(NULL)
}
years <- if (fleet=="A") 2015 else c(2015,2018)
vehicles <- data.frame(veh_type="BUS_URBAN_D",model_year=years,fuel="D",
                       fleet_composition=1/length(years))
if (mode=="model") {
  times <- fread(file.path(dir,"times.csv"))
  stopifnot(nrow(times)==48, all(times$seconds>0))
}
out <- file.path(dir,paste0("lane",lane))
for (i in seq(lane,length(parts),by=lanes)) {
  input <- if (network) filter_by_trip_id(feed,trip_id=parts[[i]]) else "data/sample.zip"
  activity <- transport_model(input,ncores=1,spatial_resolution=100)
  if (network) stopifnot(setequal(activity$trip_id,parts[[i]]))
  if (mode=="model") {
    matches <- vapply(seq_len(nrow(activity)),function(j)
      which(times$trip==activity$trip_id[j] & times$seq<=activity$stop_sequence[j] &
            times$endseq>activity$stop_sequence[j]),integer(1))
    ratio <- (times$scheduled/times$seconds)[matches]
    speed <- pmin(80,pmax(2,as.numeric(activity$speed)*ratio))
    activity$speed <- units::set_units(speed,"km/h")
  }
  inventory <- emission_model(activity,"ef_usa_moves",vehicles,"CO2",reference_year=2020,ncores=1)
  mass <- rowSums(as.data.frame(lapply(inventory$emi,as.numeric)))
  rows <- data.table(trip=activity$trip_id,seq=activity$stop_sequence,
                     km=as.numeric(activity$dist),g=mass)
  stopifnot(all(is.finite(mass)),sum(mass)>0,!anyDuplicated(rows[,.(trip,seq)]))
  fwrite(rows,paste0(out,".tmp"),append=i!=lane)
  rm(activity,inventory,rows)
  gc()
}
stopifnot(file.rename(paste0(out,".tmp"),out))
