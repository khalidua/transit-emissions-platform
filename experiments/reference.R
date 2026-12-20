library(gtfs2emis)
library(data.table)
setDTthreads(1)
stopifnot(packageVersion("gtfs2emis")=="0.2.0")
base=transport_model("sample.zip",ncores=1,spatial_resolution=100)
saveRDS(base,"base.rds")
stopifnot(length(unique(base$trip_id))==6,all(tapply(as.numeric(base$dist),base$trip_id,sum)>0))
out=list()
for(kind in c("intervals","learned")){
 if(!file.exists(paste0(kind,".csv")))next
 p=fread(paste0(kind,".csv"))
 matchrow=vapply(seq_len(nrow(base)),function(j)which(p$trip==base$trip_id[j]&p$seq<=base$stop_sequence[j]&p$endseq>base$stop_sequence[j]),integer(1))
 print(table(kind,exclude=NULL));print(table(p$mid[matchrow]==1))
 if(kind=="intervals")stopifnot(all(c(TRUE,FALSE)%in%(p$mid[matchrow]==1)))
 for(case in if(kind=="intervals")c("schedule","lo","mid","hi","reload") else c("lo","mid","hi")){
  t=if(case=="reload")readRDS("base.rds") else base
  v=as.numeric(t$speed)
  raw=if(case%in%names(p))v*p[[case]][matchrow] else v
  s=pmin(80,pmax(2,raw))
  stopifnot(all(is.finite(s)),identical(t$dist,base$dist),all(s>=2&s<=80))
  t$speed=units::set_units(s,"km/h")
  for(f in c("A","B")){
   yr=if(f=="A")2015 else c(2015,2018)
   fleet=data.frame(veh_type="BUS_URBAN_D",model_year=yr,fuel="D",fleet_composition=1/length(yr))
   e=emission_model(t,"ef_usa_moves",fleet,"CO2",reference_year=2020,ncores=1)
   g=rowSums(as.data.frame(lapply(e$emi,as.numeric)))
   dat=data.frame(kind,case,f,trip=t$trip_id,seq=t$stop_sequence,km=as.numeric(t$dist),speed=s,clipped=s!=raw,ef1=as.numeric(e$EF[[1]]),ef2=as.numeric(e$EF[[length(yr)]]),g)
   out[[length(out)+1]]=dat
   cat(kind,case,f,nrow(dat),sum(dat$km),sum(g),sum(dat$clipped),"\n")
  }
 }
}
fwrite(rbindlist(out),"rows.csv")
write.csv(installed.packages()[,c("Package","Version")],"versions.csv",row.names=FALSE)
sessionInfo()
