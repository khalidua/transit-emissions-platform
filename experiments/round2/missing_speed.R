# Independent synthetic demonstration of partition-dependent speed imputation.
# A shape's representative speed is known distance divided by known travel time.
shape <- rep(seq_len(120L), each = 100L)
batch <- rep(rep(1:2, each = 50L), 120L)
distance <- rep(0.1, length(shape))
speed <- ifelse(batch == 1L, 10, 30)
missing <- seq.int(2L, length(speed), by = 4L)[seq_len(2591L)]
speed[missing] <- NA_real_
segments <- data.frame(shape, batch, distance, speed)

known <- segments[!is.na(segments$speed), ]
known$hours <- known$distance / known$speed

whole <- aggregate(cbind(distance, hours) ~ shape, known, sum)
whole$speed <- whole$distance / whole$hours

partial <- aggregate(cbind(distance, hours) ~ shape + batch, known, sum)
partial$speed <- partial$distance / partial$hours
partitioned <- merge(segments[missing, c("shape", "batch")],
                     partial[c("shape", "batch", "speed")],
                     by = c("shape", "batch"), sort = FALSE)
expected <- whole$speed[match(partitioned$shape, whole$shape)]
changed <- sum(abs(partitioned$speed - expected) > 1e-10)

# Reduce the additive partial statistics before calculating one speed per shape.
reduced <- aggregate(cbind(distance, hours) ~ shape, partial, sum)
reduced_speed <- reduced$distance / reduced$hours
stopifnot(changed == length(missing),
          isTRUE(all.equal(reduced_speed, whole$speed, tolerance = 1e-12)))

fixed_speed <- 20
whole_fixed <- replace(segments$speed, missing, fixed_speed)
batch_fixed <- segments$speed
for (id in unique(batch)) {
    affected <- which(batch == id & is.na(batch_fixed))
    batch_fixed[affected] <- fixed_speed
}
stopifnot(identical(whole_fixed, batch_fixed))

cat("Segments:", nrow(segments), "\n",
    "Missing speeds:", length(missing), "\n",
    "Partition-dependent replacements:", changed, "\n",
    "Fixed-speed consistency: PASS\n",
    "Two-pass consistency: PASS\n", sep = "")
