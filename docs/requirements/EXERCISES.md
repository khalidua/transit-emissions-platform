## A. Fleet comparison

FR-11, FR-15, FR-20, FR-24, FR-25

The browser and direct R runs agreed for both fleets and both speed sources. The prototype uses a reduced interval file. A separate check verified reciprocal bounds and rejected five invalid inputs. The full verification screen and general-purpose import remain design work.

## B. Staff access and saved results

FR-12, FR-13, FR-22, FR-28, FR-29, FR-36, FR-37, SEC-01, SEC-02, SEC-12

Staff signed in, submitted work, reopened results and tested role restrictions. A disabled account lost access through an existing session and stayed disabled across a Spring restart. The test used bcrypt at cost 12. The deployment design uses Argon2id.

## C. Service-day processing

NFR-P02, NFR-P09, NFR-P08

Six API runs saved the same day with one or two workers. Segment keys, distances and totals agreed. The test excludes map loading and container resource controls. Six successful runs cannot establish the long-term completion rate.

## D. Inputs and interactive views

FR-01, FR-03, FR-04, FR-16, FR-17, NFR-P01, NFR-P04, NFR-P05, SEC-04

Earlier prototypes exercised ZIP checks, timetable references, frequency expansion, filtering, maps and factor requests. Two frequency examples produced four departures each. Selected checks do not cover every unsafe archive, browser or local model.

## E. Recovery and integrity

FR-40, FR-44, FR-46, FR-47, NFR-P06, NFR-R01, NFR-R02

An earlier queue test admitted two jobs and held three. Invalid input produced no published mass. A separate restore recovered a parent link, stored value and file digest and detected a damaged copy. Complete identity and permission restoration remains a deployment test.

## F. Memory use

NFR-P07

The archive stress test recorded peak memory for individual R processes. It did not measure a full installation under two simultaneous user requests.

