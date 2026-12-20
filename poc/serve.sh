#!/usr/bin/env bash
set -eu
mkdir -p jobs classes
java -jar jars/ecj.jar -21 -cp "$(echo jars/*.jar | tr ' ' ':')" -d classes Demo.java
exec java -Xmx256m -cp 'classes:jars/*' transit.Demo --server.address=127.0.0.1 --server.port=18565 --spring.web.resources.static-locations=file:ui/dist/
