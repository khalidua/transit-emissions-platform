import subprocess, concurrent.futures
import os

os.makedirs("jars", exist_ok=True)


def get(t):
    g, a, v = t
    return subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "-o",
            f"jars/{a}.jar",
            f"https://repo.maven.apache.org/maven2/{g}/{a}/{v}/{a}-{v}.jar",
        ]
    ).returncode, a


with concurrent.futures.ThreadPoolExecutor(12) as pool:
    for result in pool.map(
        get,
        [
            (g, a, v)
            for g, v, aa in [
                ("org/postgresql", "42.7.8", "postgresql"),
                ("org/springframework/security", "6.5.6", "spring-security-crypto"),
                (
                    "org/springframework/boot",
                    "3.5.7",
                    "spring-boot spring-boot-autoconfigure",
                ),
                (
                    "org/springframework",
                    "6.2.12",
                    "spring-context spring-webmvc spring-web spring-jcl spring-core spring-beans spring-aop spring-expression",
                ),
                (
                    "org/apache/tomcat/embed",
                    "10.1.48",
                    "tomcat-embed-core tomcat-embed-el tomcat-embed-websocket",
                ),
                (
                    "com/fasterxml/jackson/core",
                    "2.19.2",
                    "jackson-databind jackson-core jackson-annotations",
                ),
                (
                    "io/micrometer",
                    "1.15.5",
                    "micrometer-observation micrometer-commons",
                ),
                ("jakarta/annotation", "2.1.1", "jakarta.annotation-api"),
                ("org/eclipse/jdt", "3.39.0", "ecj"),
            ]
            for a in aa.split()
        ],
    ):
        print(result)
