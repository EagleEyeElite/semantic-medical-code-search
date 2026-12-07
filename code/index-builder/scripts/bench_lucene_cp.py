"""Shared: the indexer's classpath, resolved once and cached by Maven.

Used by bench-lucene.py and ann-recall.py, which both need to start a JVM with
the indexer on the path and neither of which is the builder.
"""
import subprocess
from pathlib import Path


def classpath(module_dir) -> str:
    module_dir = Path(module_dir)
    cp_file = module_dir / "target" / "dev-classpath.txt"
    if not cp_file.is_file():
        subprocess.run(["mvn", "-f", str(module_dir / "pom.xml"),
                        "dependency:build-classpath",
                        f"-Dmdep.outputFile={cp_file}", "-q"], check=True)
    return str(module_dir / "target" / "classes") + ":" + cp_file.read_text().strip()
