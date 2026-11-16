"""Check that the qmake and Visual Studio test targets compile the same sources."""

from pathlib import Path
import re
import sys
from xml.etree import ElementTree


def main():
    tests = Path(__file__).resolve().parent
    project = ElementTree.parse(tests / "acmb-tests.vcxproj")
    visual_studio = {
        node.attrib["Include"].replace("\\", "/")
        for node in project.findall(".//{*}ClCompile[@Include]")
    }
    qmake = set(re.findall(r"^\s+(\S+\.cpp)\s*\\?\s*$", (tests / "acmb-tests.pro").read_text(), re.M))

    # App/main.cpp currently leaves the CLI parser entry point disabled.
    dormant = {"TestCliParser.cpp"}
    test_files = {path.name for path in tests.glob("Test*.cpp")} - dormant
    problems = {
        "Missing from qmake": visual_studio - qmake,
        "Missing from Visual Studio": qmake - visual_studio,
        "Unlisted test source": test_files - (qmake & visual_studio),
        "Source file does not exist": {
            name for name in qmake | visual_studio if not (tests / name).is_file()
        },
    }
    for label, paths in problems.items():
        for path in sorted(paths):
            print(f"{label}: {path}", file=sys.stderr)
    return int(any(problems.values()))


if __name__ == "__main__":
    sys.exit(main())
