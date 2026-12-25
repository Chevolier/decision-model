"""List every installed Python distribution with its version and license, as a Markdown table.

Run it inside an image to refresh docs/dependencies/ (see THIRD_PARTY_LICENSES.md), e.g.
    docker run --rm -v $PWD:/repo --entrypoint python3 decision-model-sagemaker-serve:v4 -I /repo/scripts/list_licenses.py
The license is the package's own metadata (License-Expression, else License, else the License classifiers).
"""
import importlib.metadata as md
import sys


def license_of(m):
    expr = m.get("License-Expression")
    if expr:
        return expr
    lic = (m.get("License") or "").strip().splitlines()
    classifiers = [c.split(" :: ")[-1] for c in m.get_all("Classifier") or [] if c.startswith("License ::")]
    if lic and len(lic[0]) <= 60 and lic[0].upper() not in ("UNKNOWN", ""):
        return lic[0]
    return ", ".join(classifiers) or (lic[0][:60] + "..." if lic else "not stated")


rows = {}
for dist in md.distributions():
    name = dist.metadata.get("Name")
    if name:
        rows[name.lower()] = (name, dist.version, license_of(dist.metadata).replace("|", "/"))
print(f"Python {sys.version.split()[0]}, {len(rows)} distributions\n")
print("| Package | Version | License (from package metadata) |\n|---|---|---|")
for _, (name, ver, lic) in sorted(rows.items()):
    print(f"| {name} | {ver} | {lic} |")
