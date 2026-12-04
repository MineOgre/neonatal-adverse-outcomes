"""Official names of the ICD-10 and ATC codes among the model variables (for SI tables and figures).

    python analysis/code_names.py <importance_by_model.csv> <out.csv>

ICD-10 three-character categories (*_diagnosis): title in the WHO ICD-10 2019 browser
(icd.who.int/browse10/2019/en). ATC codes (*_childmed, *_mom): name in the WHO Collaborating Centre
ATC/DDD index (atcddd.fhi.no). Only the code is sent, nothing from the data. A code without an official
name is written with an empty name and reported; nothing is filled in by hand.
"""
import html
import re
import sys
import time
import urllib.request

import pandas as pd

ICD_URL = "https://icd.who.int/browse10/2019/en/GetConcept?ConceptId={}"
ATC_URL = "https://atcddd.fhi.no/atc_ddd_index/?code={}&showdescription=no"


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def icd_name(code):
    m = re.search(rf'id="{re.escape(code)}" class="code">{re.escape(code)}</a>\s*<span class="label">(.*?)</span>',
                  get(ICD_URL.format(code)), re.S)
    return clean(re.sub(r"<[^>]+>", "", m.group(1))) if m else ""


def atc_name(code):
    page = get(ATC_URL.format(code))
    m = re.search(rf"{re.escape(code)}&nbsp;</td><td><a [^>]*>([^<]*)</a>", page)  # level 5 (substance)
    if not m:
        m = re.search(rf'<b><a href="\./\?code={re.escape(code)}&showdescription=no">([^<]*)</a></b>', page)
    if not m:
        return ""
    name = clean(m.group(1))
    return name[0].upper() + name[1:].lower() if name.isupper() else name[0].upper() + name[1:]


def main(importance_csv, out_csv):
    variables = pd.read_csv(importance_csv)["variable"]
    rows = []
    for v in variables:
        code, _, kind = v.rpartition("_")
        if kind == "diagnosis":
            rows.append((v, code, "ICD-10", icd_name(code)))
        elif kind in ("childmed", "mom"):
            rows.append((v, code, "ATC", atc_name(code)))
        else:
            continue
        time.sleep(0.3)
    d = pd.DataFrame(rows, columns=["variable", "code", "system", "name"])
    d.to_csv(out_csv, index=False)
    empty = d[d["name"] == ""]
    print(f"{len(d)} codes, {len(empty)} without an official name: {', '.join(empty['code'])}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
