"""Run the cold-prompt generation comparison. Prints CSV, never generated text."""
import argparse
import csv
import json
import sys

from client import WORK, api, sha

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["fixed","adaptive"], help="label matching serve.sh")
parser.add_argument("--equal", action="store_true", help="192-token Korean control")
args = parser.parse_args()
props = api("props")
assert props["model_alias"] == "Muse-Glimmer-1.5-30B"
assert props["default_generation_settings"]["n_ctx"] == 262144
assert props["modalities"]["vision"]


def generate(ids, n):
    return api("completion", dict(prompt=ids, n_predict=n, temperature=0, seed=42,
                                  cache_prompt=False, ignore_eos=True, stream=False))


order = (["ko","cpp","cpp","ko","kcode","kcode"] if args.mode == "fixed" else
         ["kcode","ko","cpp","cpp","ko","kcode"])
if args.equal:
    order = ["ko"]
n = 192 if args.equal else 512
generate(json.loads((WORK / "ko.ids").read_text())[:3072], 24)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["mode","input","prompt_n","predicted_n","cache_n","pp","tg",
                 "draft_accepted","draft_n","input_sha","output_sha"])
for key in order:
    ids = json.loads((WORK / (key + ".ids")).read_text())
    r = generate(ids, n)
    t = r["timings"]
    assert len(ids) == t["prompt_n"] == 31744 and t["cache_n"] == 0
    assert t["predicted_n"] == n and t["draft_n"] > 0
    assert not r["content"].startswith(" to=self")
    writer.writerow([args.mode, key, len(ids), n, t["cache_n"], t["prompt_per_second"],
                     t["predicted_per_second"], t["draft_n_accepted"], t["draft_n"],
                     sha(ids), sha(r["content"])])
    sys.stdout.flush()
