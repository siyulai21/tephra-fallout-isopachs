# Preserve an unfinished prospective experiment

The [offline packer](../../../benchmarks/wrapped_angular/calibration_handoff.py) moves a verified subset of the [252 planned fits](DESIGN.md) between trusted local directories. **A package contains readable forecasts.** Keep it off public branches, release pages, shared folders and logs. This code provides no encryption, upload or external retention. Use only authorized private storage. A scratch copy in one execution environment may disappear with that environment.

## Create one complete snapshot

Use the tested Python environment and the [candidate snapshot](RUNS.md#model-snapshots) for all modes. The commands below start at the project root after setting `work` as in that guide. Use real Linux directories without symlinks or traversal. Each immediate parent used by the packer and restorer must be owned by the current user with no group or other access. Prepare a fresh directory for this snapshot. Keep workers writing to their own paths and pause further joins **into this snapshot** until packing finishes.

```sh
vault="$work/private"
mkdir -m 700 "$vault"
python -m benchmarks.wrapped_angular.calibration_join \
  --inputs "$work/worker-a" "$work/worker-b" --output "$vault/joined"
python -m benchmarks.wrapped_angular.calibration_handoff pack \
  --run "$vault/joined" --archive "$vault/checkpoint.zip"
```

The tool prints the count and SHA-256 only. Keep the digest and count in a separately trusted record with the protocol and driver revisions. For a subsequent snapshot, join the previous verified tree and all new workers into a different destination. Use a new archive path and optionally `--parent-sha256` with the earlier digest. This field records declared ancestry. The tool checks its syntax only. Keep the original files until a fresh restore succeeds.

## Verify, recover and resume

Use a separate private parent directory on the receiving side. Place the original archive bytes in it using approved private storage and obtain `expected` from the trusted record. Do not compute the expected value from the copy being verified. The restore command refuses an existing output directory. It writes only inside its new destination. Reject any failed attempt, including an output with an `.INCOMPLETE` marker. Diagnose the storage or environment problem, retain the source and try a fresh destination.

```sh
python -m benchmarks.wrapped_angular.calibration_handoff restore \
  --archive "$vault/checkpoint.zip" --output "$vault/recovered" \
  --sha256 "${expected:?Use the independently retained SHA-256}"
python -m benchmarks.wrapped_angular.calibration_checkpoint --run "$vault/recovered"
```

Require the recorded count and a successful check. The checkpoint reader, joiner and prospective runner refuse the `.INCOMPLETE` marker, even a broken link or a marker left after every mode folder was moved. Never remove it to bypass a failed restoration. A warning is a completed provisional fit and stays in the experiment. An array without its matching receipt was never included. Resume using disjoint workers for missing fits, or a single [trial runner](RUNS.md#prospective-trials) with the verified directory as its output. Keep the identical model, frozen inputs, runtime and budgets. Use the [joiner and checkpoint reader](RUNS.md#restart-and-verify) with `--complete` before scoring or releasing anything. The offline package itself is never a public study artifact.

## What the checks establish

The [format reader](../../../benchmarks/wrapped_angular/calibration_handoff_format.py) derives the permitted member paths from the registered design. The canonical manifest records the design, input, model and engine fingerprints, each file's size and SHA-256, and the total number of fit pairs. It admits one engine record per included mode and only complete receipt and array pairs. The reader bounds outer and nested ZIP directories, entry lengths, array shapes, types and finite values. It checks each member before writing and repeats verification of the original archive digest and restored tree. The numerical receipt checks verify the recorded fit decisions and runtime agreement without calculating accuracy against truth.

The package requires trusted quiescent source files and private local storage that supports exclusive links, permissions, atomic renames and file and directory synchronization. It rejects linked files and never calls general ZIP extraction. An interruption can leave temporary files, an extra hard link or an incomplete destination. Preserve the last known valid copy and verify every restoration independently. SHA-256 detects changes against a trusted digest. It cannot authenticate an untrusted sender, recover a lost copy, prove which code ran in an earlier process, or guarantee durability of the underlying storage.
