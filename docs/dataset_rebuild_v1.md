# Dataset rebuilt from three upstream sources

The historical annotation pool and unified candidate have different
provenance. Their archived counts were 5,001 and 3,241 images. The
matching historical manifest, manual decisions, and legacy 1,416-image
Construction-PPE archive are unavailable. The two new directories have
independent version names and source metadata.

## Inputs

| Source | Downloaded revision | Raw images | Source boxes parsed |
| --- | --- | ---: | ---: |
| CSS | Roboflow v28 export, Kaggle version 3 | 2,801 | 38,352 |
| Construction-PPE | Ultralytics November 3, 2026, 12 classes | 1,000 | 14,863 |
| Pictor-PPE | Author's Drive crowd-sourced images, Approach 1 annotation | 784 | 4,185 |

Only 774 Pictor photos are listed in the Approach 1 source annotations.
The other ten are quarantined in the pool and lack an exported label
file in the candidate. CHV remains outside the build.

Keep the source URL, version, raw relative path and checksum alongside
each record. The mapping preserves the 16 class IDs in taxonomy.json.
CSS NO-Safety Vest maps to no_vest. Pictor H/V/W map to hardhat/vest/person.
The newer Construction-PPE adds source no_vest boxes and maps forklift to
the broader machinery class. Source label coverage varies by dataset.
An unannotated class is insufficient evidence of object or PPE absence.

## Outputs

- data/processed/annotation_pool16_rebuild_v1 contains every source
  image, COCO source annotations, manifest and build report. Use this
  tree for review.
- data/processed/unified16_rebuild_candidate_v1 contains train, val, test,
  COCO JSON and normalized YOLO labels. Use an absolute dataset.yaml
  path when passing it to Ultralytics.
- outputs/dataset_rebuild_20261210 contains the build and independent
  audit results.

The new candidate uses the downloadable source labels. Human review of
partial annotations, PPE geometry, out-of-domain images, and camera or
scene overlap remains pending. There are no ground-truth masks.
Use this version for detector integration and provisional data review.
Keep it separate from any approved final benchmark.

## Split and deduplication policy

Group exact SHA-256 copies, CSS variants sharing the part of the file
name before .rf., and perceptual matches within four bits on combined
horizontal/vertical 128-bit dHash and a 2% aspect ratio tolerance.
Preserve the upstream split where possible. Test takes precedence over
val and train when the source splits conflict. A group can contribute
multiple distinct train augmentations, while eval retains a representative
per group. Hold out old validation matches and their detected relatives
from train. Matched old validation photos keep their COCO and record IDs.
The new Construction-PPE source has no upstream test. Partition its
upstream validation groups deterministically by SHA-256 group ID parity
to supply provisional val and test with no group crossover.

There are 185 byte-identical matches with the recovered validation
archive (65 CSS and 120 Pictor). The 87 historical Construction-PPE
photos are preserved in the prior archive and lack byte-identical
matches in the new source. The rebuild exports freshly imported source
annotations for the 185 matches. To reproduce the old benchmark, use the
old COCO labels and manifest if they become available.

## Replay

On the approved Vast workspace with the recovered validation manifest:

    bash scripts/fetch_dataset_sources.sh
    .venv-runtime/bin/python -m src.build_dataset --plan
    .venv-runtime/bin/python -m src.build_dataset
    .venv-runtime/bin/python -m src.audit_rebuilt_dataset data/processed/unified16_rebuild_candidate_v1

Build refuses to overwrite an existing version. Use the archive hash in
the fetch script and the paths in the locked source configuration.
A changed source version requires a different candidate version.

## Recorded results

| Build | Images | Boxes |
| --- | ---: | ---: |
| Annotation pool | 4,585 | 57,400 |
| Candidate train | 3,865 | 50,991 |
| Candidate val | 329 | 2,807 |
| Candidate test | 336 | 3,034 |
| Candidate total | 4,530 | 56,832 |

All 16 classes have source instances in all three splits. The rare
negative classes in val/test have respectively no_gloves 98/105,
no_boots 83/95 and no_goggle 45/37. Review these labels before using them
as research targets. All three sources are present in every split.

The 55 pool-to-candidate exclusions consist of 10 unannotated Pictor
images, 41 conflicts with a held-out group, three same-group evaluation
redundancies and one relative of a retained historical validation photo.
All 4,530 candidate images were decoded and checked against their
manifest SHA-256. All emitted COCO boxes were checked against image
bounds and their YOLO counterparts. There were zero exact duplicate
candidate hashes and zero overlap among the 2,466 implemented groups
across splits. Separate semantic review and camera checks are pending.

The reconstructed dataset is larger than the old candidate because it
keeps source-labelled train variants within the same group and does not
replay historical removals whose decisions are missing. The new
Construction-PPE source is smaller than the legacy input, but has a
different image set and taxonomy definitions.
