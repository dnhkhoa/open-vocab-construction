# Review recovered site images

Use the original JPEGs in data/recovered_validation/images. Match rows
by record_id and coco_image_id. Treat boxes and masks in outputs as
suggestions for review. The review is complete only when a human has
checked unlabeled objects as well as predictions, and the approved
annotation export is linked to the same image IDs.

## PPE states requiring special care

- no_vest — A reliably visible upper torso without a qualifying vest.
  Draw the torso region following the agreed annotation geometry. Mark
  a full-person prediction as a localization error when the reference
  region is the upper torso.
- no_gloves — Review a visible hand. Low-resolution or obstructed hands
  remain indeterminate. A glove-colored material can resemble skin
  and either hand may be obscured.
- no_boots — Review the visible foot and footwear. A box over a shoe
  alone does not establish whether the shoe qualifies as safety footwear.
  Indeterminate examples stay separate from confirmed absence.
- no_goggle — Review the visible eye region. Require sufficient evidence
  to distinguish goggles, glasses and an obstructed face. A welding
  shield can obscure vision of the underlying goggles.

Agree with the team on box geometry, sampling, minimum visible detail,
and PPE definitions before adding new benchmark classes. Use validation
for prompt development. Create a separate verified training split before
any fine-tuning, with an image/group duplicate check against val/test
and all human-reviewed labels mapped to the declared taxonomy.

A detector prompt can find a body region even when it cannot establish
a PPE state. For tiny or occluded regions, record unknown rather than
inferring absence from a missed positive detection.
