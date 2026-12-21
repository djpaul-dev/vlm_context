# COCO items: build report

Script: `internals/scripts/v1_coco_items.py`, seed 0. Source: COCO val2017, instance boxes and captions made by people. No model output is used.

## Count after every rule

| Step | Pairs or items | Images |
|---|---|---|
| images in val2017 | 5000 |  |
| with an annotated object | 4952 |  |
| image and category pairs, category not person | 11938 | 4934 |
| 1. no crowd annotation of the category | 11719 | 4896 |
| 2. one to three instances | 10305 | 4640 |
| 3. boxes cover 2% to 30% of the image, each at least 0.5% | 4444 | 2856 |
| 4. at least 4 tokens, at most 40% of the image's tokens | 4400 | 2839 |
| images with a present item |  | 2839 |
| images with a present and an absent item |  | 2839 |
| drawn at random, at most 40 present items per category |  | 1000 |
| present items | 1000 | 1000 |
| absent items | 1000 | 1000 |

## The items

| What | Value |
|---|---|
| present items, absent items, images | 1000, 1000, 1000 |
| absent kind | far 521, cooccur 479; both were possible on 959 images and alternate there |
| images where no same-supercategory candidate ever shares an image with X (treated as no `cooccur` candidate) | 89 of 2839 |
| images shared by X and the `cooccur` object in val2017, min / quartiles / max | 1 / 12 / 28 / 63.5 / 241 |
| instances of X per item | 1: 779, 2: 174, 3: 47 |
| valid control sets per item | 3: 799, 2: 188, 1: 4, 0: 9 |
| control 1 valid (the grown sets need it) | 800 |
| tokens in E, min / quartiles / max | 4 / 12 / 23 / 42 / 121 |
| E as a share of the image's tokens | 0.0133 / 0.0423 / 0.0885 / 0.158 / 0.333 |
| union of the boxes as a share of the image | 0.0201 / 0.0445 / 0.0877 / 0.16 / 0.3 |
| tokens per image | 72 / 260 / 260 / 300 / 400 |
| grids (rows x columns) | 15 x 20: 246, 13 x 20: 245, 20 x 15: 92, 20 x 13: 83, 12 x 16: 64, 14 x 20: 30; 50 shapes |
| grid computed from the image size against the processor's own | equal on 1000 of 1000 images |
| S400 | 400 items, `internals/data/coco_s400.json` |

## Captions

| Kind | Caption | Items that have it |
|---|---|---|
| present | `none` | 1000 |
| present | `human_names` | 690 |
| present | `human_silent` | 580 |
| present | `other_image` | 1000 |
| present | `asserted` | 1000 |
| present | `negated` | 1000 |
| present | `mention` | 1000 |
| absent | `none` | 1000 |
| absent | `human_any` | 1000 |
| absent | `other_names` | 1000 |
| absent | `asserted` | 1000 |
| absent | `negated` | 1000 |
| absent | `mention` | 1000 |

- `human_names`: the phrase that names X is the category's own name (or its plural) in 587 of 690 captions, and a synonym in the rest.
- `human_silent`: no phrase that names X, may refer to it or implies it (`names` and `maybe` in `internals/data/coco_synonyms.json`; "skier" is not silent on skis).
- `asserted`, `negated`, `mention`: "There is a tennis racket." "There is no tennis racket." "The question is about a tennis racket."

## Per category

| Category | X in the question | Present | with `human_names` | Absent, far | Absent, cooccur |
|---|---|---|---|---|---|
| bicycle | bicycle | 14 | 9 | 10 | 8 |
| car | car | 12 | 5 | 6 | 34 |
| motorcycle | motorcycle | 12 | 11 | 5 | 7 |
| airplane | airplane | 19 | 19 | 9 | 0 |
| bus | bus | 19 | 17 | 7 | 4 |
| train | train | 25 | 23 | 10 | 1 |
| truck | truck | 28 | 11 | 5 | 23 |
| boat | boat | 12 | 12 | 3 | 1 |
| traffic light | traffic light | 6 | 6 | 8 | 16 |
| fire hydrant | fire hydrant | 14 | 14 | 12 | 2 |
| stop sign | stop sign | 7 | 6 | 8 | 0 |
| parking meter | parking meter | 6 | 5 | 11 | 0 |
| bench | bench | 28 | 18 | 5 | 2 |
| bird | bird | 14 | 13 | 5 | 6 |
| cat | cat | 27 | 27 | 6 | 5 |
| dog | dog | 19 | 18 | 4 | 8 |
| horse | horse | 13 | 13 | 12 | 0 |
| sheep | sheep | 4 | 4 | 9 | 2 |
| cow | cow | 6 | 4 | 4 | 3 |
| elephant | elephant | 9 | 8 | 8 | 0 |
| bear | bear | 7 | 7 | 8 | 0 |
| zebra | zebra | 7 | 7 | 7 | 7 |
| giraffe | giraffe | 15 | 15 | 7 | 10 |
| backpack | backpack | 13 | 3 | 7 | 9 |
| umbrella | umbrella | 15 | 11 | 9 | 3 |
| handbag | handbag | 16 | 3 | 5 | 31 |
| tie | tie | 23 | 15 | 8 | 1 |
| suitcase | suitcase | 11 | 7 | 6 | 1 |
| frisbee | frisbee | 5 | 5 | 5 | 4 |
| skis | pair of skis | 13 | 11 | 4 | 0 |
| snowboard | snowboard | 5 | 4 | 6 | 7 |
| sports ball | ball | 2 | 1 | 4 | 5 |
| kite | kite | 16 | 16 | 8 | 12 |
| baseball bat | baseball bat | 13 | 9 | 8 | 1 |
| baseball glove | baseball glove | 4 | 1 | 6 | 1 |
| skateboard | skateboard | 15 | 15 | 11 | 1 |
| surfboard | surfboard | 18 | 17 | 5 | 2 |
| tennis racket | tennis racket | 24 | 21 | 12 | 2 |
| bottle | bottle | 26 | 9 | 6 | 16 |
| wine glass | wine glass | 8 | 3 | 3 | 0 |
| cup | cup | 28 | 5 | 12 | 37 |
| fork | fork | 13 | 6 | 3 | 2 |
| knife | knife | 9 | 4 | 9 | 4 |
| spoon | spoon | 12 | 6 | 3 | 1 |
| bowl | bowl | 21 | 8 | 5 | 18 |
| banana | banana | 4 | 4 | 6 | 0 |
| apple | apple | 5 | 4 | 3 | 6 |
| sandwich | sandwich | 6 | 5 | 9 | 8 |
| orange | orange | 6 | 2 | 2 | 1 |
| broccoli | broccoli | 6 | 5 | 6 | 1 |
| carrot | carrot | 8 | 5 | 6 | 1 |
| hot dog | hot dog | 6 | 4 | 11 | 1 |
| pizza | pizza | 9 | 9 | 3 | 0 |
| donut | donut | 6 | 5 | 9 | 0 |
| cake | cake | 13 | 10 | 7 | 0 |
| chair | chair | 36 | 14 | 6 | 41 |
| couch | couch | 16 | 9 | 3 | 15 |
| potted plant | potted plant | 17 | 1 | 3 | 18 |
| bed | bed | 13 | 10 | 5 | 8 |
| dining table | dining table | 25 | 15 | 5 | 17 |
| toilet | toilet | 24 | 20 | 4 | 0 |
| tv | television | 20 | 10 | 8 | 4 |
| laptop | laptop | 15 | 14 | 3 | 8 |
| mouse | computer mouse | 2 | 2 | 6 | 1 |
| remote | remote control | 7 | 7 | 4 | 5 |
| keyboard | keyboard | 13 | 7 | 8 | 2 |
| cell phone | cell phone | 13 | 12 | 3 | 6 |
| microwave | microwave | 3 | 1 | 10 | 0 |
| oven | oven | 13 | 3 | 4 | 11 |
| toaster | toaster | 0 | 0 | 6 | 0 |
| sink | sink | 20 | 18 | 9 | 3 |
| refrigerator | refrigerator | 9 | 1 | 11 | 1 |
| book | book | 12 | 5 | 5 | 21 |
| clock | clock | 16 | 16 | 10 | 1 |
| vase | vase | 10 | 10 | 5 | 2 |
| scissors | scissors | 2 | 1 | 4 | 0 |
| teddy bear | teddy bear | 11 | 9 | 5 | 0 |
| hair drier | hair dryer | 0 | 0 | 5 | 0 |
| toothbrush | toothbrush | 1 | 0 | 13 | 0 |

## Notes

- COCO's `tv` includes computer monitors, `dining table` most tables, `remote` game controllers, `cup` mugs and glasses, `oven` stoves. X in the question is the category name, so some present items ask about a narrower word than the label.
- COCO's labels miss some objects. Captions name an unannotated object in some images, so an object is used as absent only if no caption names it or may refer to it.
- The images carry the licences of their Flickr owners (listed in the instances file).
