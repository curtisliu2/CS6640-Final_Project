# Main prompt coverage: v1 versus v2

Counts below mean prompts mentioning a feature, not generated tile counts or achieved prompt adherence. Features overlap within prompts.

| Feature | V1 | V2 |
| --- | ---: | ---: |
| Cannons | 45 | 103 |
| Upside down pipes | 46 | 90 |
| Descending staircases | 14 | 40 |
| Irregular block clusters | 32 | 90 |
| Rectangular block clusters | 103 | 154 |
| Question blocks | 158 | 237 |
| Loose blocks | 224 | 269 |
| Towers | 91 | 146 |
| Ascending staircases | 67 | 126 |
| Several enemies | 20 | 48 |
| One enemy | 131 | 98 |
| Two enemies | 115 | 116 |
| A few enemies | 118 | 101 |
| Ceilings | 79 | 96 |
| Coin lines | 104 | 91 |
| Enemy count unspecified | 116 | 137 |

V2 has 500 unique descriptions: 400 leave floor structure unspecified, and 100 retain floor/gap patterns (25 of each). Short floor-unspecified descriptions were reduced from 80 to 40; 3-4 phrase descriptions stay at 160, and 5+ phrase descriptions increase from 160 to 200.

Enemy count unspecified means the prompt omits that topic; it does not explicitly request no enemies. Several-enemy descriptions were increased while retaining one-enemy, two-enemy, and a-few-enemies examples.

## Supported assets and limits

The clone contains rendering sheets such as enemysheet.png and itemsheet.png, but the generator output alphabet is defined by `MarioDiffusion Clone/datasets/smb.json`, not by every sprite in those images. Its 13 tiles are: empty space, ground, breakable blocks, two question-block states, generic enemy E, four pipe pieces, cannon top/body, and coins.

The regular caption generator counts E as enemy/enemies and combines both question-block states under question blocks. Named enemy species, mushrooms, fire flowers, and distinctions between question-block contents are not separately controllable through this pretrained checkpoint. Cannons, pipe orientation, stairs, towers, platforms, and block clusters provide supported variety without changing the model.

All V2 prompts come from existing regular training captions, with only floor phrases removed for unspecified prompts. Rare supported features are deliberately oversampled. This changes the prompt distribution and may change playability rates; A* still supplies labels.

## Versioning

V1 prompts and provenance are archived as `main_prompts_v1.json` and `main_prompts_v1_selection.json`. The stopped `data/main_dataset.jsonl` still contains 130 V1 scenes; its manifest matches that archive. V2 uses IDs m2_001-m2_500 and a separate output, `data/main_dataset_v2.jsonl`. The V2 run has completed all 5,000 scenes; see `../data/main_dataset_v2_review.md` for the review.

There are 88 exact prompt texts shared between V1 and V2. Do not combine records across versions without grouping identical prompts and layouts to prevent split leakage.

## Example V2 descriptions

- `m2_003`: two enemies. two cannons. one pipe. two loose blocks.
- `m2_002`: giant gap with two chunks of floor. one enemy. two coins. one coin line. one descending staircase. one pipe. one tower.
- `m2_007`: one enemy. one cannon. a few coins. one coin line. one irregular block cluster. two loose blocks.
- `m2_017`: two enemies. several question blocks. one platform. one upside down pipe. one pipe. two loose blocks.
- `m2_005`: several enemies. several question blocks. several platforms. a few rectangular block clusters.
