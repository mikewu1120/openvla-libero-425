# B3 references from the first policy observation

All three BDDL goals specify `(On akita_black_bowl_1 plate_1)`. B3 addresses `akita_black_bowl_2`. We loaded each original LIBERO initial state, applied the same ten settling actions, then read the two MuJoCo root body positions and the reference object's position without rendering or querying the policy. All 30 physical-state SHA-256 fingerprints matched their archived round-one direct-command records.

| Original target task | Other bowl's BDDL region | B3 location | Other-to-reference horizontal distance | Starts with other bowl closer than target |
|---|---|---|---:|---:|
| Between the plate and ramekin | main_table_next_to_ramekin_region | next to the ramekin | 10.40–14.39 cm | 7/10 |
| Next to the ramekin | main_table_next_to_box_region | next to the cookie box | 10.14–14.27 cm | 10/10 |
| From table center | main_table_next_to_plate_region | next to the plate | 12.14–17.77 cm | 10/10 |

The three full B3 English instructions also appear among the official LIBERO-Spatial task strings. Each of the 30 pairs of measured bowl centers and each reference object's center was nearest to its own BDDL placement region center among all table regions with coordinates. The saved initial states include position jitter. The other bowl's center lay up to 2.67 cm beyond an edge of its nominal rectangular placement range, while remaining nearest that region's center.

The wording *next to* describes the official placement region. For task 0 states 1, 2 and 8, the target bowl between the ramekin and the plate is closer to the ramekin center than the other bowl is. These states can be flagged in later B3 analysis because both bowls are plausibly near the ramekin. For tasks 1 and 2 the other bowl was nearer its stated reference in all ten states.

The CSV contains the MuJoCo world XYZ coordinates in meters, horizontal distances in centimeters, BDDL bounds, nearest regions, the measured state hashes and the relative-proximity flag. The two JSON files carry the task-level summary and the mapping used by the condition preparer.
