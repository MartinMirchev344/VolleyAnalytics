# VolleyAnalytics

Offline volleyball video analysis for a small ABLE Mentor showcase. The target is a
permitted, fixed-camera rally with court-aware anonymous player tracks, a
volleyball-specific ball detector, candidate action events, and human-reviewed
scoring. Raw footage and generated video stay in local storage; PostgreSQL stores
metadata, predictions, and reviews.

## Status

The pipeline runs end to end on one permitted match: Pirin Razlog vs Metalurg Pernik
(U20). The video is 78 minutes from one fixed camera behind an end line, and the
pipeline follows Metalurg Pernik.
- **Box score:** the pipeline reads the hall scoreboard and detects actions on both halves
  of the court and the ball. From these it builds an AI box score in PostgreSQL
  (`match-detect`, `match-import`, `stats`).
- **Point review:** a person checks how each point was won in the web app (`review`).
  All 128 points of the match are reviewed.
- **Touch check and jersey numbers:** in the web app (`jerseys`) a person rejects touches
  that were none of the followed team's, corrects wrong skills, and gives each touch its
  player's number, so `stats` has per-player rows.
- **Rally render:** `render-rally` shows one rally with tracked players, the ball path,
  the touches the model saw and the point. The showcase rally is set 1 #10, a 7:3 kill
  at 7:06.8–7:16.5.

There is no second match yet, so every number below comes from this one recording. Its
permission record allows private development and evaluation only, so no footage, frames
or rendered video are published.

## Quick start

Use Python 3.11 and a local virtual environment. See [setup](docs/setup.md) for the
tested environment, optional CUDA packages, and database commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m volleyanalytics --help
.\.venv\Scripts\python.exe -m volleyanalytics doctor
.\.venv\Scripts\python.exe -m volleyanalytics inspect --input data/matches/match-01/match-01.mp4
```

Keep each match recording under `data/matches/<match>/` (ignored by Git). With
`DATABASE_URL` and `VOLLEYANALYTICS_STORAGE_ROOT` set (see [setup](docs/setup.md))
and migrations applied, register it in PostgreSQL without copying the file:

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics import-video --file data/matches/match-01/match-01.mp4
```

Match statistics live in PostgreSQL as rallies and graded touches; the box score
(per-player points, serve, reception, attack and block, team totals, set scores and
partials) is computed from them on request. Figures from unreviewed AI records are
labelled as estimates. See [database design](docs/database.md#statistics).

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics stats --match-id <match-uuid>
.\.venv\Scripts\python.exe -m volleyanalytics stats --match-id <match-uuid> --reviewed-only --format json
```

Model quality is measured on frames from the match labelled by a person. `label-export`
prepares frames pre-filled with model boxes and `label-studio` starts a local labelling
tool; see [labelling](docs/setup.md#labelling-label-studio). For actions,
`label-actions-export` cuts match stretches into clips on which a person marks each touch
(serve, reception, set, attack, block, dig, freeball) on the video timeline.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics label-actions-export --input <match.mp4> --permission-record <permission.json> --output data/labeling/actions-01 --clip 14:00-17:00 --clip 60:00-63:00
```

`evaluate-actions` runs an action model on every frame of the marked clips, keeps
detections on one half of the court (each clip uses the calibration valid for its time),
joins detections of one class on neighbouring frames into events, and matches them to
the marks within a time tolerance. Reception, dig and freeball count as the model's
"defense", attack as "spike". The report gives precision and recall per class, which
skills were mistaken for which, and the time of every miss and false event. Detections
are saved beside the report, so `--detections` scores them again under other clean-up
rules (`--min-confidence`, `--min-frames`, `--max-gap`, `--serve-absorbs-sec`) without
running the model. A block is a brief touch at the net that the models see on few
frames, so `--block-min-frames` may let blocks count from fewer frames than the rest.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics evaluate-actions --labels data/labeling/actions-01/export.json --input <match.mp4> --permission-record <permission.json> --model-manifest data/models/<actions-model>/model.json --calibration <court-a.json> 0:00-51:50 --calibration <court-b.json> 52:20-3:00:00 --device 0 --output outputs/eval/actions.json
```

Ball gating drops actions the ball never reaches: a player jumping or crouching between
rallies looks like a touch to the action model. `clip-balls` runs a ball model over the
same clips once; `--balls` with `--ball-margin` then keeps an event only if a moving ball
(balls lying still and one-frame hits are ignored) comes within that many player-box
heights of the player during the event, give or take `--ball-window-sec`.

`--scoreboard` (a `scoreboard-read` report) names each touch by its place in the
rally and scores by skill. The scoreboard changes after every rally, so each gap
between two changes holds one rally, served by the winner of the earlier point; the
near team of each set is the one serving where near-side serves are seen (teams change
ends after every set, so a set with none takes the other team). In a rally the
opponent serves, near "serves" are dropped and the first touch is the reception
(the models often take a forearm reception for a set; when the first set goes
straight into an attack, the missed reception is added about 1.5 s before it).
Later defensive touches are digs. In a rally the near team serves, only the last
serve before the first touch is kept. A spike or set whose player stands within 3.5 m of
the near end line counts as that serve, placed by the clip's court calibration: a jump
serve looks like an attack and a toss like a set. Checked jump serves stood 0.5-1.9 m
inside the line and attacks 6.7 m or more. A serve seen in the first 5 s after the score
changes is dropped, since the server is still being handed the ball (marked serves came
9-28 s after the change).

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics clip-balls --labels data/labeling/actions-01/export.json --input <match.mp4> --permission-record <permission.json> --model-manifest data/models/<ball-model>/model.json --image-size 960 --device 0 --output outputs/eval/actions-01-balls.json
.\.venv\Scripts\python.exe -m volleyanalytics evaluate-actions --detections outputs/eval/actions-detections.json --balls outputs/eval/actions-01-balls.json --ball-margin 0.25 --min-confidence 0.55 --min-frames 3 --block-min-frames 2 --max-gap 8 --serve-absorbs-sec 1.5 --output outputs/eval/actions-gated.json
.\.venv\Scripts\python.exe -m volleyanalytics evaluate-actions --detections outputs/eval/actions-detections.json --balls outputs/eval/actions-01-balls.json --ball-margin 0.25 --ball-min-confidence 0.5 --min-confidence 0.55 --min-frames 3 --block-min-frames 2 --max-gap 8 --serve-absorbs-sec 1.5 --scoreboard outputs/scoreboard/read-v1.json --output outputs/eval/actions-ordered.json
```

`evaluate` scores a player or ball model against labelled frames: a Label Studio export
or a YOLO-format dataset such as a VolleyVision export. Players match by box overlap
(IoU ≥ 0.5) and the ball by centre distance. The JSON report gives precision, recall,
AP50, player recall by box height (far-court players are small), and the frames with
the most errors; `--calibration` adds a second score with the court filter applied, and
`--side near` limits that score to players on the near half (one team).

`ball-label-export` exports every n-th frame (`--step`, default 2) of short match
stretches for clicking the centre of the ball in play in Label Studio. Nothing is
pre-filled, so the clicks do not lean towards a model, and a frame submitted with no
click means no ball in play was seen. `evaluate-ball-track` measures two methods on those
frames. The first takes the saved detections alone: the best one at or above the
minimum confidence in each frame. The second is the ball track drawn by `render-rally`,
which drops balls lying still or seen only once, links the rest and fills short gaps. It
first drops fixed spots: places where a ball is detected for over a minute across the
whole recording, such as a crest in the picture. The report lists them and also gives the
track without that step (`track_unmasked`).
For each method it counts the frames where the point lies within `--distance` px of the
click (default 15), lies further away, or is missing. It also counts the points given
where no ball was seen, the median error and the longest run of missed frames, and for
the track, how often a filled-in point was right. Label stretches nothing was tuned on,
after the method's settings are fixed: the result is then a held-out measurement.

The ball settings live in [configs/ball.yaml](configs/ball.yaml): the minimum
confidence, when a ball counts as lying still or as a lone hit, how long a fixed spot
must hold, how far the ball may move per frame and how long a gap may be filled.
`render-rally` and `evaluate-ball-track` read it (`--ball-config` names another file),
and their outputs record the values used. Action ball gating and the box score do not
read this file. They use the built-in defaults for stillness and lone hits (the values the
action rules were tuned with), with their own minimum confidence (`--ball-min-confidence`).

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics ball-label-export --input <match.mp4> --permission-record <permission.json> --span 7:09.3-7:15.3 --span 30:09.9-30:15.9 --output data/labeling/ball-01
.\.venv\Scripts\python.exe -m volleyanalytics evaluate-ball-track --labels data/labeling/ball-01/export.json --balls outputs/match/near-v1-balls.json
```

`train` fine-tunes a licensed detector on a YOLO-format dataset (the VolleyVision ball,
player or actions datasets) and writes a new model folder whose manifest records the base
model, dataset version and source hash, settings and validation metrics. Trained models
are never overwritten. Ultralytics' automatic optimizer sets a learning rate for training
from scratch, which undoes much of what a domain model already knows; a fine-tune names
one (`--optimizer AdamW --lr0 0.0002`) and may keep the first layers as they are
(`--freeze`). `dataset-dedupe` first copies a dataset so that no image appears in
more than one split (otherwise validation and test scores are inflated); the manifest
records what was removed.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics dataset-dedupe --dataset data/datasets/<dataset> --output data/datasets/<dataset>-dedup
```

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics train --dataset data/datasets/<dataset> --task ball --base-model-manifest data/models/<base>/model.json --output data/models/<new-model> --model-id "<name>" --image-size 640 --epochs 25 --device 0
```

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics evaluate --labels data/labeling/test-01/export.json --model-manifest data/models/upstream-players/model.json --task players --calibration <court.json> --device 0 --output outputs/eval/players-upstream.json
```

Inspection prints the content hash needed for a private footage permission record.
Calibration and inference require that record. Detector inference also requires a
trusted local checkpoint and an explicitly reviewed model manifest; see
[data and manifest conventions](data/README.md). The core installation does not
install Ultralytics or fetch weights; the detector runtime is pinned separately in
`requirements-models.txt` (see [setup](docs/setup.md)).

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics calibrate --input data/matches/match-01/match-01.mp4 --permission-record data/matches/match-01/permission.json --output data/matches/match-01/court-v1.json --author reviewer
.\.venv\Scripts\python.exe -m volleyanalytics baseline --input data/matches/match-01/match-01.mp4 --permission-record data/matches/match-01/permission.json --model-manifest data/models/players/model.json --task players --calibration data/matches/match-01/court-v1.json --config configs/players.yaml --start-sec 0 --end-sec 10 --track --device 0 --output outputs/player-trial-01
```

Each baseline run writes an annotated MP4, detection CSV/JSONL, a frame ledger
(including frames with no detections), and run metadata. Source indices and times
are preserved in exports. The MP4 uses nominal FPS; it is a visual preview, not a
replacement for the source timestamps on variable-rate video. Excluded detections
remain in exports; uncertain boundary detections stay visible in yellow.

The scoreboard reader follows the score on the hall's LED board through the match.
`scoreboard-layout` records where the board and its home, guest and sets panels are in
one reference frame (and saves a preview image to check the boxes). `scoreboard-sample`
finds the board every half second, so a camera bump does not lose it, and stores the
crops. `scoreboard-label-export` picks moments for a person to type the score shown in
Label Studio (a few dozen are enough). `scoreboard-read` learns the board's digit shapes
from those labels and decodes the whole match under the scoring rules: a score stays up
at least a few seconds, changes by one point at a time, takes no more points once the
set is over (25 and a lead of two, 15 in a fifth set), and resets to 0:0 only around a
change of sets. The report lists every point with its time and winner, corrections the
rules cannot explain, and set results; when the scorer clears the board without showing
the winning point, the sets panel tells who won it and that point is marked as inferred.
Accuracy on held-out labelled moments is measured by cross-validation first. A further
batch made with `--reading` takes one moment in each score that has no label yet:
first scores within a minute of a spot where the reading may be wrong (a correction, or
a point less than 10 s after the previous one, too soon for a serve, a rally and the
update), then scores whose digits are seldom labelled; `scoreboard-read` then takes
every batch's export. A few labels outweigh a long stretch of misread digits, so the
reading passes through the scores typed there; a lone label cannot make a steady
reading drop a point and win it back, though, as on one frame a 6 can lose a segment
and look like a 5.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics scoreboard-layout --input <match.mp4> --permission-record <permission.json> --frame-index 1800 --board 622,186,94,58 --panel home 11,20,19,12 --panel guest 67,16,19,13 --panel sets 37,34,21,12 --author reviewer --output data/matches/<match>/scoreboard-v1.json
.\.venv\Scripts\python.exe -m volleyanalytics scoreboard-sample --input <match.mp4> --permission-record <permission.json> --layout data/matches/<match>/scoreboard-v1.json --output outputs/scoreboard/samples-v1.npz
.\.venv\Scripts\python.exe -m volleyanalytics scoreboard-label-export --samples outputs/scoreboard/samples-v1.npz --output data/labeling/score-01 --count 60
.\.venv\Scripts\python.exe -m volleyanalytics scoreboard-read --samples outputs/scoreboard/samples-v1.npz --labels data/labeling/score-01/export.json --output outputs/scoreboard/read-v1.json
.\.venv\Scripts\python.exe -m volleyanalytics scoreboard-label-export --samples outputs/scoreboard/samples-v1.npz --reading outputs/scoreboard/read-v1.json --output data/labeling/score-02 --count 40
.\.venv\Scripts\python.exe -m volleyanalytics scoreboard-read --samples outputs/scoreboard/samples-v1.npz --labels data/labeling/score-01/export.json data/labeling/score-02/export.json --output outputs/scoreboard/read-v2.json
```

The AI box score puts these together for a whole match. `match-detect` runs the action
model on one half of the court (`--side near` or `far`) over every rally the scoreboard
reading finds, and the ball model too when given (once per match; it covers both
halves). `match-import` turns them into rallies and touches in PostgreSQL: one rally
per point (won by the team that gained it, served by the winner of the set's previous
point), and each half's touches named by their place in the rally, for the team on
that half in that set (teams change ends after every set; the near team is the one
serving where near serves are seen, or not serving where far serves are). Grades stay
neutral except when the last touch seen in a rally belongs to the team that won it:
it is then a kill, block point or ace. With one half only, the other team's touches
are unseen and such grades are weaker. Players are not identified, so touches count in
team totals only, and every record is unreviewed, so `stats` labels the figures as
estimates. `--dry-run` prints the counts without touching the database, with checks
that need no marked touches: the scoreboard says who served each rally, so for each half
it reports how often its team's serve was seen, how often a serve was seen in rallies the
other team served, and how often a reception was seen there. Far players are small and
seen on fewer frames, so `--far-rules` (NAME=VALUE, e.g. `min_frames=1 ball_margin=none`)
sets the far half's clean-up rules apart from the near half's. From a camera behind one end
line a far attack or block at the net is hard to tell from a near player jumping, so
`--far-skills` limits what the far half contributes (e.g. `serve reception dig`). The
scoreboard knows who served every rally, so each rally gets its server's serve even
when no model saw it (stored with source `scoreboard`, never graded an ace).
When a near serve or attack is the last touch seen in a rally its team lost, the ball's
path grades it: no ball back in the near half within 4 s makes it an error, and a ball
back there within 1.2 s of an attack makes it blocked. The touch that ends a rally is
often missed, so a rally still undecided is graded from the last touch seen: after a
team's set its attack ended the rally (a kill if it won, else an error); a loser's block
touch means the winner's attack beat the block; the winner's reception or dig means the
loser's serve or attack went out; and nothing seen after the loser's serve makes the
serve an error. A missed attack is added without a time. `--team home|guest` keeps only
that team's touches (the scoreboard panel's name), for a team that follows itself, and
marks the match as following it: in `stats`, in reviewed rallies and in each set where
its attacks were seen (it played the near half), its other points then count as opponent
errors and the opponent's other points as the opponent's own play. `--replace-match`
puts a rerun into an earlier match in place of its machine records and gives the match
the teams named; it is refused once any record there has been reviewed or entered by
hand.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics match-detect --scoreboard outputs/scoreboard/read-v2.json --input <match.mp4> --permission-record <permission.json> --actions-model-manifest data/models/<actions-model>/model.json --ball-model-manifest data/models/<ball-model>/model.json --calibration <court-a.json> 0:00-51:50 --calibration <court-b.json> 52:20-3:00:00 --device 0 --output outputs/match/near-v1.json
.\.venv\Scripts\python.exe -m volleyanalytics match-detect --side far --scoreboard outputs/scoreboard/read-v2.json --input <match.mp4> --permission-record <permission.json> --actions-model-manifest data/models/<actions-model>/model.json --calibration <court-a.json> 0:00-51:50 --calibration <court-b.json> 52:20-3:00:00 --device 0 --output outputs/match/far-v1.json
.\.venv\Scripts\python.exe -m volleyanalytics match-import --scoreboard outputs/scoreboard/read-v2.json --detections outputs/match/near-v1.json outputs/match/far-v1.json --balls outputs/match/near-v1-balls.json --ball-margin 0.25 --ball-min-confidence 0.5 --min-confidence 0.55 --min-frames 3 --block-min-frames 2 --max-gap 8 --serve-absorbs-sec 1.5 --far-rules min_confidence=0.25 min_frames=1 max_gap=2 block_min_frames=none --far-skills serve reception dig --team guest --home-team "<home team>" --away-team "<away team>"
```

`app` serves the web app on this computer only: an API under `/api` and the built
interface from `web/dist`. The API acts for one organization (a club account) and never
shows another's matches; until sign-in exists that is always the local organization,
which the CLI also uses. It lists the matches with their set scores and serves each
match's details, box score (`?reviewed_only=true` for reviewed records only), rallies
with the model's and the reviewed calls, and video (with byte ranges, so the player can
seek). It stores point review decisions and touch checks (see `review` and `jerseys`
below): a jersey number, a rejected touch, a corrected skill or grade, an added or
removed touch, a checked set, a player's name, number or libero flag; and corrected match
details and team names. With
`--detections`, it boxes each touch's player from saved action detections, using only
the files made from that match's video. FastAPI describes the API at `/docs` while the
app runs. Requests for any other host name than this computer's are refused, and changes
are accepted only as JSON, which a page on another site cannot send here.

The interface (http://127.0.0.1:8000 while `app` runs; build it first, see
[docs/setup.md](docs/setup.md)) lists the matches and opens each one on its box score:
the sets with durations and the scores at 8, 16 and 21, a DataVolley-style line per
player with team totals, and how each team won its points. Figures that still contain
unreviewed model records are marked as estimates; a switch counts reviewed records only,
and the box score downloads as CSV. The Point review tab (see `review` below) works from
the keyboard: a number or Enter decides, N and P move, Space, R, W and the arrows drive
the video, U undoes the last decision, Backspace clears a review and L loops the clip.
The list filters to the rallies still to review or those changed from the model's call,
the model's suggestion is marked apart from the reviewed call, and a table shows what the
model mistook for what. The address keeps the open rally across reloads.
The Touch checking tab (see `jerseys` below) works from the keyboard too: each touch's
clip stops on its frame with the player's box drawn over the video (when `app` has
`--detections`) and zoomed beside it, a click zooms anywhere else, the jersey number is
typed straight away, and skills, grades, rejected or added touches, checked sets, names and
liberos are fixed in place. Its list filters to the touches without a number or the
rejected ones. The Details tab corrects the match's competition, start time, venue, city,
spectators and referees, renames either team (in all its matches; two teams of one
organization cannot share a name), and edits the followed team's roster: names, liberos
and jersey numbers (a new number keeps the player's touches).

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics app --detections outputs/match/near-v1.json outputs/match/far-v1.json
```

`review` checks how each point was won, for a match that follows one team: it starts the
app on this computer (port 8765) and prints the address of the match's Point review. For
each rally it plays the end of the rally
(from 2 s before the followed team's last touch the model saw to the score change) and
shows the model's call; the reviewer confirms it (Enter) or picks another with a number
key: for a point won, ace, kill, block point or opponent error; for a point lost, the
team's serve, reception or attack error, a blocked attack, another error, or the
opponent's play. The decision is stored on the team's touches (a changed model touch
keeps its own grade in `model_grade`; a touch the model missed is added with source
`human`), so `stats --reviewed-only` gives the reviewed box score. The screen counts how
often the model called the point right; `--summary` prints that, with the mix-ups.
To measure a change to the models or rules against those reviews, run `match-import`
with `--check-match <match-uuid>` (and the `--team` the match follows): it stores
nothing and prints how often the fresh calls agree with the reviewed ones, per set
(a fresh rally stands for a reviewed one when their score changes are within 2 s).

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics review --match-id <match-uuid>
.\.venv\Scripts\python.exe -m volleyanalytics review --match-id <match-uuid> --summary
```

`jerseys` names the followed team's players, touch by touch: it starts the app on this
computer (port 8766, with any `--detections`) and prints the address of the match's Touch
checking. It plays each touch from 1.5 s before it and stops on it. With
`--detections` (the saved `match-detect` files) it boxes the player the model saw doing
the touch and zooms in on them; for any touch, a click on the video zooms there. The
reviewer types the jersey number and presses Enter. A number becomes the match's roster
entry for it, named "#N" until a name is typed in the roster table, which also marks the
libero. The touch points at that entry, so `stats` gives per-player rows. A number no
touch uses any more is dropped unless it was named or marked libero. A serve suggests
the number of another serve in the same serving turn, or six turns before or after it in
the set (serving turns go round the six players). A set suggests the number that set most
often in that set. Enter takes the suggestion. A serve known only from the scoreboard
plays from 5 s to 20 s after the score last changed. A touch added in point review plays
the end of the rally.

The same screen corrects the touches the model saw. X rejects a touch that was none of the
team's ball contacts: nobody touched the ball (a block without contact, a player standing
still), it was the other team, or it is listed twice (a serve already known from the
scoreboard, seen as an attack). A rejected touch stays stored for measuring the model and
leaves the box score; X brings it back. The skill buttons correct a wrong skill; the
model's skill and grade stay in `model_skill` and `model_grade`. A serve's skill never
changes, since the scoreboard says who served. The grade buttons grade a touch that did
not decide the point (a poor dig, a perfect reception); a decision in point review starts
from that grade, and the model's stays in `model_grade`. A dig that does not keep the ball
up is the other team's point and a poor dig, not an error. A touch the model missed is
added at the moment the video shows, with its skill, in time order; X removes one added
by mistake. A reviewed rally keeps its reviewed call, because the decision is applied
again after each change, and a touch point review added keeps its jersey number. Point
review counts the model's call as the model made it, with rejected touches and model
skills. A touch changed there counts as reviewed in `stats`; so does every touch of
a set ticked "checked" in the list, including those left as they were. A rerun of
`match-import --replace-match` refuses a match with corrected skills, grades, jersey
numbers or checked touches.

`--summary` prints how the model's touches fared in those checks, and starts nothing:
per skill and per set, the share that were real touches of the team and the share with
the right skill, what the wrong skills should have been, how many of the team's serves
the model found, and how many of the touches that decided a point it saw and graded
right. Receptions the importer inferred from the rally's order (no detection, a time
estimated from the set that follows) are counted apart, since they measure that rule
and not the model. Only the deciding touches are known in full (point review adds those
the model missed), so they are where its misses are counted.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics jerseys --match-id <match-uuid> --detections outputs/match/near-v1.json outputs/match/far-v1.json
.\.venv\Scripts\python.exe -m volleyanalytics jerseys --match-id <match-uuid> --summary
```

`touch-label-export` turns a checked match into labelling work for training the action
model. A detector learns from every box in a frame and takes an action left without one
for nothing happening, and the checks cover only the followed team, so a person labels
each frame in full in Label Studio, from a pre-filled start. **Frames:** an image at each
touch of the followed team that the model detected or that was added in touch checking,
with the action model's boxes on it (one per player). A kept touch's box carries its
checked skill (reception, dig and freeball as `defense`, attack as `spike`); a rejected
touch's box stays, flagged in the task, since a block jump that missed the ball is still
a block to the eye. **Moments:** a short clip for each touch known without a time (a
deciding touch point review added, a serve from the scoreboard) or with a guessed one (a
reception inferred from the rally's order), on which the person boxes the player at the
moment of the touch. The clip runs from the team's timed touch before it to the one after,
within the part of the rally where such a touch comes: a serve 6 s or more after the
score last changed, a touch that decided the point 3-12 s before the scoreboard changed,
a reception up to 3 s before the team's set. These bounds held for all 100 timed touches
of the first match; the first batch's fixed clips missed 12 of 63 touches. Rallies inside held-out evaluation batches (`--held-out`) are left
out, so those stay held out. The `frames` and `moments` folders are two Label Studio
projects.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics touch-label-export --match-id <match-uuid> --input <match.mp4> --permission-record <permission.json> --detections outputs/match/near-v1.json outputs/match/far-v1.json --held-out data/labeling/actions-01/batch.json data/labeling/actions-02/batch.json --output data/labeling/touches-01
```

Once both projects are labelled and exported (`frames/export.json`, `moments/export.json`
in the batch folder), `touch-dataset` builds a YOLO dataset from them. Each clip's box
keyframes give match frames (clip frame n is match frame `start_frame + n - 1`), read
again from the video. Frames are split by rally (`--valid-share` of rallies go to
validation, so one rally never straddles the split). The few match train frames are
copied `--repeat` times so that `--base-sample` images drawn from a public dataset
(`--base`, same classes) do not swamp them; validation holds match frames only. `train`
then fine-tunes from the action model in use, at a low learning rate with the backbone
left as it is. With Ultralytics' automatic rate, the first match's run was best after 2
epochs and then got worse.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics touch-dataset --batch data/labeling/touches-01 --input <match.mp4> --permission-record <permission.json> --base data/datasets/volleyball_actions-v5-original-dedup --output data/datasets/touches-01
```

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics train --dataset data/datasets/touches-01 --task actions --base-model-manifest data/models/upstream-actions/model.json --output data/models/<new-model> --model-id "<name>" --image-size 640 --epochs 30 --optimizer AdamW --lr0 0.0002 --freeze 10 --device 0
```

`render-rally` puts one rally on video with everything known about it. It tracks the
players afresh, colouring those on the followed team's half. It links the saved ball
detections into a path, drawn hollow where a short gap is filled in. It boxes each touch
the model saw on the player it saw doing it. It lists the team's stored touches as they
happen, shows the score and how the point was won (reviewed or the model's call), and
counts the team's points so far in the set. The render runs from 4 s before the first
touch to 3 s after the touch that decided the point, or to just after the score change.
`--start-sec` and `--end-sec` set another window. Use the court calibration that covers
the rally. The video's own permission record governs the render. Every frame is marked
private with the footage's split, and `run.json` records the inputs, models and
limitations. A held-out rally is one nothing was tuned or chosen on: pass the label
exports that were used that way with `--tuned-on`, and `run.json` says, for each, how
many labelled moments fall inside the window and how close the nearest one comes.

```powershell
.\.venv\Scripts\python.exe -m volleyanalytics render-rally --match-id <match-uuid> --set 1 --rally 10 --permission-record <permission.json> --player-model-manifest data/models/<player-model>/model.json --calibration <court-a.json> --balls outputs/match/near-v1-balls.json --detections outputs/match/near-v1.json outputs/match/far-v1.json --tuned-on data/labeling/<batch>/export.json --device 0 --output outputs/showcase/<name>
```

## Measured results

Labels were made by a person on frames or clips from the match. Each result has one of
four kinds:
- **Held out:** labelled after the method was fixed, on moments nothing was tuned on.
- **Chosen on:** the labels picked between models but trained nothing.
- **In-sample:** the method was tuned on the same labels, so the figure is optimistic.
- **Hardware:** a timing run, not a measurement against labels.

| Part | Labels | Kind | Result |
|---|---|---|---|
| Player detection, near team: COCO YOLO26m at 960 px, wide playable area | 44 frames after the camera move | Chosen on | Recall 0.88, precision 0.73, AP50 0.74. VolleyVision players model at 1280 px: 0.70, 0.64 and 0.66. With a court-only filter: precision 0.87, recall 0.79 |
| Player tracking: ByteTrack, tuned settings | One 15 s rally (30:19–30:34) | In-sample, with no true IDs | 36–39 track IDs; 8–9 tracks last the whole rally |
| Ball detection: YOLO26m fine-tuned on VolleyVision volleyball_v2, at 960 px | The same 44 frames, 11 balls in play | Chosen on | 11 of 11 within 15 px. 23 other detections, mostly real spare balls and a crest on the wall |
| Ball track, batch 1 | Set 1 #10, 180 frames | Held out | Detections and track both find all 82 visible balls (median error 1.2 px). On 98 frames with no ball in play, raw detections give 81 points and the track 13 |
| Ball track, batch 2 | Four rallies from all three sets, 240 frames | Held out | The track finds the ball in play in 208 of 218 frames (95.4%), raw detections in 202 (92.7%). Median error 1.3 px. Longest miss: 3 labelled frames for the track, 5 for raw detections (every 4th frame was labelled). 18 of 20 filled-in points are right |
| Actions, near half, as events within 0.5 s | Three 3-minute stretches, 44 marked touches | Held out | Precision 0.65, recall 0.55. Serve 9 of 10, set 9/9, attack 4/9, block 2/6, reception, dig and freeball 0/10 |
| The same, with the later rules: blocks from 2 frames, touches named from the scoreboard, serves placed at the end line | The same | In-sample | Precision 0.78, recall 0.66. Serve 9 of 10 with no false serve, reception 4 of 6 |
| Actions, near half, fine-tuned on the first match's labelled touches (170 frames from other rallies of the same match, 3000 public images) | Five 3-minute stretches, 78 marked touches, none trained on | Held out from training; the rules were tuned on these labels | With the same rules: precision 0.68, recall 0.78. The model in use: 0.84 and 0.72. Serve 16 of 16, set 16/16, attack 8/16, block 9/11, reception, dig and freeball 12/19 (model in use: 15, 16, 8, 7 and 10). Most new false events are digs and blocks |
| The same, at a confidence cut-off of 0.7 | The same | Chosen on | Fine-tuned: precision 0.85, recall 0.79. The model in use: 0.89 and 0.71. At about the same precision, the fine-tuned model finds 5-7 more of every 100 touches. Each finds 8 of 16 attacks; 7 of the misses are the same, seen weakly or as a block or set |
| Scoreboard reading | 113 typed moments, 5-fold cross-validation | Held out in each fold | 105 of 113 exact (93%). Home digits 99%, guest digits 94% |
| Point calls (how each point was won), as first stored | 128 reviewed points | Held out | 73 of 128 agree with the review (57%). With the stored serves since moved to the end-line rule (in-sample), 74 |
| Point calls from a fresh import with the current rules | 128 reviewed points | In-sample | 89 of 128 (70%): set 1 32/40, set 2 27/41, set 3 30/47 |
| Touches the model saw, each checked by a person (touch checking) | All 180 of the followed team's touches the action model detected | In-sample | 145 were real touches of the team (81%), 139 with the right skill (77%). Serve 31 of 31, reception 17/17 (13 with the right skill), set 46/56 (44), attack 34/42, block 14/26, dig 3/8. Real touches by set: 84% and 79% in near sets 1 and 3, 74% in far set 2 |
| Receptions inferred from the rally's order (placed before the set that follows) | The 34 the importer added, checked the same way | In-sample | 32 were real receptions (94%). Their times are estimates, not seen moments |
| Serves the model found | The followed team's 53 serves | In-sample | 31 of 53: 12 of 15 and 16 of 22 in near sets 1 and 3, 3 of 16 in far set 2. The rest come from the scoreboard, without a time |
| Touches that decided a point | The followed team's 66 deciding touches, missed ones added in point review | In-sample | The model saw 32 of 66 with the right skill and graded 21 of them right. Attack 21 of 48 (14 graded right), serve 8/11 (4), block 3/4 (3), reception 0/3 |
| Rally render on the RTX 5070, players at 960 px, including drawing and writing | Set 1 #10, 291 frames | Hardware | 17–25 frames per second; peak GPU memory 308 MB |

## Known limitations

- **One match, one camera.** Everything above comes from one recording. Whatever is not
  held out was tuned on it, and nothing has been tried in another hall, from another
  camera position or on another team.
- **Far half.** The camera is behind one end line, so far players are small. Their
  attacks and blocks at the net look like near players jumping, so the box score leaves
  them out. In the set the followed team plays far, its attacks are never seen
  (set 2: 27 of 41 point calls) and the model finds 3 of its 16 serves.
- **Missed touches.** The model's "defense" class found none of 10 held-out receptions,
  digs and freeballs. Receptions come mostly from naming touches by their place in the
  rally. Only 4 of 9 attacks were found, and the touch that ends a rally is often missed,
  so it is inferred from the last touch seen. Over the whole match the model saw 32 of
  the 66 touches of the followed team that decided a point, and 21 of its 48 deciding
  attacks.
- **No player identity.** Track IDs are anonymous, switch after occlusion or re-entry,
  and are not jersey numbers. Per-player rows come only from numbers a person gives in
  touch checking. Suggestions there follow the serving order and the usual setter,
  and they do not see substitutions.
- **Court filter.** Calibration does not make footpoints exact, and a person inside the
  playable area is not always a player. A camera move needs a new calibration (this
  match has two).
- **Ball track.** The track loses the ball when it drops into the far court in front of
  the bench. It can follow a second ball in a player's hand, take a shoe for a ball, and
  drop a ball carried slowly after a rally.
- **Scoreboard.** Rallies, servers and point winners come from the hall's LED
  scoreboard, so a hall without one is not supported. On the guest panel an 8 and a 9
  can be confused. Labels steer the reading past this, and the stored match had misread
  stretches fixed by hand.
- **Estimates.** Box-score figures are AI estimates unless reviewed. The review checks
  how each point was won, not every touch's grade.
- **Out of scope.** No public app, live processing or jersey recognition.

## Checks

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
.\.venv\Scripts\python.exe -m pytest -q --basetemp outputs/test-tmp
.\.venv\Scripts\ruff.exe check src tests migrations
.\.venv\Scripts\ruff.exe format --check src tests migrations
cd web; npm run typecheck; npm run lint; npm test; npm run e2e; cd ..
```

Database integration checks and the interface's end-to-end tests (in Microsoft Edge)
run only with `TEST_DATABASE_URL` set to a dedicated test database. Tests create synthetic video; they do not measure volleyball model
quality.

## Project documents

- [Specification and milestones](VOLLEYANALYTICS.md)
- [Problem definition](docs/problem.md)
- [Evaluation protocol](docs/evaluation-plan.md)
- [Database and storage design](docs/database.md)
- [Dependency licensing inventory](docs/dependencies.md)

## Credits

Volleyball datasets and reference code by Shukur Sabzaliev
([shukkkur/VolleyVision](https://github.com/shukkkur/VolleyVision)), used with the
author's permission. Datasets published on Roboflow Universe under CC BY 4.0.
