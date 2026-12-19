import {
  Alert,
  Badge,
  Box,
  Button,
  Checkbox,
  Grid,
  Group,
  Kbd,
  Paper,
  ScrollArea,
  SegmentedControl,
  Select,
  Skeleton,
  Stack,
  Table,
  Text,
  TextInput,
  Title,
  UnstyledButton,
  VisuallyHidden,
} from "@mantine/core";
import { useLocalStorage } from "@mantine/hooks";
import { notifications } from "@mantine/notifications";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useParams, useSearchParams } from "react-router";

import { api, type Schemas } from "../api/client";
import { VideoPlayer, type VideoHandle } from "../components/VideoPlayer";
import { shortcutKey, useShortcuts } from "../hooks/useShortcuts";
import { scrollIntoList } from "../lib/dom";
import {
  added,
  boxAt,
  CHECK_SKILLS,
  cropRegion,
  DECIDING,
  enterAction,
  FILTERS,
  GRADES,
  gradeLabel,
  hint,
  isFilter,
  needsNumber,
  nextWithout,
  prepareBoxes,
  skillLabel,
  sourceText,
  stepTouch,
  type Boxes,
  type Filter,
  type Point,
  type Touch,
  type TouchList,
} from "../lib/touches";
import { formatClock } from "../lib/volley";

const RATES = ["0.5", "1", "1.5", "2"];
const CROP = { width: 240, height: 320 };
const BOX_COLOR = "#ffd400";

type Then = "next" | "stay" | "none" | ((list: TouchList) => number);
type Change = {
  run: () => Promise<TouchList>;
  then: Then;
  touchId?: string;
  /** Shown at once, before the server answers (put back if the change fails). */
  optimistic?: (list: TouchList) => TouchList;
};
type Focus = Point & { touchId: string };

function TouchItem({ touch, selected, onSelect }: { touch: Touch; selected: boolean; onSelect: () => void }) {
  const named = touch.jersey !== null && !touch.rejected;
  const number =
    touch.jersey !== null ? `#${touch.jersey}` : touch.suggestion !== null ? `#${touch.suggestion}?` : "";
  const state = touch.rejected ? "rejected" : named ? "numbered" : "no number";
  return (
    <UnstyledButton
      onClick={onSelect}
      data-touch-id={touch.id}
      aria-current={selected ? "true" : undefined}
      aria-label={`Set ${touch.set}, rally ${touch.rally}: ${skillLabel(touch.skill)} ${number}, ${state}`}
      w="100%"
      px="xs"
      py={3}
      style={{
        borderRadius: "var(--mantine-radius-sm)",
        background: selected ? "var(--mantine-primary-color-light)" : undefined,
      }}
    >
      <Group gap="xs" wrap="nowrap">
        <Box
          w={9}
          h={9}
          style={{
            borderRadius: "50%",
            flex: "none",
            border: `1px solid ${named ? "var(--mantine-color-green-6)" : "var(--mantine-color-gray-5)"}`,
            background: named ? "var(--mantine-color-green-6)" : "transparent",
          }}
        />
        <Text size="sm" c="dimmed" ff="monospace" w={24} ta="right">
          {touch.rally}
        </Text>
        <Text
          size="sm"
          flex={1}
          td={touch.rejected ? "line-through" : undefined}
          c={touch.rejected ? "dimmed" : undefined}
        >
          {skillLabel(touch.skill)}
          {touch.model_skill && (
            <Text span c="blue" title="Skill corrected here">
              {" "}
              *
            </Text>
          )}
        </Text>
        <Text size="sm" ff="monospace" c={touch.jersey === null ? "dimmed" : undefined}>
          {number}
        </Text>
      </Group>
    </UnstyledButton>
  );
}

function RosterTable({
  roster,
  onChange,
}: {
  roster: Schemas["RosterEntry"][];
  onChange: (jersey: number, change: Schemas["PlayerChange"]) => void;
}) {
  return (
    <Table withTableBorder fz="sm" verticalSpacing={4} maw={560} aria-label="Roster">
      <Table.Thead>
        <Table.Tr>
          <Table.Th w={50}>#</Table.Th>
          <Table.Th>Name (optional)</Table.Th>
          <Table.Th w={70}>Libero</Table.Th>
          <Table.Th w={80} ta="right">
            Touches
          </Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {roster.map((player) => (
          <Table.Tr key={`${player.jersey_number}-${player.name ?? ""}`}>
            <Table.Td ff="monospace">{player.jersey_number}</Table.Td>
            <Table.Td>
              <TextInput
                size="xs"
                aria-label={`Name of #${player.jersey_number}`}
                placeholder={`#${player.jersey_number}`}
                defaultValue={player.name ?? ""}
                onKeyDown={(event) => {
                  if (event.key === "Enter") event.currentTarget.blur();
                }}
                onBlur={(event) => {
                  const name = event.currentTarget.value.trim();
                  if (name !== (player.name ?? "")) onChange(player.jersey_number, { name });
                }}
              />
            </Table.Td>
            <Table.Td>
              <Checkbox
                aria-label={`#${player.jersey_number} is a libero`}
                checked={player.libero}
                onChange={(event) => onChange(player.jersey_number, { libero: event.currentTarget.checked })}
              />
            </Table.Td>
            <Table.Td ta="right" ff="monospace">
              {player.touches}
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

const KEYS: [string, string][] = [
  ["0–9 Enter", "give the number (an empty Enter skips)"],
  ["Delete", "take the number away"],
  ["Esc", "undo typing"],
  ["X", "no touch of ours, or back"],
  ["N / P", "next / previous"],
  ["J", "next without a number"],
  ["R", "replay"],
  ["W", "whole rally"],
  ["Space", "play or pause"],
  ["← / →", "one frame (Shift: 1 s)"],
  ["C", "zoom back to the box"],
];

export function TouchesPage() {
  const { matchId = "" } = useParams();
  const queryClient = useQueryClient();
  const [params, setParams] = useSearchParams();
  const touchesQuery = useQuery({ queryKey: ["touches", matchId], queryFn: () => api.touches(matchId) });
  const boxesQuery = useQuery({
    queryKey: ["boxes", matchId],
    queryFn: () => api.boxes(matchId),
    staleTime: Infinity,
    retry: false,
  });
  const matchQuery = useQuery({ queryKey: ["match", matchId], queryFn: () => api.match(matchId) });
  const [rate, setRate] = useLocalStorage({ key: "volleyanalytics.touches.rate", defaultValue: "1" });
  const [draft, setDraft] = useState<{ id: string; value: string } | null>(null);
  const [error, setError] = useState<{ id: string | undefined; message: string } | null>(null);
  const [focus, setFocus] = useState<Focus | null>(null);
  const [addSkill, setAddSkill] = useState<string>("dig");
  const player = useRef<VideoHandle>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const crop = useRef<HTMLCanvasElement>(null);
  const clock = useRef<HTMLParagraphElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);

  const data = touchesQuery.data;
  const touches = useMemo(() => data?.touches ?? [], [data]);
  const boxes = useMemo(() => prepareBoxes(boxesQuery.data ?? {}), [boxesQuery.data]);
  const filterParam = params.get("show");
  const filter: Filter = isFilter(filterParam) ? filterParam : "all";
  const found = touches.findIndex((touch) => touch.id === params.get("touch"));
  const index = found >= 0 ? found : Math.max(0, touches.findIndex(needsNumber));
  const touch = touches[index];
  const fps = data?.fps ?? null;
  const value = draft && touch && draft.id === touch.id ? draft.value : String(touch?.jersey ?? touch?.suggestion ?? "");
  const shownError = error && error.id === touch?.id ? error.message : null;

  const select = (k: number, within: Touch[] = touches) => {
    const target = within[k];
    if (!target) return;
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        next.set("touch", target.id);
        return next;
      },
      { replace: true },
    );
  };
  const setFilter = (next: string) =>
    setParams(
      (current) => {
        const updated = new URLSearchParams(current);
        if (next === "all") updated.delete("show");
        else updated.set("show", next);
        return updated;
      },
      { replace: true },
    );

  const playClip = () => touch && player.current?.playClip(touch.clip.start, touch.clip.end, touch.clip.at);
  const wholeRally = () => {
    if (!touch) return;
    const end = touch.rally_end_sec === null ? null : touch.rally_end_sec + 0.5;
    player.current?.playClip(touch.rally_start_sec ?? touch.clip.start, end);
  };
  const focusInput = () => {
    input.current?.focus({ preventScroll: true });
    input.current?.select();
  };

  // A newly selected touch plays its clip, shows in the list and takes the number.
  const touchId = touch?.id;
  useEffect(() => {
    if (!touchId) return;
    playClip();
    scrollIntoList(list.current, list.current?.querySelector(`[data-touch-id="${touchId}"]`));
    focusInput();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when the touch changes
  }, [touchId]);

  // Draw the player box and the zoomed crop on every animation frame.
  const drawing = useRef({ touch, boxes, focus, fps });
  useEffect(() => {
    drawing.current = { touch, boxes, focus, fps };
  });
  useEffect(() => {
    let frame = 0;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const video = player.current?.video();
      const canvas = overlay.current;
      const zoom = crop.current;
      const state = drawing.current;
      if (!video || !canvas || !zoom || !state.touch || !video.videoWidth) return;
      if (clock.current) clock.current.textContent = formatClock(video.currentTime);
      const context = canvas.getContext("2d");
      const zoomed = zoom.getContext("2d");
      if (!context || !zoomed) return;
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      const time = video.currentTime;
      const box = state.fps
        ? boxAt(state.touch, state.boxes[state.touch.id] as Boxes | undefined, Math.round(time * state.fps), time)
        : null;
      const point = state.focus && state.focus.touchId === state.touch.id ? state.focus : null;
      const region = cropRegion(box, point, video.videoWidth, video.videoHeight, zoom.width / zoom.height);
      const pixel = canvas.width / (canvas.clientWidth || canvas.width);
      context.clearRect(0, 0, canvas.width, canvas.height);
      if (box) {
        context.strokeStyle = BOX_COLOR;
        context.lineWidth = 2.5 * pixel;
        context.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
      }
      if (region) {
        context.strokeStyle = "rgba(255, 255, 255, 0.9)";
        context.lineWidth = 1.5 * pixel;
        context.setLineDash([6 * pixel, 4 * pixel]);
        context.strokeRect(...region);
        context.setLineDash([]);
        zoomed.drawImage(video, ...region, 0, 0, zoom.width, zoom.height);
        if (box && !point) {
          const scale = zoom.width / region[2];
          zoomed.strokeStyle = BOX_COLOR;
          zoomed.lineWidth = 2;
          zoomed.strokeRect(
            (box[0] - region[0]) * scale,
            (box[1] - region[1]) * scale,
            (box[2] - box[0]) * scale,
            (box[3] - box[1]) * scale,
          );
        }
      } else {
        zoomed.fillStyle = "#222";
        zoomed.fillRect(0, 0, zoom.width, zoom.height);
        zoomed.fillStyle = "#ccc";
        zoomed.font = "14px system-ui, sans-serif";
        zoomed.textAlign = "center";
        zoomed.fillText("No player box here:", zoom.width / 2, zoom.height / 2 - 10);
        zoomed.fillText("click the player in the video", zoom.width / 2, zoom.height / 2 + 12);
      }
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, []);

  const change = useMutation({
    mutationFn: ({ run }: Change) => run(),
    onMutate: ({ optimistic }) => {
      const before = queryClient.getQueryData<TouchList>(["touches", matchId]);
      if (optimistic && before) queryClient.setQueryData(["touches", matchId], optimistic(before));
      return { before };
    },
    onSuccess: (answer, { then, touchId: changed }) => {
      queryClient.setQueryData(["touches", matchId], answer);
      void queryClient.invalidateQueries({ queryKey: ["boxscore", matchId] });
      void queryClient.invalidateQueries({ queryKey: ["rallies", matchId] });
      setDraft(null);
      setError(null);
      const k = answer.touches.findIndex((candidate) => candidate.id === changed);
      const here = k >= 0 ? k : Math.min(index, answer.touches.length - 1);
      if (then === "next") select(nextWithout(answer.touches, here), answer.touches);
      else if (then === "stay") select(here, answer.touches);
      else if (typeof then === "function") {
        const made = then(answer);
        select(made >= 0 ? made : here, answer.touches);
      }
      if (then !== "none") focusInput();
    },
    onError: (failure, { optimistic }, context) => {
      if (optimistic && context?.before) queryClient.setQueryData(["touches", matchId], context.before);
      setError({ id: touch?.id, message: failure.message });
      notifications.show({ color: "red", title: "The change was not saved", message: failure.message });
    },
  });
  const send = (run: () => Promise<TouchList>, then: Then, optimistic?: Change["optimistic"]) => {
    if (!change.isPending) change.mutate({ run, then, touchId: touch?.id, optimistic });
  };

  const submit = () => {
    if (!touch) return;
    const action = enterAction(touch, value);
    if (action.kind === "next") select(nextWithout(touches, index));
    else if (action.kind === "error") setError({ id: touch.id, message: action.message });
    else send(() => api.assignJersey(matchId, touch.id, action.jersey), action.then);
  };
  const clearNumber = () => {
    if (touch && touch.jersey !== null) send(() => api.assignJersey(matchId, touch.id, null), "stay");
  };
  const toggleRejected = () => {
    if (!touch) return;
    if (added(touch)) send(() => api.removeTouch(matchId, touch.id), "stay");
    else if (touch.source === "model") {
      send(() => api.changeTouch(matchId, touch.id, { rejected: !touch.rejected }), touch.rejected ? "stay" : "next");
    }
  };
  const addTouch = () => {
    const video = player.current?.video();
    if (!touch || !video) return;
    const at = Math.round(video.currentTime * 1000) / 1000;
    const skill = addSkill;
    send(
      () => api.addTouch(matchId, { rally_id: touch.rally_id, skill, video_sec: at }),
      (answer) =>
        answer.touches.findIndex(
          (candidate) =>
            candidate.rally_id === touch.rally_id &&
            added(candidate) &&
            candidate.skill === skill &&
            Math.abs((candidate.video_sec ?? -1) - at) < 0.002,
        ),
    );
  };

  const frameSec = fps ? 1 / fps : 1 / 30;
  const actions: Record<string, (event: KeyboardEvent) => void> = {
    Enter: submit,
    Delete: clearNumber,
    Escape: () => {
      setDraft(null);
      setError(null);
      focusInput();
    },
    n: () => select(stepTouch(touches, index, 1, filter)),
    ArrowDown: () => select(stepTouch(touches, index, 1, filter)),
    p: () => select(stepTouch(touches, index, -1, filter)),
    ArrowUp: () => select(stepTouch(touches, index, -1, filter)),
    j: () => select(nextWithout(touches, index)),
    r: playClip,
    w: wholeRally,
    c: () => setFocus(null),
    x: toggleRejected,
    " ": () => player.current?.toggle(false),
    ArrowLeft: (event) => player.current?.step(event.shiftKey ? -1 : -frameSec),
    ArrowRight: (event) => player.current?.step(event.shiftKey ? 1 : frameSec),
  };
  // A digit typed anywhere starts a number in the jersey field.
  const shortcuts: Record<string, (event: KeyboardEvent) => void> = { ...actions };
  for (let digit = 0; digit <= 9; digit += 1) {
    shortcuts[String(digit)] = () => {
      if (!touch) return;
      setDraft({ id: touch.id, value: String(digit) });
      input.current?.focus({ preventScroll: true });
    };
  }
  useShortcuts(shortcuts, Boolean(touch));

  // In the jersey field, digits type and the other keys work as everywhere else.
  const onFieldKey = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    const native = event.nativeEvent;
    if (event.ctrlKey || event.metaKey || event.altKey || native.isComposing) return;
    if (/^\d$/.test(event.key) || ["Backspace", "Tab", "Home", "End"].includes(event.key)) return;
    const action = actions[shortcutKey(native)];
    if (action) {
      event.preventDefault();
      action(native);
    } else if (event.key.length === 1) {
      event.preventDefault();
    }
  };

  if (touchesQuery.isError) {
    return (
      <Alert color="red" title="The touches could not be loaded">
        {touchesQuery.error.message}
      </Alert>
    );
  }
  if (!data) return <Skeleton h={480} />;
  if (!touch) return <Text c="dimmed">The followed team has no touches in this match.</Text>;

  const video = matchQuery.data?.video;
  const hasVideo = matchQuery.data ? video !== null : true;
  const rejected = data.touches.length - data.checked;
  const setsChecked = data.sets.filter((set) => set.checked).length;
  const counts = Object.fromEntries(
    Object.entries(FILTERS).map(([key, { test }]) => [key, touches.filter(test).length]),
  );
  const shown = touches.filter(FILTERS[filter].test);
  const original = touch.model_skill ?? touch.skill;
  const modelGrade = touch.source === "model" && !touch.model_skill ? (touch.model_grade ?? touch.grade) : null;
  const canFix = touch.source === "model";
  const gradable = (canFix || added(touch)) && !touch.rejected && GRADES[touch.skill] !== undefined;
  const said = [
    touch.video_sec !== null ? `at ${formatClock(touch.video_sec)}` : null,
    sourceText(touch),
    touch.model_skill ? `the model said ${skillLabel(touch.model_skill)}` : null,
    touch.checked_grade ? "graded here" : null,
  ].filter(Boolean);

  return (
    <Grid gap="md">
      <Grid.Col span={{ base: 12, md: 8, xl: 6 }} order={{ base: 1, xl: 2 }}>
        <Stack gap="sm">
          <Group justify="space-between" align="flex-end">
            <div>
              <Title order={2} size="h3">
                Set {touch.set} · Rally {touch.rally} · {touch.score.home}–{touch.score.away}
              </Title>
              <Text size="sm" c="dimmed">
                {said.join(" · ")}
              </Text>
            </div>
            <Group gap="xs">
              {touch.rejected && <Badge color="red">Rejected</Badge>}
              <Badge variant="light" size="lg">
                {skillLabel(touch.skill)}, {touch.grade}
              </Badge>
            </Group>
          </Group>
          {hasVideo ? (
            <VideoPlayer
              ref={player}
              src={api.videoUrl(matchId)}
              label="Match video"
              controls={false}
              muted
              rate={Number(rate)}
              aspect={video ? video.width / video.height : undefined}
              maxHeight="max(260px, calc(100vh - 340px))"
            >
              <canvas
                ref={overlay}
                aria-label="Click a player to zoom there"
                onClick={(event) => {
                  const element = player.current?.video();
                  if (!element?.videoWidth) return;
                  const area = event.currentTarget.getBoundingClientRect();
                  setFocus({
                    touchId: touch.id,
                    x: ((event.clientX - area.left) * element.videoWidth) / area.width,
                    y: ((event.clientY - area.top) * element.videoHeight) / area.height,
                  });
                  focusInput();
                }}
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", cursor: "crosshair" }}
              />
            </VideoPlayer>
          ) : (
            <Alert color="gray">This match has no video.</Alert>
          )}
          <Group justify="space-between">
            <Group gap="xs">
              <Button variant="default" size="xs" onClick={playClip}>
                Replay <Kbd ml={6}>R</Kbd>
              </Button>
              <Button variant="default" size="xs" onClick={wholeRally}>
                Whole rally <Kbd ml={6}>W</Kbd>
              </Button>
              <Button variant="default" size="xs" onClick={() => player.current?.toggle(false)}>
                Play / pause <Kbd ml={6}>Space</Kbd>
              </Button>
              <Text size="sm" ff="monospace" c="dimmed" ref={clock} aria-label="Video time" />
            </Group>
            <SegmentedControl
              size="xs"
              aria-label="Playback speed"
              value={rate}
              onChange={setRate}
              data={RATES.map((rateValue) => ({ value: rateValue, label: `${rateValue}×` }))}
            />
          </Group>
          <Text size="xs" c="dimmed">
            {KEYS.map(([key, action], k) => (
              <Fragment key={key}>
                {k > 0 && " · "}
                <Kbd size="xs">{key}</Kbd> {action}
              </Fragment>
            ))}
            . Click the video to zoom there.
          </Text>
        </Stack>
      </Grid.Col>

      <Grid.Col span={{ base: 12, md: 4, xl: 3 }} order={{ base: 2, xl: 3 }}>
        <Stack gap="sm">
          <canvas
            ref={crop}
            width={CROP.width}
            height={CROP.height}
            role="img"
            aria-label="The player, zoomed in"
            style={{
              display: "block",
              height: "min(320px, 32vh)",
              width: "auto",
              maxWidth: "100%",
              aspectRatio: `${CROP.width} / ${CROP.height}`,
              margin: "0 auto",
              background: "#222",
              borderRadius: "var(--mantine-radius-md)",
            }}
          />
          <TextInput
            ref={input}
            label="Jersey number"
            value={value}
            onChange={(event) => setDraft({ id: touch.id, value: event.currentTarget.value })}
            onKeyDown={onFieldKey}
            inputMode="numeric"
            maxLength={2}
            autoComplete="off"
            spellCheck={false}
            size="lg"
            styles={{ input: { textAlign: "center", fontFamily: "var(--mantine-font-family-monospace)", fontWeight: 700 } }}
            error={shownError}
            description={hint(touch)}
            inputWrapperOrder={["label", "input", "description", "error"]}
          />
          <Paper withBorder p="sm" component="section" aria-label="Check the touch">
            <Stack gap="xs">
              {(canFix || added(touch)) && (
                <Button
                  size="xs"
                  variant={touch.rejected ? "filled" : "default"}
                  color={touch.rejected ? "green" : undefined}
                  onClick={toggleRejected}
                  leftSection={<Kbd size="xs">X</Kbd>}
                  justify="flex-start"
                >
                  {added(touch)
                    ? "Remove this added touch"
                    : touch.rejected
                      ? "Bring the touch back"
                      : "No touch of ours (none, theirs or twice)"}
                </Button>
              )}
              {canFix && !touch.rejected && touch.skill === "serve" && (
                <Text size="xs" c="dimmed">
                  A serve keeps its skill: the scoreboard says who served.
                </Text>
              )}
              {canFix && !touch.rejected && touch.skill !== "serve" && (
                <div>
                  <Text size="xs" c="dimmed" mb={4}>
                    It was:
                  </Text>
                  <Group gap={4}>
                    {CHECK_SKILLS.map((skill) => (
                      <Button
                        key={skill}
                        size="compact-xs"
                        variant={skill === touch.skill ? "filled" : "default"}
                        title={skill === original ? "What the model saw" : undefined}
                        style={skill === original ? { borderStyle: "dashed" } : undefined}
                        aria-pressed={skill === touch.skill}
                        onClick={() =>
                          skill !== touch.skill && send(() => api.changeTouch(matchId, touch.id, { skill }), "stay")
                        }
                      >
                        {skillLabel(skill)}
                        {skill === original && <VisuallyHidden> (model)</VisuallyHidden>}
                      </Button>
                    ))}
                  </Group>
                </div>
              )}
              {gradable &&
                (DECIDING.includes(touch.grade) ? (
                  <Text size="xs" c="dimmed">
                    Graded {touch.grade}: the point was decided here (point review).
                  </Text>
                ) : (
                  <div>
                    <Text size="xs" c="dimmed" mb={4}>
                      Grade:
                    </Text>
                    <Group gap={4}>
                      {(GRADES[touch.skill] ?? []).map((grade) => (
                        <Button
                          key={grade}
                          size="compact-xs"
                          variant={grade === touch.grade ? "filled" : "default"}
                          title={grade === modelGrade ? "What the model said" : undefined}
                          style={grade === modelGrade ? { borderStyle: "dashed" } : undefined}
                          aria-pressed={grade === touch.grade}
                          onClick={() =>
                            grade !== touch.grade && send(() => api.changeTouch(matchId, touch.id, { grade }), "stay")
                          }
                        >
                          {gradeLabel(grade)}
                        </Button>
                      ))}
                    </Group>
                  </div>
                ))}
              <Group gap={6} align="flex-end" wrap="nowrap">
                <Select
                  size="xs"
                  label="Missed touch at this moment"
                  data={CHECK_SKILLS.map((skill) => ({ value: skill, label: skillLabel(skill) }))}
                  value={addSkill}
                  onChange={(skill) => skill && setAddSkill(skill)}
                  allowDeselect={false}
                  flex={1}
                />
                <Button size="xs" variant="default" onClick={addTouch}>
                  Add
                </Button>
              </Group>
            </Stack>
          </Paper>
        </Stack>
      </Grid.Col>

      <Grid.Col span={{ base: 12, xl: 3 }} order={{ base: 3, xl: 1 }}>
        <Stack gap="sm">
          <Text size="sm" aria-label="Progress">
            <b>{data.named}</b> of {data.checked} touches have a number · {data.roster.length} players ·{" "}
            {rejected} rejected · {setsChecked} of {data.sets.length} sets checked
          </Text>
          <SegmentedControl
            fullWidth
            size="xs"
            aria-label="Touches to show"
            value={filter}
            onChange={setFilter}
            data={Object.entries(FILTERS).map(([key, { label }]) => ({ value: key, label: `${label} (${counts[key]})` }))}
          />
          <ScrollArea h="max(260px, calc(100vh - 330px))" type="auto" viewportRef={list}>
            <nav aria-label="Touches">
              {shown.length === 0 && (
                <Text size="sm" c="dimmed" p="xs">
                  {filter === "unnamed" ? "Every touch has a number." : "No touch is rejected."}
                </Text>
              )}
              {shown.map((item, k) => (
                <Fragment key={item.id}>
                  {(k === 0 || shown[k - 1]?.set !== item.set) && (
                    <Group justify="space-between" px="xs" pt={k ? "sm" : 0} pb={2}>
                      <Text size="xs" fw={700} c="dimmed" tt="uppercase">
                        Set {item.set}
                      </Text>
                      <Checkbox
                        size="xs"
                        label="checked"
                        title="Every touch of the set checked: the box score counts them as reviewed"
                        aria-label={`Set ${item.set} checked`}
                        checked={data.sets.some((set) => set.set === item.set && set.checked)}
                        onChange={(event) => {
                          const checked = event.currentTarget.checked;
                          send(() => api.checkSet(matchId, item.set, checked), "none", (list) => ({
                            ...list,
                            sets: list.sets.map((set) => (set.set === item.set ? { ...set, checked } : set)),
                          }));
                        }}
                      />
                    </Group>
                  )}
                  <TouchItem touch={item} selected={item.id === touch.id} onSelect={() => select(touches.indexOf(item))} />
                </Fragment>
              ))}
            </nav>
          </ScrollArea>
        </Stack>
      </Grid.Col>

      <Grid.Col span={12} order={4}>
        <Title order={2} size="h4" mb="xs">
          Roster
        </Title>
        <RosterTable
          roster={data.roster}
          onChange={(jersey, playerChange) =>
            send(() => api.changePlayer(matchId, jersey, playerChange), "none", (list) => ({
              ...list,
              roster: list.roster.map((entry) =>
                entry.jersey_number === jersey
                  ? {
                      ...entry,
                      ...(playerChange.libero != null ? { libero: playerChange.libero } : {}),
                      ...(playerChange.name != null ? { name: playerChange.name || null } : {}),
                    }
                  : entry,
              ),
            }))
          }
        />
      </Grid.Col>
    </Grid>
  );
}
